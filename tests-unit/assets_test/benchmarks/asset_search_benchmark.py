"""Times asset list and search queries on a generated library. Not a test: nothing here
is collected by pytest, and no number gates a merge.

It builds a throwaway SQLite file with the real asset schema and the same settings the
server uses (WAL, synchronous=NORMAL, no ANALYZE, default page cache), fills it with
generated assets, and reports:

1. Today's ``list_records_page`` as the baseline.
2. Two candidate storage shapes for free-text search and user tags. Their tables exist
   only in the throwaway file:
   A: ``assets.search_text`` (models + prompt) next to ``assets.name``, user tags in
      ``user_tags`` / ``asset_user_tags`` linked by tag id.
   B: one delimiter column (``|user:x|model:y|``) and one plain text column holding
      name, tags, models and prompt together.
   Each is timed as a plain scan and with an FTS5 trigram index.
3. The same list call while another connection inserts rows, as a scan does.

Every case checks that all shapes return the same number of rows, so a shape that is
fast because it found nothing fails the run.

    python tests-unit/assets_test/benchmarks/asset_search_benchmark.py --sizes 10000,100000
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sqlite3
import statistics
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import sqlalchemy as sa  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.assets.database.models import Base  # noqa: E402
from app.assets.database.queries import list_records_page  # noqa: E402
from app.assets.database.queries.records import RecordPageSpec  # noqa: E402

PAGE = 20
SYLLABLES = ["ka", "ri", "mo", "ten", "sha", "lu", "ve", "dor", "an", "is", "qua", "bel",
             "tro", "ny", "gor", "fi", "zen", "pa", "ul", "mi", "ster", "ox", "ha", "ne"]
WORDS = ["portrait", "landscape", "cinematic", "lighting", "detailed", "masterpiece",
         "sunset", "forest", "ocean", "city", "night", "anime", "photo", "realistic",
         "dragon", "castle", "woman", "man", "cat", "robot", "neon", "watercolor"]
KOREAN = ["바다", "고양이", "노을", "도시", "숲속", "초상화"]
MODEL_BASES = ["sd_xl_base", "juggernautXL", "flux1-dev", "dreamshaper", "realvis",
               "pony_diffusion", "wan2.2_t2v", "qwen_image", "hunyuan_video", "z_image"]
EXTENSIONS = [("png", "image/png")] * 3 + [("webp", "image/webp"), ("mp4", "video/mp4"),
                                           ("glb", "model/gltf-binary"), ("flac", "audio/flac")]
RARE_WORD = "xyrquoise"
MISSING_WORD = "zzqxv"


class Library:
    """Deterministic vocabulary, so every run and every platform generates the same rows."""

    def __init__(self) -> None:
        self.rnd = random.Random(7)
        self.vocab = list(WORDS)
        seen = set(self.vocab)
        while len(self.vocab) < 3000:
            word = "".join(self.rnd.choice(SYLLABLES) for _ in range(self.rnd.randint(2, 4)))
            if word not in seen:
                seen.add(word)
                self.vocab.append(word)
        self.weights = [1.0 / (i + 1) ** 0.9 for i in range(len(self.vocab))]
        self.models = [
            f"{self.rnd.choice(MODEL_BASES)}_v{self.rnd.randint(1, 9)}"
            f"{self.rnd.choice(['', '_fp8', '_lora', '-turbo'])}_{i}.safetensors"
            for i in range(300)
        ]
        self.user_tags = [f"{self.rnd.choice(WORDS)}-{self.rnd.choice(SYLLABLES)}{i}" for i in range(200)]

    def rows(self, start: int, count: int):
        rnd = self.rnd
        base_time = datetime(2025, 1, 1)
        for i in range(start, start + count):
            extension, mime = rnd.choice(EXTENSIONS)
            name = f"ComfyUI_{i:07d}_.{extension}"
            words = rnd.choices(self.vocab, self.weights, k=rnd.randint(15, 60))
            if rnd.random() < 0.001:
                words.append(RARE_WORD)
            if rnd.random() < 0.01:
                words.append(rnd.choice(KOREAN))
            models = rnd.sample(self.models, rnd.randint(1, 3))
            draw = rnd.random()
            tag_count = 0 if draw < 0.6 else 1 if draw < 0.85 else 2 if draw < 0.95 else 3
            tag_ids = rnd.sample(range(1, len(self.user_tags) + 1), tag_count)
            draw = rnd.random()
            system_tag = "output" if draw < 0.7 else "input" if draw < 0.9 else "models"
            created = (base_time + timedelta(seconds=i * 60 + rnd.randint(0, 59))).strftime("%Y-%m-%d %H:%M:%S.%f")
            yield {
                "id": str(uuid.UUID(int=rnd.getrandbits(128), version=4)),
                "content_id": str(uuid.UUID(int=rnd.getrandbits(128), version=4)),
                "name": name,
                "mime": mime,
                "path": f"/library/{system_tag}/{name}",
                "size": rnd.randint(1_000, 50_000_000),
                "created": created,
                "system_tag": system_tag,
                "search_text": " ".join(models) + " " + " ".join(words),
                "tag_ids": tag_ids,
                "tag_names": [self.user_tags[t - 1] for t in tag_ids],
                "models": models,
            }


def connect(path: str) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=30)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def has_trigram() -> bool:
    try:
        sqlite3.connect(":memory:").execute("CREATE VIRTUAL TABLE t USING fts5(x, tokenize='trigram')")
        return True
    except sqlite3.Error:
        return False


def insert_rows(connection: sqlite3.Connection, rows: list[dict], fts: bool) -> None:
    connection.executemany(
        "INSERT INTO asset_contents(id, path, size_bytes, mtime_ns, is_missing, created_at) VALUES(?,?,?,?,0,?)",
        [(r["content_id"], r["path"], r["size"], 0, r["created"]) for r in rows],
    )
    connection.executemany(
        "INSERT INTO assets(id, content_id, name, mime_type, created_at, updated_at, search_text)"
        " VALUES(?,?,?,?,?,?,?)",
        [(r["id"], r["content_id"], r["name"], r["mime"], r["created"], r["created"], r["search_text"]) for r in rows],
    )
    connection.executemany(
        "INSERT INTO asset_tags(asset_id, tag_name, origin, added_at) VALUES(?,?,'automatic',?)",
        [(r["id"], r["system_tag"], r["created"]) for r in rows],
    )
    connection.executemany(
        "INSERT INTO asset_user_tags(asset_id, tag_id) VALUES(?,?)",
        [(r["id"], tag_id) for r in rows for tag_id in r["tag_ids"]],
    )
    combined = []
    for r in rows:
        meta = "|" + "|".join([f"user:{t}" for t in r["tag_names"]] + [f"model:{m}" for m in r["models"]]) + "|"
        combined.append((r["id"], meta, " ".join([r["name"], *r["tag_names"], r["search_text"]])))
    connection.executemany("INSERT INTO asset_search(asset_id, meta, text) VALUES(?,?,?)", combined)
    if fts:
        connection.executemany(
            "INSERT INTO fts_a(rowid, name, search_text) SELECT rowid, name, search_text FROM assets WHERE id=?",
            [(r["id"],) for r in rows],
        )
        connection.executemany(
            "INSERT INTO fts_b(rowid, text) SELECT a.rowid, s.text FROM assets a"
            " JOIN asset_search s ON s.asset_id=a.id WHERE a.id=?",
            [(r["id"],) for r in rows],
        )


def build(path: str, size: int, library: Library, fts: bool) -> float:
    started = time.perf_counter()
    engine = sa.create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    engine.dispose()
    connection = connect(path)
    connection.executescript(
        """
        ALTER TABLE assets ADD COLUMN search_text TEXT;
        CREATE TABLE user_tags(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
        CREATE TABLE asset_user_tags(
            asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
            tag_id INTEGER NOT NULL REFERENCES user_tags(id) ON DELETE CASCADE,
            PRIMARY KEY(asset_id, tag_id)) WITHOUT ROWID;
        CREATE INDEX ix_asset_user_tags_tag ON asset_user_tags(tag_id, asset_id);
        CREATE TABLE asset_search(asset_id TEXT PRIMARY KEY, meta TEXT, text TEXT);
        """
    )
    if fts:
        connection.executescript(
            """
            CREATE VIRTUAL TABLE fts_a USING fts5(name, search_text, tokenize='trigram');
            CREATE VIRTUAL TABLE fts_b USING fts5(text, tokenize='trigram');
            """
        )
    connection.executemany("INSERT INTO tags(name) VALUES(?)", [("output",), ("input",), ("models",)])
    connection.executemany(
        "INSERT INTO user_tags(id, name) VALUES(?,?)", [(i + 1, t) for i, t in enumerate(library.user_tags)]
    )
    batch: list[dict] = []
    for row in library.rows(1, size):
        batch.append(row)
        if len(batch) == 20_000:
            insert_rows(connection, batch, fts)
            connection.commit()
            batch = []
    if batch:
        insert_rows(connection, batch, fts)
    connection.commit()
    connection.close()
    return time.perf_counter() - started


def like(word: str) -> str:
    return "%" + word + "%"


TAG_TEXT = ("a.id IN (SELECT asset_id FROM asset_user_tags WHERE tag_id IN"
            " (SELECT id FROM user_tags WHERE name LIKE ?))")
FROM = "FROM assets a JOIN asset_contents c ON a.content_id=c.id"


def shape_a_scan(words, tags=()):
    where, params = [], []
    for tag in tags:
        where.append("a.id IN (SELECT asset_id FROM asset_user_tags WHERE tag_id="
                     "(SELECT id FROM user_tags WHERE name=?))")
        params.append(tag)
    for word in words:
        where.append(f"(a.name LIKE ? OR a.search_text LIKE ? OR {TAG_TEXT})")
        params += [like(word)] * 3
    return f"{FROM} WHERE " + " AND ".join(where), params


def shape_a_fts(words, tags=()):
    where, params = [], []
    for word in words:
        if len(word) >= 3:
            where.append(f"(a.rowid IN (SELECT rowid FROM fts_a WHERE fts_a MATCH ?) OR {TAG_TEXT})")
            params += ['"' + word + '"', like(word)]
        else:  # a trigram index cannot answer a term shorter than three characters
            where.append(f"(a.name LIKE ? OR a.search_text LIKE ? OR {TAG_TEXT})")
            params += [like(word)] * 3
    return f"{FROM} WHERE " + " AND ".join(where), params


def shape_b_scan(words, tags=()):
    where = ["s.meta LIKE ?" for _ in tags] + ["s.text LIKE ?" for _ in words]
    params = [f"%|user:{tag}|%" for tag in tags] + [like(word) for word in words]
    return f"{FROM} JOIN asset_search s ON s.asset_id=a.id WHERE " + " AND ".join(where), params


def shape_b_fts(words, tags=()):
    long_words = [w for w in words if len(w) >= 3]
    short_words = [w for w in words if len(w) < 3]
    where, params = [], []
    if long_words:
        where.append("a.rowid IN (SELECT rowid FROM fts_b WHERE fts_b MATCH ?)")
        params.append(" AND ".join('"' + w + '"' for w in long_words))
    where += ["s.text LIKE ?" for _ in short_words]
    params += [like(w) for w in short_words]
    return f"{FROM} JOIN asset_search s ON s.asset_id=a.id WHERE " + " AND ".join(where), params


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]


def time_list_call(connection, from_where: str, params: list, runs: int) -> dict:
    """One list call is a page plus the total, as ``list_records_page`` does."""
    page_sql = f"SELECT a.id {from_where} ORDER BY a.created_at DESC, a.id DESC LIMIT {PAGE}"
    count_sql = f"SELECT count(*) {from_where}"
    pages, counts, totals, hits = [], [], [], 0
    for _ in range(runs):
        started = time.perf_counter()
        connection.execute(page_sql, params).fetchall()
        middle = time.perf_counter()
        hits = connection.execute(count_sql, params).fetchone()[0]
        ended = time.perf_counter()
        pages.append((middle - started) * 1000)
        counts.append((ended - middle) * 1000)
        totals.append((ended - started) * 1000)
    return {
        "hits": hits,
        "page_p50": round(statistics.median(pages), 2),
        "count_p50": round(statistics.median(counts), 2),
        "p50": round(statistics.median(totals), 2),
        "p95": round(percentile(totals, 0.95), 2),
    }


def time_baseline(path: str, runs: int) -> list[dict]:
    engine = sa.create_engine(f"sqlite:///{path}")

    @sa.event.listens_for(engine, "connect")
    def set_pragmas(dbapi_connection, _record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")
        dbapi_connection.execute("PRAGMA synchronous=NORMAL")

    cases = [
        ("no filter", RecordPageSpec(limit=PAGE)),
        ("tag = output (70% of assets)", RecordPageSpec(all_tags=("output",), limit=PAGE)),
        ("tag = models (10% of assets)", RecordPageSpec(all_tags=("models",), limit=PAGE)),
        ("name contains, many hits", RecordPageSpec(name_contains="00012", limit=PAGE)),
        ("name contains, no hit", RecordPageSpec(name_contains=MISSING_WORD, limit=PAGE)),
    ]
    results = []
    for label, spec in cases:
        times, total = [], 0
        for _ in range(runs):
            with Session(engine) as session:
                started = time.perf_counter()
                _, _, total = list_records_page(session, spec)
                times.append((time.perf_counter() - started) * 1000)
        results.append({"case": label, "hits": total, "p50": round(statistics.median(times), 2),
                        "p95": round(percentile(times, 0.95), 2)})
    engine.dispose()
    return results


def time_candidates(connection, library: Library, runs: int, fts: bool) -> list[dict]:
    tag, other_tag = library.user_tags[3], library.user_tags[11]
    cases = [
        ("common word", ["portrait"], []),
        ("rare word", [RARE_WORD], []),
        ("part of a model name", ["juggernaut"], []),
        ("2 characters, ASCII", ["xl"], []),
        ("2 characters, Korean", ["바다"], []),
        ("two words, common + rare", ["portrait", RARE_WORD], []),
        ("three common words", ["portrait", "sunset", "forest"], []),
        ("user tag name typed as text", [tag], []),
        ("no hit", [MISSING_WORD], []),
        ("filter: one user tag", [], [tag]),
        ("filter: two user tags, both", [], [tag, other_tag]),
        ("filter: one user tag + word", ["portrait"], [tag]),
    ]
    shapes = [("A scan", shape_a_scan), ("B scan", shape_b_scan)]
    if fts:
        shapes += [("A fts", shape_a_fts), ("B fts", shape_b_fts)]
    results = []
    for label, words, tags in cases:
        row = {"case": label}
        for name, shape in shapes:
            if tags and name.endswith("fts"):
                continue
            from_where, params = shape(words, tags)
            row[name] = time_list_call(connection, from_where, params, runs)
        hits = {value["hits"] for value in row.values() if isinstance(value, dict)}
        if len(hits) != 1:
            raise SystemExit(f"shapes disagree on '{label}': {row}")
        row["hits"] = hits.pop()
        results.append(row)
    return results


def time_rename(connection, library: Library, fts: bool) -> dict:
    tag = library.user_tags[3]
    renamed = tag + "-renamed"
    started = time.perf_counter()
    connection.execute("UPDATE user_tags SET name=? WHERE name=?", (renamed, tag))
    shape_a = (time.perf_counter() - started) * 1000
    connection.rollback()
    started = time.perf_counter()
    rowids = [r[0] for r in connection.execute(
        "SELECT a.rowid FROM assets a JOIN asset_search s ON s.asset_id=a.id WHERE s.meta LIKE ?",
        (f"%|user:{tag}|%",))]
    connection.execute(
        "UPDATE asset_search SET meta=replace(meta,?,?), text=replace(text,?,?) WHERE meta LIKE ?",
        (f"|user:{tag}|", f"|user:{renamed}|", f" {tag} ", f" {renamed} ", f"%|user:{tag}|%"))
    shape_b = (time.perf_counter() - started) * 1000
    shape_b_index = None
    if fts:
        started = time.perf_counter()
        for rowid in rowids:
            connection.execute("DELETE FROM fts_b WHERE rowid=?", (rowid,))
            connection.execute(
                "INSERT INTO fts_b(rowid, text) SELECT a.rowid, s.text FROM assets a"
                " JOIN asset_search s ON s.asset_id=a.id WHERE a.rowid=?", (rowid,))
        shape_b_index = round((time.perf_counter() - started) * 1000, 1)
    connection.rollback()
    return {"assets_with_tag": len(rowids), "A_ms": round(shape_a, 3), "B_ms": round(shape_b, 1),
            "B_fts_extra_ms": shape_b_index}


def time_during_writes(path: str, library: Library, size: int, runs: int, fts: bool) -> list[dict]:
    """A second connection inserts batches of 100 with a short pause, the way a scan does."""
    stop = threading.Event()
    inserted = [0]
    library.rnd = random.Random(size)  # same vocabulary, new ids: these rows are additions

    def writer():
        connection = connect(path)
        rows = library.rows(size + 1, 10_000_000)
        while not stop.is_set():
            insert_rows(connection, [next(rows) for _ in range(100)], fts)
            connection.commit()
            inserted[0] += 100
            time.sleep(0.005)
        connection.close()

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    reader = connect(path)
    results = []
    try:
        for label, words in [("rare word", [RARE_WORD]), ("three common words", ["portrait", "sunset", "forest"])]:
            row = {"case": label}
            for name, shape in [("A scan", shape_a_scan), ("B scan", shape_b_scan)]:
                from_where, params = shape(words)
                row[name] = time_list_call(reader, from_where, params, runs)
            results.append(row)
    finally:
        stop.set()
        thread.join()
        reader.close()
    if inserted[0] == 0:
        raise SystemExit("the writer inserted nothing; the readers were not contended")
    for row in results:
        row["rows_inserted_meanwhile"] = inserted[0]
    return results


def sizes_on_disk(connection, fts: bool) -> dict | None:
    def total(pattern: str) -> float:
        value = connection.execute("SELECT sum(pgsize) FROM dbstat WHERE name LIKE ?", (pattern,)).fetchone()[0]
        return round((value or 0) / 1e6, 1)

    try:
        result = {
            "existing tables (assets, contents, tags)": total("asset_contents%") + total("assets") + total("ix_assets%")
            + total("asset_tags%") + total("ix_asset_tags%") + total("sqlite_autoindex_asset%"),
            "A: user tag tables": total("%user_tags%"),
            "B: asset_search table": total("asset_search") + total("sqlite_autoindex_asset_search%"),
        }
        if fts:
            result["A: trigram index"] = total("fts_a%")
            result["B: trigram index"] = total("fts_b%")
        return {key: round(value, 1) for key, value in result.items()}
    except sqlite3.Error:
        return None


def cell(value: dict | None) -> str:
    return "–" if value is None else f"{value['p50']:.1f} ({value['p95']:.1f})"


def to_markdown(report: dict) -> str:
    lines = [
        f"### {report['size']:,} assets",
        "",
        f"Built in {report['build_seconds']:.0f} s, database file {report['file_mb']:.0f} MB. "
        f"Times are milliseconds for one list call (a page of {PAGE} plus the total), "
        f"p50 with p95 in brackets, {report['runs']} runs.",
        "",
        "**Today's list query (`list_records_page`)**",
        "",
        "| case | rows | p50 (p95) |",
        "|---|---:|---:|",
    ]
    lines += [f"| {r['case']} | {r['hits']:,} | {r['p50']:.1f} ({r['p95']:.1f}) |" for r in report["baseline"]]
    names = ["A scan", "B scan"] + (["A fts", "B fts"] if report["fts"] else [])
    lines += ["", "**Candidates**", "", "| case | rows | " + " | ".join(names) + " |",
              "|---|---:|" + "---:|" * len(names)]
    for r in report["candidates"]:
        lines.append(f"| {r['case']} | {r['hits']:,} | " + " | ".join(cell(r.get(n)) for n in names) + " |")
    rename = report["rename"]
    extra = f" plus {rename['B_fts_extra_ms']} ms to update its trigram index" if rename["B_fts_extra_ms"] else ""
    lines += ["", f"**Renaming a user tag** on {rename['assets_with_tag']:,} assets: "
              f"A {rename['A_ms']} ms, B {rename['B_ms']} ms{extra}.", ""]
    lines += ["**While another connection inserts rows**", "", "| case | rows | A scan | B scan |", "|---|---:|---:|---:|"]
    for r in report["during_writes"]:
        lines.append(f"| {r['case']} | {r['A scan']['hits']:,} | {cell(r['A scan'])} | {cell(r['B scan'])} |")
    if report["disk_mb"]:
        lines += ["", "**Size on disk (MB)**: " + ", ".join(f"{k} {v}" for k, v in report["disk_mb"].items()), ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", default="10000,100000")
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--json", help="write the raw numbers here")
    parser.add_argument("--markdown", help="append the summary here (e.g. $GITHUB_STEP_SUMMARY)")
    parser.add_argument("--no-fts", action="store_true")
    args = parser.parse_args()

    fts = not args.no_fts and has_trigram()
    identity = {
        "commit": os.environ.get("GITHUB_SHA", "local"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "sqlalchemy": sa.__version__,
        "fts5_trigram": fts,
    }
    markdown = ["## Asset search benchmark", "",
                ", ".join(f"{k}: `{v}`" for k, v in identity.items()), "",
                "A = name column + search text column + user tag tables. "
                "B = delimiter column + one combined text column. "
                "scan = no index, fts = FTS5 trigram index. Host timing varies; compare shapes, not runs.", ""]
    reports = []
    for size in [int(s) for s in args.sizes.split(",")]:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "assets.sqlite")
            build_seconds = build(path, size, Library(), fts)
            file_mb = os.path.getsize(path) / 1e6
            connection = connect(path)
            report = {
                "size": size,
                "runs": args.runs,
                "fts": fts,
                "build_seconds": round(build_seconds, 1),
                "file_mb": round(file_mb, 1),
                "baseline": time_baseline(path, args.runs),
                "candidates": time_candidates(connection, Library(), args.runs, fts),
                "rename": time_rename(connection, Library(), fts),
                "disk_mb": sizes_on_disk(connection, fts),
            }
            connection.close()
            report["during_writes"] = time_during_writes(path, Library(), size, args.runs, fts)
        reports.append(report)
        markdown.append(to_markdown(report))
    text = "\n".join(markdown)
    sys.stdout.write(text + "\n")
    if args.markdown:
        with open(args.markdown, "a", encoding="utf-8") as handle:
            handle.write(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"identity": identity, "reports": reports}, handle, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
