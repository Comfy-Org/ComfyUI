"""Times the other reads and writes the asset management designs add. Not a test, and no
number gates a merge. It uses the generated library of ``asset_search_benchmark.py`` and
adds, in the throwaway file only, the columns the designs propose: ``assets.kind``,
``assets.folder`` (indexed) and values for ``assets.job_id``.

1. Panel list calls: tab, kind (as a column and read from ``system_metadata``), date, user tag,
   folder, sorts, a deep cursor, with search.
2. Small reads and writes: user tags of a page, folder list, tagging, moving, renaming a
   folder, the write at job end, the lookup that re-links moved files.
3. One-time work: the backup Core takes before a migration, filling ``kind`` for existing
   rows into ``system_metadata`` the way the panel search design's migration does, filling
   the ``kind`` column, building an index on ``job_id``.
4. A trigram index over its life: build time, size, and what it adds to inserts and deletes.
5. The first list call on a new connection, with the OS file cache dropped when
   ``BENCH_DROP_CACHES=1`` (Linux, needs sudo).
6. Panel list calls while another connection inserts new assets, or rewrites the metadata
   of existing ones the way a rescan does.
7. The same list calls with a 256 MB page cache, to see how much of the time is the cache.

    python tests-unit/assets_test/benchmarks/asset_design_benchmark.py --sizes 10000,100000
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing

from asset_search_benchmark import FROM, PAGE, Library, build, connect, has_trigram, insert_rows, like, percentile

TAB = "EXISTS (SELECT 1 FROM asset_tags t WHERE t.asset_id=a.id AND t.tag_name IN ('output','temp'))"
WORD = "(a.name LIKE ? OR a.search_text LIKE ? OR a.id IN (SELECT asset_id FROM asset_user_tags WHERE tag_id IN (SELECT id FROM user_tags WHERE name LIKE ?)))"
USER_TAG = "a.id IN (SELECT asset_id FROM asset_user_tags WHERE tag_id=(SELECT id FROM user_tags WHERE name=?))"
NEWEST = "a.created_at DESC, a.id DESC"
GENERATION = json.dumps({"duration_ms": 8421, "models": [{"name": "sd_xl_base_1.0.safetensors", "type": "checkpoints"}],
                         "prompts": [{"text": "portrait of a fennec girl, cinematic lighting " * 8, "role": "positive"}]})


# The classification table of the panel search design: the MIME prefix first, the file
# extension when the MIME type is empty. A row that matches nothing gets no kind.
KIND_TABLE = [
    ("image", ["image/%"], "avif bmp exr hdr ico gif jpeg jpg png svg tif tiff webp"),
    ("video", ["video/%"], "mp4 m4v webm mov avi mkv"),
    ("audio", ["audio/%"], "mp3 wav ogg flac opus m4a"),
    ("3d", ["model/%"], "obj fbx gltf glb stl usdz ply spz splat ksplat"),
    ("text", ["text/%", "application/json"], "txt md markdown json csv yaml yml xml log"),
]


def kind_sql() -> str:
    """The table as one CASE. LIKE ignores ASCII case in SQLite, so ``.PNG`` matches too."""
    def any_like(column: str, patterns: list[str]) -> str:
        return " OR ".join(f"{column} LIKE '{pattern}'" for pattern in patterns)

    by_mime = " ".join(f"WHEN {any_like('mime_type', prefixes)} THEN '{kind}'" for kind, prefixes, _ in KIND_TABLE)
    by_name = " ".join(f"WHEN {any_like('name', ['%.' + e for e in extensions.split()])} THEN '{kind}'"
                       for kind, _, extensions in KIND_TABLE)
    return f"CASE {by_mime} WHEN coalesce(mime_type, '') = '' THEN CASE {by_name} END END"


KIND = kind_sql()
JSON_KIND = "json_extract(a.system_metadata, '$.kind')"


def seed_metadata(connection: sqlite3.Connection) -> None:
    """Real rows carry small metadata, some carry none, some already have a kind from the image
    or video extractor, and some have no MIME type. The generated library has none of that."""
    connection.executescript(f"""
        UPDATE assets SET mime_type = NULL WHERE rowid % 20 = 1;
        UPDATE assets SET system_metadata = CASE WHEN rowid % 5 = 0 THEN NULL ELSE json_object(
            'filename', name, 'content_length', rowid * 7919 % 50000000, 'format', lower(substr(name, -4)),
            'file_path', 'output/' || name, 'content_type', mime_type, 'width', 1024, 'height', 1024) END;
        UPDATE assets SET system_metadata = json_set(system_metadata, '$.kind', {KIND})
            WHERE system_metadata IS NOT NULL AND rowid % 2 = 0 AND ({KIND}) IN ('image', 'video');
    """)
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def prepare(connection: sqlite3.Connection, path: str) -> tuple[dict, dict]:
    """Adds the proposed columns. The updates are the one-time work an upgrade does."""
    seed_metadata(connection)
    results = {}

    # Core copies the database with sqlite3's backup() before every upgrade (app/database/db.py).
    started = time.perf_counter()
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(path + ".bkp")) as backup:
        source.backup(backup)
    results["back up the database before the migration"] = round((time.perf_counter() - started) * 1000, 1)
    backup_mb = os.path.getsize(path + ".bkp") / 1e6
    os.remove(path + ".bkp")

    started = time.perf_counter()
    updated = connection.execute(
        f"UPDATE assets SET system_metadata = json_set(coalesce(system_metadata, '{{}}'), '$.kind', {KIND})"
        f" WHERE json_extract(system_metadata, '$.kind') IS NULL AND ({KIND}) IS NOT NULL").rowcount
    connection.commit()
    results["fill kind in system_metadata for rows without one (one UPDATE, the migration)"] = round((time.perf_counter() - started) * 1000, 1)
    migration = {"rows": connection.execute("SELECT count(*) FROM assets").fetchone()[0], "updated": updated,
                 "database_mb": round(backup_mb), "wal_mb": round(os.path.getsize(path + "-wal") / 1e6)}
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    connection.executescript("ALTER TABLE assets ADD COLUMN kind TEXT; ALTER TABLE assets ADD COLUMN folder TEXT;")
    started = time.perf_counter()
    connection.execute(f"UPDATE assets SET kind = {KIND}")
    connection.commit()
    results["fill the kind column for every row (one UPDATE)"] = round((time.perf_counter() - started) * 1000, 1)
    started = time.perf_counter()
    folders = [(os.path.dirname(file_path).removeprefix("/library/output"), content_id)
               for content_id, file_path in connection.execute("SELECT id, path FROM asset_contents")]
    connection.executemany("UPDATE assets SET folder=? WHERE content_id=?", folders)
    connection.commit()
    results["fill folder for every row from its path (read, split in Python, write back)"] = round((time.perf_counter() - started) * 1000, 1)
    connection.execute(
        "UPDATE assets SET job_id = 'job' || (rowid / 4), folder = CASE WHEN rowid % 5 < 2 THEN ''"
        " ELSE 'project' || (rowid % 40) || CASE WHEN rowid % 3 = 0 THEN '/final' ELSE '' END END")
    connection.execute("UPDATE assets SET job_id = 'bigjob' WHERE rowid IN (SELECT rowid FROM assets LIMIT 100)")
    connection.execute("UPDATE asset_contents SET mtime_ns = rowid * 1000")
    connection.commit()
    started = time.perf_counter()
    connection.execute("CREATE INDEX ix_assets_folder ON assets(folder)")
    connection.commit()
    results["build the index on folder (one time)"] = round((time.perf_counter() - started) * 1000, 1)
    return results, migration


def list_call(connection, where: list[str], params: list, runs: int, order: str = NEWEST, cursor: str = "") -> dict:
    """A page plus the total. The cursor narrows the page only, as it does in the server."""
    clause = " AND ".join(where)
    page_sql = f"SELECT a.id {FROM} WHERE {clause}{cursor} ORDER BY {order} LIMIT {PAGE}"
    count_sql = f"SELECT count(*) {FROM} WHERE {clause}"
    pages, counts, hits = [], [], 0
    for _ in range(runs):
        started = time.perf_counter()
        connection.execute(page_sql, params).fetchall()
        middle = time.perf_counter()
        hits = connection.execute(count_sql, params).fetchone()[0]
        pages.append((middle - started) * 1000)
        counts.append((time.perf_counter() - middle) * 1000)
    totals = [p + c for p, c in zip(pages, counts)]
    return {"hits": hits, "page": round(statistics.median(pages), 2), "count": round(statistics.median(counts), 2),
            "p50": round(statistics.median(totals), 2), "p95": round(percentile(totals, 0.95), 2),
            "plan": [row[3] for row in connection.execute("EXPLAIN QUERY PLAN " + page_sql, params)]}


def panel_cases(connection, library: Library, size: int) -> list[tuple]:
    def created_at(fraction: float) -> str:
        return connection.execute(f"SELECT created_at FROM assets ORDER BY created_at LIMIT 1 OFFSET {int(size * fraction)}").fetchone()[0]

    word = [like("portrait")] * 3
    return [
        ("Generated tab, newest first", [TAB], [], NEWEST, ""),
        ("tab + kind = image", [TAB, "a.kind='image'"], [], NEWEST, ""),
        ("tab + kind = audio", [TAB, "a.kind='audio'"], [], NEWEST, ""),
        ("tab + created in the newest 10%", [TAB, "a.created_at > ?"], [created_at(0.9)], NEWEST, ""),
        ("tab + one user tag", [TAB, USER_TAG], [library.user_tags[3]], NEWEST, ""),
        ("tab + word", [TAB, WORD], word, NEWEST, ""),
        ("tab + kind = image + word", [TAB, "a.kind='image'", WORD], word, NEWEST, ""),
        ("tab, sorted by name", [TAB], [], "a.name ASC, a.id ASC", ""),
        ("tab, sorted by size", [TAB], [], "c.size_bytes DESC, a.id DESC", ""),
        ("tab, a page from the middle (cursor)", [TAB], [], NEWEST, f" AND a.created_at < '{created_at(0.5)}'"),
        ("tab + one folder", [TAB, "a.folder = ?"], ["project7"], NEWEST, ""),
        ("tab + folder with subfolders", [TAB, "(a.folder = ? OR a.folder LIKE ?)"], ["project7", "project7/%"], NEWEST, ""),
        ("tab + folder + word", [TAB, "a.folder = ?", WORD], ["project7", *word], NEWEST, ""),
        ("tab + kind = image, from system_metadata", [TAB, JSON_KIND + "='image'"], [], NEWEST, ""),
        ("tab + kind = audio, from system_metadata", [TAB, JSON_KIND + "='audio'"], [], NEWEST, ""),
    ]


def timed(runs: int, action, undo=None) -> float:
    """Median milliseconds of ``action``, commit included. ``undo`` runs outside the clock."""
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        action()
        samples.append((time.perf_counter() - started) * 1000)
        if undo:
            undo()
    return round(statistics.median(samples), 3)


def small_operations(connection, library: Library, runs: int) -> dict:
    execute = connection.execute
    ids = [row[0] for row in execute("SELECT id FROM assets ORDER BY created_at DESC LIMIT 20")]
    marks = ",".join("?" * len(ids))
    asset = ids[0]
    results = {}

    results[f"user tags of a page of {PAGE}"] = timed(runs, lambda: execute(
        f"SELECT aut.asset_id, ut.name FROM asset_user_tags aut JOIN user_tags ut ON ut.id=aut.tag_id WHERE aut.asset_id IN ({marks})", ids).fetchall())
    results["folder list with counts"] = timed(runs, lambda: execute(f"SELECT a.folder, count(*) FROM assets a WHERE {TAB} GROUP BY a.folder").fetchall())
    results["user tag suggestions for a prefix, with counts"] = timed(runs, lambda: execute(
        "SELECT ut.name, (SELECT count(*) FROM asset_user_tags WHERE tag_id=ut.id) FROM user_tags ut WHERE ut.name LIKE ? ORDER BY ut.name LIMIT 20", ("por%",)).fetchall())

    refine = "SELECT t.tag_name, count(*) FROM asset_tags t WHERE t.asset_id IN (SELECT a.id FROM assets a WHERE {}) GROUP BY t.tag_name"
    results["tag counts for the tab (tags/refine)"] = timed(runs, lambda: execute(refine.format(TAB)).fetchall())
    results["tag counts for the tab + word (tags/refine with q)"] = timed(runs, lambda: execute(refine.format(TAB + " AND " + WORD), [like("portrait")] * 3).fetchall())

    def add_tag():
        execute("INSERT INTO user_tags(name) VALUES('benchmark-tag')")
        execute("INSERT INTO asset_user_tags(asset_id, tag_id) SELECT ?, id FROM user_tags WHERE name='benchmark-tag'", (asset,))
        connection.commit()

    def remove_tag():
        execute("DELETE FROM asset_user_tags WHERE asset_id=? AND tag_id=(SELECT id FROM user_tags WHERE name='benchmark-tag')", (asset,))
        execute("DELETE FROM user_tags WHERE name='benchmark-tag' AND NOT EXISTS (SELECT 1 FROM asset_user_tags WHERE tag_id=user_tags.id)")
        connection.commit()

    results["add a new user tag to an asset"] = timed(runs, add_tag, remove_tag)
    add_tag()
    results["remove a user tag, and the tag with its last use"] = timed(runs, remove_tag, add_tag)
    remove_tag()

    def move(folder: str):
        execute(f"UPDATE assets SET folder=? WHERE id IN ({marks})", [folder, *ids])
        execute(f"UPDATE asset_contents SET path = '/library/output/' || ? || '/' || (SELECT name FROM assets WHERE content_id=asset_contents.id)"
                f" WHERE id IN (SELECT content_id FROM assets WHERE id IN ({marks}))", [folder, *ids])
        connection.commit()

    results[f"move {PAGE} assets to a folder (database part)"] = timed(runs, lambda: move("project12"), lambda: move("project13"))

    def rename(old: str, new: str):
        execute("UPDATE assets SET folder = ? || substr(folder, ?) WHERE folder = ? OR folder LIKE ?", (new, len(old) + 1, old, old + "/%"))
        connection.commit()

    under = execute("SELECT count(*) FROM assets WHERE folder='project8' OR folder LIKE 'project8/%'").fetchone()[0]
    results[f"rename a folder that holds {under:,} assets (database part)"] = timed(runs, lambda: rename("project8", "renamed8"), lambda: rename("renamed8", "project8"))

    def job_end(job: str):
        execute("UPDATE assets SET system_metadata=?, search_text=? WHERE job_id=?", (GENERATION, "sd_xl_base_1.0.safetensors portrait of a fennec girl", job))
        connection.commit()

    results["job end, 4 outputs, no index on job_id"] = timed(runs, lambda: job_end("job50"))
    results["job end, 100 outputs, no index on job_id"] = timed(runs, lambda: job_end("bigjob"))
    started = time.perf_counter()
    execute("CREATE INDEX ix_assets_job_id ON assets(job_id)")
    connection.commit()
    results["build the index on job_id (one time)"] = round((time.perf_counter() - started) * 1000, 1)
    results["job end, 4 outputs, index on job_id"] = timed(runs, lambda: job_end("job50"))
    results["job end, 100 outputs, index on job_id"] = timed(runs, lambda: job_end("bigjob"))

    # Re-link: 1,000 files were moved by hand, so their rows are missing and the files show up at new paths.
    moved = execute("SELECT c.id, c.size_bytes, c.mtime_ns, a.name FROM asset_contents c JOIN assets a ON a.content_id=c.id LIMIT 1000").fetchall()
    connection.executemany("UPDATE asset_contents SET is_missing=1 WHERE id=?", [(row[0],) for row in moved])
    connection.commit()

    def relink_in_memory():
        missing = {}
        for content_id, size_bytes, mtime_ns, path in execute("SELECT id, size_bytes, mtime_ns, path FROM asset_contents WHERE is_missing=1"):
            missing.setdefault((size_bytes, mtime_ns, path.rsplit("/", 1)[-1]), []).append(content_id)
        if sum(len(missing.get((s, m, n), [])) == 1 for _, s, m, n in moved) != len(moved):
            raise SystemExit("re-link did not find exactly one row for every moved file")

    results["re-link 1,000 moved files: one query for the missing rows, matched in memory"] = timed(runs, relink_in_memory)
    one = moved[0]
    per_file = timed(runs, lambda: execute(
        "SELECT id, path FROM asset_contents WHERE is_missing=1 AND size_bytes=? AND mtime_ns=?", one[1:3]).fetchall())
    results["re-link 1,000 moved files: one query per file (projected)"] = round(per_file * 1000, 1)
    connection.execute("UPDATE asset_contents SET is_missing=0")
    connection.commit()
    return results


def index_lifecycle(connection, library: Library, size: int, runs: int) -> dict:
    """What a trigram index costs beyond the queries: building it, and every insert and delete after."""
    execute = connection.execute
    library.rnd = random.Random(size + 1)
    new_rows = library.rows(size + 1, 10_000_000)
    state = {}

    def base_insert():
        rows = state["rows"] = [next(new_rows) for _ in range(100)]
        connection.executemany("INSERT INTO asset_contents(id, path, size_bytes, mtime_ns, is_missing, created_at) VALUES(?,?,?,?,0,?)",
                               [(r["content_id"], r["path"], r["size"], 0, r["created"]) for r in rows])
        connection.executemany("INSERT INTO assets(id, content_id, name, mime_type, created_at, updated_at, search_text) VALUES(?,?,?,?,?,?,?)",
                               [(r["id"], r["content_id"], r["name"], r["mime"], r["created"], r["created"], r["search_text"]) for r in rows])
        connection.executemany("INSERT INTO asset_tags(asset_id, tag_name, origin, added_at) VALUES(?,?,'automatic',?)",
                               [(r["id"], r["system_tag"], r["created"]) for r in rows])
        connection.executemany("INSERT INTO asset_user_tags(asset_id, tag_id) VALUES(?,?)", [(r["id"], t) for r in rows for t in r["tag_ids"]])
        connection.commit()

    def copy_insert():
        connection.executemany("INSERT INTO asset_search(asset_id, meta, text) VALUES(?,?,?)", [
            (r["id"], "|" + "|".join([f"user:{t}" for t in r["tag_names"]] + [f"model:{m}" for m in r["models"]]) + "|",
             " ".join([r["name"], *r["tag_names"], r["search_text"]])) for r in state["rows"]])
        connection.commit()

    def index_insert(table: str, select: str):
        connection.executemany(f"INSERT INTO {table} {select} WHERE a.id=?", [(r["id"],) for r in state["rows"]])
        connection.commit()

    def base_delete():
        ids = [(r["id"],) for r in state["rows"]]
        state["rowids"] = [execute("SELECT rowid FROM assets WHERE id=?", i).fetchone() for i in ids]
        connection.executemany("DELETE FROM assets WHERE id=?", ids)
        connection.executemany("DELETE FROM asset_contents WHERE id=?", [(r["content_id"],) for r in state["rows"]])
        connection.commit()

    def copy_delete():
        connection.executemany("DELETE FROM asset_search WHERE asset_id=?", [(r["id"],) for r in state["rows"]])
        connection.commit()

    def index_delete(table: str):
        connection.executemany(f"DELETE FROM {table} WHERE rowid=?", state["rowids"])
        connection.commit()

    select_a = "(rowid, name, search_text) SELECT a.rowid, a.name, a.search_text FROM assets a"
    select_b = "(rowid, text) SELECT a.rowid, s.text FROM assets a JOIN asset_search s ON s.asset_id=a.id"
    result = {"build_ms": {}, "index_mb": {}}
    for table, columns, select in (("fts_a", "name, search_text", select_a), ("fts_b", "text", select_b)):
        pages = execute("PRAGMA page_count").fetchone()[0]
        started = time.perf_counter()
        execute(f"CREATE VIRTUAL TABLE {table} USING fts5({columns}, tokenize='trigram')")
        execute(f"INSERT INTO {table} {select}")
        connection.commit()
        result["build_ms"][table] = round((time.perf_counter() - started) * 1000)
        grown = (execute("PRAGMA page_count").fetchone()[0] - pages) * execute("PRAGMA page_size").fetchone()[0]
        result["index_mb"][table] = round(grown / 1e6, 1)

    samples = {key: [] for key in ("insert", "insert copy", "insert index A", "insert index B",
                                   "delete", "delete copy", "delete index A", "delete index B")}
    steps = [("insert", base_insert), ("insert copy", copy_insert),
             ("insert index A", lambda: index_insert("fts_a", select_a)), ("insert index B", lambda: index_insert("fts_b", select_b)),
             ("delete", base_delete), ("delete copy", copy_delete),
             ("delete index A", lambda: index_delete("fts_a")), ("delete index B", lambda: index_delete("fts_b"))]
    for _ in range(runs):
        for key, step in steps:
            started = time.perf_counter()
            step()
            samples[key].append((time.perf_counter() - started) * 1000)
    result["per_100_assets_ms"] = {key: round(statistics.median(values), 2) for key, values in samples.items()}
    return result


def first_calls(path: str, cases: list[tuple]) -> dict:
    dropped = False
    if os.environ.get("BENCH_DROP_CACHES") == "1":
        dropped = subprocess.run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]).returncode == 0
    result = {"os_cache_dropped": dropped}
    for label, where, params, order, cursor in cases:
        connection = connect(path)
        result[label] = list_call(connection, where, params, 1, order, cursor)["p50"]
        connection.close()
    return result


def during_writes(path: str, library: Library, size: int, cases: list[tuple], runs: int) -> dict:
    """The panel keeps listing while a scan adds assets, and while a rescan rewrites metadata."""
    library.rnd = random.Random(size + 2)
    new_rows = library.rows(size + 20_000_000, 10_000_000)

    def insert(connection):
        insert_rows(connection, [next(new_rows) for _ in range(100)], False)

    def rescan(connection):
        first = library.rnd.randrange(1, size)
        connection.execute("UPDATE assets SET system_metadata=? WHERE rowid BETWEEN ? AND ?", (GENERATION, first, first + 99))

    result = {}
    for name, write in (("a scan inserts", insert), ("a rescan updates", rescan)):
        stop = threading.Event()
        batches = [0]

        def writer():
            connection = connect(path)
            while not stop.is_set():
                write(connection)
                connection.commit()
                batches[0] += 1
                time.sleep(0.005)
            connection.close()

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        reader = connect(path)
        try:
            result[name] = {label: list_call(reader, where, params, runs, order, cursor) for label, where, params, order, cursor in cases}
        finally:
            stop.set()
            thread.join()
            reader.close()
        if batches[0] == 0:
            raise SystemExit("the writer wrote nothing; the readers were not contended")
        result[name]["batches of 100 written meanwhile"] = batches[0]
    return result


def to_markdown(report: dict) -> str:
    lines = [f"### {report['size']:,} assets", "",
             f"Milliseconds, median of {report['runs']} runs. A list call is a page of {PAGE} plus the total.", "",
             "**Panel list calls**", "", "| case | rows | page | count | both p50 (p95) |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {label} | {r['hits']:,} | {r['page']:.1f} | {r['count']:.1f} | {r['p50']:.1f} ({r['p95']:.1f}) |" for label, r in report["panel"].items()]
    lines += ["", "**Other reads and writes**", "", "| operation | ms |", "|---|---:|"]
    lines += [f"| {label} | {value} |" for label, value in {**report["one_time"], **report["operations"]}.items()]
    migration = report["migration"]
    lines += ["", f"The kind migration updated {migration['updated']:,} of {migration['rows']:,} rows. The database was"
              f" {migration['database_mb']:,} MB, and the WAL file had grown to {migration['wal_mb']:,} MB when it committed."]
    life = report["index"]
    if life:
        per = life["per_100_assets_ms"]
        lines += ["", "**A trigram index over its life** (A = name + search text, B = one combined text)", "",
                  f"Build on existing rows: A {life['build_ms']['fts_a']:,} ms, {life['index_mb']['fts_a']} MB. "
                  f"B {life['build_ms']['fts_b']:,} ms, {life['index_mb']['fts_b']} MB.", "",
                  "| per 100 assets | no index | + combined text row (B only) | + index A | + index B |", "|---|---:|---:|---:|---:|",
                  f"| insert | {per['insert']} | {per['insert copy']} | {per['insert index A']} | {per['insert index B']} |",
                  f"| delete | {per['delete']} | {per['delete copy']} | {per['delete index A']} | {per['delete index B']} |"]
    lines += ["", "**Panel list calls under other conditions** (p50, p95 in brackets)", "",
              "| case | alone | while a scan inserts | while a rescan updates | alone, 256 MB page cache |", "|---|---:|---:|---:|---:|"]
    for label in report["big_cache"]:
        cells = [report["panel"][label], report["during_writes"]["a scan inserts"][label],
                 report["during_writes"]["a rescan updates"][label], report["big_cache"][label]]
        lines.append(f"| {label} | " + " | ".join(f"{c['p50']:.1f} ({c['p95']:.1f})" for c in cells) + " |")
    first = report["first_call"]
    cache = "OS file cache dropped" if first["os_cache_dropped"] else "OS file cache warm"
    lines += ["", f"**First list call on a new connection** ({cache}): "
              + ", ".join(f"{label} {value} ms" for label, value in first.items() if label != "os_cache_dropped"), ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", default="10000,100000")
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--json", help="write the raw numbers here")
    parser.add_argument("--markdown", help="append the summary here (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args()

    identity = {"commit": os.environ.get("GITHUB_SHA", "local"), "platform": platform.platform(), "machine": platform.machine(),
                "python": platform.python_version(), "sqlite": sqlite3.sqlite_version, "fts5_trigram": has_trigram()}
    markdown = ["## Asset design benchmark", "", ", ".join(f"{k}: `{v}`" for k, v in identity.items()), "",
                "No search index unless a row says so. Host timing varies; read the sizes of the differences, not single numbers.", ""]
    reports = []
    for size in [int(s) for s in args.sizes.split(",")]:
        runs = args.runs if size < 1_000_000 else min(args.runs, 5)  # a list call takes seconds at this size
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "assets.sqlite")
            library = Library()
            build(path, size, library, False)
            connection = connect(path)
            one_time, migration = prepare(connection, path)
            cases = panel_cases(connection, library, size)
            report = {
                "size": size,
                "runs": runs,
                "one_time": one_time,
                "migration": migration,
                "panel": {label: list_call(connection, where, params, runs, order, cursor) for label, where, params, order, cursor in cases},
                "operations": small_operations(connection, library, runs),
            }
            for kind in ("image", "audio"):
                if report["panel"][f"tab + kind = {kind}"]["hits"] != report["panel"][f"tab + kind = {kind}, from system_metadata"]["hits"]:
                    raise SystemExit(f"the kind column and system_metadata disagree on {kind}")
            connection.close()
            report["first_call"] = first_calls(path, [cases[0], cases[6]])
            chosen = [cases[0], cases[1], cases[6], cases[10]]
            connection = connect(path)
            connection.execute("PRAGMA cache_size=-262144")
            report["big_cache"] = {label: list_call(connection, where, params, runs, order, cursor) for label, where, params, order, cursor in chosen}
            connection.close()
            report["during_writes"] = during_writes(path, library, size, chosen, runs)
            connection = connect(path)
            report["index"] = index_lifecycle(connection, library, size, runs) if identity["fts5_trigram"] else None
            connection.close()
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
