"""Times the file work of the asset management designs: what a rescan reads from each file,
and what folder operations do on disk. Not a test, and no number gates a merge.

1. Rescan throughput per file type, with the extractors Core has today
   (``extract_image_dimensions``, ``extract_video_metadata``), next to a plain ``os.stat``
   as the automatic scan does. The two modules are loaded by path, because importing the
   ``app.assets.services`` package pulls in the server's database setup.
   Reading the embedded prompt out of a PNG stands in for the generation info extractor,
   which does not exist yet: it is the part of that work that touches the file.
2. Folder work on disk in a generated output tree: listing the folders, resolving a
   requested path to the name the disk has, moving and deleting files, renaming a folder,
   and the copy that replaces a rename across disks.

    python tests-unit/assets_test/benchmarks/asset_files_benchmark.py --files 10000,100000
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time

import av
from PIL import Image
from PIL.PngImagePlugin import PngInfo

SERVICES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "app", "assets", "services")


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SERVICES, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXTRACTORS = {"image": load("image_dimensions").extract_image_dimensions, "video": load("video_metadata").extract_video_metadata}

MEDIA_FILES = 500
PROMPT = json.dumps({str(i): {"class_type": "CLIPTextEncode", "inputs": {"text": "a very cute anime girl with massive fennec ears " * 4, "clip": ["4", 1]}}
                     for i in range(150)})


def media_samples() -> dict[str, tuple[str, bytes]]:
    """One file per type, as bytes. Pixel data is noise-free, so the files are small; headers are real."""
    image = Image.new("RGB", (1024, 1024), (40, 90, 160))
    info = PngInfo()
    info.add_text("prompt", PROMPT)
    info.add_text("workflow", PROMPT)
    samples = {}
    for label, kind, mime, options in (("PNG with an embedded workflow", "PNG", "image/png", {"pnginfo": info}),
                                       ("WebP", "WEBP", "image/webp", {}), ("JPEG", "JPEG", "image/jpeg", {})):
        buffer = io.BytesIO()
        image.save(buffer, kind, **options)
        samples[label] = (mime, buffer.getvalue())
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        frame = av.VideoFrame.from_image(image.resize((640, 360)))
        for _ in range(48):
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    samples["MP4, 2 seconds"] = ("video/mp4", buffer.getvalue())
    return samples


def read_embedded_prompt(path: str) -> int:
    with Image.open(path) as image:
        return len(json.loads(image.info["prompt"]))


def rescan(directory: str) -> list[dict]:
    results = []
    for index, (label, (mime, data)) in enumerate(media_samples().items()):
        folder = os.path.join(directory, f"media{index}")
        os.mkdir(folder)
        paths = [os.path.join(folder, f"ComfyUI_{i:05d}_.bin") for i in range(MEDIA_FILES)]
        for path in paths:
            with open(path, "wb") as handle:
                handle.write(data)
        readers = [("os.stat only", os.stat), ("extract media metadata", lambda path: EXTRACTORS[mime.split("/")[0]](path, mime))]
        if label.startswith("PNG"):
            readers.append(("open and parse the embedded prompt", read_embedded_prompt))
        row = {"type": label, "bytes": len(data)}
        for name, reader in readers:
            if reader(paths[0]) is None:
                raise SystemExit(f"{name} read nothing from a {label} file")
            started = time.perf_counter()
            for path in paths:
                reader(path)
            row[name] = round(MEDIA_FILES / (time.perf_counter() - started))
        results.append(row)
    return results


def resolve_on_disk(root: str, requested: str) -> str | None:
    """The name the disk has for a requested folder path, whatever case the request used."""
    current, found = root, []
    for part in requested.split("/"):
        with os.scandir(current) as entries:
            name = next((e.name for e in entries if e.is_dir() and e.name.casefold() == part.casefold()), None)
        if name is None:
            return None
        found.append(name)
        current = os.path.join(current, name)
    return "/".join(found)


def median_ms(runs: int, action, undo=None) -> float:
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        action()
        samples.append((time.perf_counter() - started) * 1000)
        if undo:
            undo()
    return round(statistics.median(samples), 3)


def folders(directory: str, files: int, runs: int) -> dict:
    """An output tree shaped like the design benchmark's: 40% in the root, the rest in 24 folders, a third of those one level deeper."""
    root = os.path.join(directory, f"output{files}")
    started = time.perf_counter()
    for i in range(files):
        folder = root if i % 5 < 2 else os.path.join(root, f"Project{i % 40}", *(["final"] if i % 3 == 0 else []))
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f"ComfyUI_{i:07d}_.png"), "wb") as handle:
            handle.write(b"0" * 1024)
    results = {"create the tree (setup, not part of any design)": round((time.perf_counter() - started) * 1000)}

    def list_folders():
        found, stack = [], [root]
        while stack:
            with os.scandir(stack.pop()) as entries:
                for entry in entries:
                    if entry.is_dir() and not entry.name.startswith("."):
                        found.append(entry.path)
                        stack.append(entry.path)
        return found

    results[f"list every folder from disk ({len(list_folders())} folders)"] = median_ms(runs, list_folders)
    if resolve_on_disk(root, "project7/FINAL") != "Project7/final":
        raise SystemExit("resolving a path in another case did not return the name on disk")
    results["resolve a requested path to its name on disk, 2 levels"] = median_ms(runs, lambda: resolve_on_disk(root, "project7/FINAL"))

    source, target = os.path.join(root, "Project7"), os.path.join(root, "Project8")
    names = sorted(name for name in os.listdir(source) if name.endswith(".png"))[:20]

    def move(a: str, b: str):
        for name in names:
            os.rename(os.path.join(a, name), os.path.join(b, name))

    results["move 20 files into another folder (rename)"] = median_ms(runs, lambda: move(source, target), lambda: move(target, source))
    inside = sum(len(found) for _, _, found in os.walk(source))
    renamed = os.path.join(root, "Renamed7")
    results[f"rename a folder that holds {inside:,} files"] = median_ms(runs, lambda: os.rename(source, renamed), lambda: os.rename(renamed, source))

    def copy(a: str, b: str):
        for name in names:
            shutil.copy2(os.path.join(a, name), os.path.join(b, name))
            os.remove(os.path.join(a, name))

    big = os.path.join(source, names[0])
    with open(big, "wb") as handle:
        handle.write(b"0" * 5_000_000)
    for name in names[1:]:
        shutil.copyfile(big, os.path.join(source, name))
    results["move 20 files of 5 MB by copy and delete, as across disks"] = median_ms(runs, lambda: copy(source, target), lambda: copy(target, source))

    def delete():
        for name in names:
            os.remove(os.path.join(source, name))

    def restore():
        for name in names:
            shutil.copyfile(os.path.join(target, "keep.bin"), os.path.join(source, name))

    shutil.copyfile(big, os.path.join(target, "keep.bin"))
    results["delete 20 files of 5 MB"] = median_ms(runs, delete, restore)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", default="10000,100000")
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--json", help="write the raw numbers here")
    parser.add_argument("--markdown", help="append the summary here (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args()

    identity = {"commit": os.environ.get("GITHUB_SHA", "local"), "platform": platform.platform(), "machine": platform.machine(),
                "python": platform.python_version(), "pillow": Image.__version__, "av": av.__version__}
    with tempfile.TemporaryDirectory() as directory:
        report = {"rescan": rescan(directory),
                  "folders": {files: folders(directory, files, args.runs) for files in [int(f) for f in args.files.split(",")]}}
    columns = ["os.stat only", "extract media metadata", "open and parse the embedded prompt"]
    lines = ["## Asset files benchmark", "", ", ".join(f"{k}: `{v}`" for k, v in identity.items()), "",
             "Local disk of the runner, file cache warm. A network drive or a spinning disk will be slower.", "",
             f"**Rescan: files per second**, {MEDIA_FILES} files per type", "",
             "| type | file size | " + " | ".join(columns) + " |", "|---|---:|" + "---:|" * len(columns)]
    lines += [f"| {row['type']} | {row['bytes']:,} B | " + " | ".join(f"{row[c]:,}" if c in row else "–" for c in columns) + " |"
              for row in report["rescan"]]
    for files, results in report["folders"].items():
        lines += ["", f"**Folder work on disk, {files:,} files in the output tree** (ms, median of {args.runs})", "", "| operation | ms |", "|---|---:|"]
        lines += [f"| {label} | {value} |" for label, value in results.items()]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text + "\n")
    if args.markdown:
        with open(args.markdown, "a", encoding="utf-8") as handle:
            handle.write(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"identity": identity, "report": report}, handle, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
