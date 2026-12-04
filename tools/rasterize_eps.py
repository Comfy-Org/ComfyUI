#!/usr/bin/env python3
import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image


VALID_EXTS = {".eps", ".ps"}


def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def rasterize_with_inkscape(input_path: Path, out_path: Path, dpi: int) -> tuple[bool, str]:
    inkscape = shutil.which("inkscape")
    if not inkscape:
        return False, "Inkscape not found"
    cmd = [
        inkscape,
        str(input_path),
        "--export-type=png",
        f"--export-filename={out_path}",
        f"--export-dpi={dpi}",
    ]
    code, out, err = run_cmd(cmd)
    if code == 0 and out_path.exists():
        return True, f"Inkscape OK ({out or 'no stdout'})"
    return False, f"Inkscape failed: {err or out or 'unknown error'}"


def rasterize_with_magick(input_path: Path, out_path: Path, dpi: int) -> tuple[bool, str]:
    magick = shutil.which("magick")
    if not magick:
        return False, "ImageMagick (magick) not found"
    cmd = [
        magick,
        "-density",
        str(dpi),
        str(input_path),
        "-alpha",
        "on",
        str(out_path),
    ]
    code, out, err = run_cmd(cmd)
    if code == 0 and out_path.exists():
        return True, f"ImageMagick OK ({out or 'no stdout'})"
    return False, f"ImageMagick failed: {err or out or 'unknown error'}"


def require_eps(path: Path) -> None:
    if path.suffix.lower() not in VALID_EXTS:
        raise ValueError(f"Input must be EPS/PS, got: {path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rasterize EPS/PS to PNG for ComfyUI preprocessing")
    parser.add_argument("input", type=Path, help="Input EPS/PS file")
    parser.add_argument("--dpi", type=int, default=600, help="Rasterization DPI (default: 600)")
    parser.add_argument("--out", type=Path, required=True, help="Output PNG path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    input_path = args.input.expanduser().resolve()
    out_path = args.out.expanduser().resolve()

    try:
        require_eps(input_path)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    if not input_path.exists():
        print(f"ERROR: Input not found: {input_path}", file=sys.stderr)
        return 2

    if args.dpi <= 0:
        print("ERROR: --dpi must be > 0", file=sys.stderr)
        return 2

    out_path.parent.mkdir(parents=True, exist_ok=True)

    tried = []
    ok, msg = rasterize_with_inkscape(input_path, out_path, args.dpi)
    tried.append(msg)
    if not ok:
        ok, msg = rasterize_with_magick(input_path, out_path, args.dpi)
        tried.append(msg)

    if not ok:
        print("ERROR: Could not rasterize EPS.", file=sys.stderr)
        print("Tried:", file=sys.stderr)
        for item in tried:
            print(f"- {item}", file=sys.stderr)
        print(
            "Install Inkscape or ImageMagick (with Ghostscript delegates) and retry.",
            file=sys.stderr,
        )
        return 1

    try:
        with Image.open(out_path) as im:
            width, height = im.size
            mode = im.mode
    except Exception as e:
        print(f"ERROR: Output created but unreadable: {e}", file=sys.stderr)
        return 1

    print(f"INPUT: {input_path}")
    print(f"OUTPUT: {out_path}")
    print(f"DPI: {args.dpi}")
    print(f"DIMENSIONS: {width}x{height}")
    print(f"MODE: {mode}")
    print(f"BACKEND: {tried[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
