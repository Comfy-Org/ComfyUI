"""Comment out torch/CUDA pins in custom-node requirements files.

Node updates restore the upstream requirements.txt, which re-adds lines like
`torch>=2.0.0` or `torchvision==0.24.1+cu128`. Left alone, a later
`pip install -r` can swap the hand-built CUDA torch for a CPU wheel.

constraints.txt is the real guard -- it makes a bad install fail loudly instead
of silently downgrading. This script is the tidy-up pass so the pins never get
the chance to argue in the first place.

Idempotent and silent unless it actually changes something. Run from
run_comfyui.bat before ComfyUI starts.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARK = "# [pinned in ComfyUI/constraints.txt] "

# Package names whose version pins must never reach pip.
PACKAGES = r"torch|torchvision|torchaudio|xformers|triton|triton-windows|flash-attn|flash_attn|sageattention|nvidia-[a-z0-9-]+"

# A requirement line: optional whitespace, the package, then a version
# specifier / extras / marker. Bare `torch` with no specifier counts too.
LINE = re.compile(rf"^(\s*)({PACKAGES})\s*(\[[^\]]*\])?\s*([=<>!~;].*)?$", re.I)


def scrub(path: Path) -> int:
    try:
        original = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return 0

    out, changed = [], 0
    for line in original.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and LINE.match(line.rstrip("\r\n")):
            out.append(MARK + line)
            changed += 1
        else:
            out.append(line)

    if changed:
        path.write_text("".join(out), encoding="utf-8")
    return changed


def main() -> int:
    targets = sorted(ROOT.glob("custom_nodes/*/requirements*.txt"))
    total, touched = 0, []
    for path in targets:
        n = scrub(path)
        if n:
            total += n
            touched.append((path.relative_to(ROOT), n))

    if total:
        print(f"[scrub-torch-pins] neutralised {total} pin(s) in {len(touched)} file(s):")
        for rel, n in touched:
            print(f"[scrub-torch-pins]   {n:>2}  {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
