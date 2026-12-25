import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("numba")

REPO_ROOT = Path(__file__).resolve().parents[2]

# numba launches its OpenMP pool once per process, so the check needs a fresh interpreter.
CHILD = textwrap.dedent("""
    import numba
    import numpy as np
    import torch
    from comfy.cli_args import args as cli_args

    if not torch.cuda.is_available():
        cli_args.cpu = True

    from comfy_extras.mesh3d.uv_unwrap import pack

    n = 64
    quad_uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) * 0.05
    quad_faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    before = torch.get_num_threads()
    out = pack.pack_bitmap_concat(
        np.tile(quad_uvs, (n, 1)), np.arange(n + 1, dtype=np.int64) * 4,
        np.tile(quad_faces, (n, 1)), np.arange(n + 1, dtype=np.int64) * 2,
        np.full(n, 0.0025), np.full(n, 0.0025))
    assert (out[0] >= 0).all()
    assert numba.get_num_threads() == numba.config.NUMBA_NUM_THREADS
    print(before, torch.get_num_threads())
""")


def test_pack_bitmap_concat_keeps_torch_thread_count():
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    res = subprocess.run([sys.executable, "-c", CHILD], cwd=REPO_ROOT, env=env,
                         capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr
    before, after = res.stdout.split()[-2:]
    assert after == before, f"torch threads changed from {before} to {after}"
