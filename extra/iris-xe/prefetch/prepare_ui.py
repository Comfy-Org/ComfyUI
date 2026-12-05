"""Prepare isolated plugin links and the exact cup UI graph for a manual A/B."""
import fcntl
import os
from pathlib import Path
import shutil
import socket

HERE = Path(__file__).resolve().parent
APP = HERE.parents[2]
UI = HERE / "ui"

def main():
    bench_lock = Path(os.environ.get("LTX25_IRIS_BENCH_LOCK", HERE / "results/bench.lock"))
    if bench_lock.exists():
        with bench_lock.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Benchmark still running; wait for the paired run to finish")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", int(os.environ.get("COMFY_PORT", "8188")))) == 0:
            raise SystemExit("Port already occupied; stop the current server before running this launcher")
    UI.mkdir(exist_ok=True)
    for name in ("models", "input"):
        dest = UI / name
        if not dest.exists():
            dest.symlink_to(APP / name, target_is_directory=True)
    plugins = UI / "custom_nodes"
    plugins.mkdir(exist_ok=True)
    for source in (APP / "custom_nodes").iterdir():
        if source.name.startswith((".", "__")):
            continue
        dest = plugins / source.name
        if not dest.exists():
            dest.symlink_to(source)
    plugin = plugins / "iris_single_weight_prefetch"
    plugin.mkdir(exist_ok=True)
    shutil.copyfile(HERE / "ui_plugin.py", plugin / "__init__.py")
    shutil.copyfile(HERE / "prefetch.py", plugin / "prefetch.py")
    source = HERE / "LTX25_T2V_Cup_Q5_9f_Prefetch_AB.json"
    dest = APP / "user/default/workflows" / source.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    print("Manual cup workflow:", dest)

if __name__ == "__main__":
    main()
