"""Compare the same FFN tensors inside the sampler and in a fresh process."""
import argparse
import logging
import os
import tempfile
from contextlib import contextmanager
from threading import Event, Thread
from pathlib import Path
from statistics import median
from time import perf_counter

import torch


@contextmanager
def sample_gt_clock(label, windows):
    counters = list(Path("/sys/class/drm").glob("card*/gt/gt*/rps_act_freq_mhz"))
    if len(counters) != 1:
        yield
        logging.info("Iris FFN %s GT frequency unavailable", label)
        return
    stop = Event()
    samples = []

    def poll():
        while not stop.wait(0.025):
            try:
                mhz = int(counters[0].read_text())
            except (OSError, ValueError):
                break
            samples.append((perf_counter(), mhz))

    worker = Thread(target=poll, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
    active = [mhz for stamp, mhz in samples if any(a <= stamp <= b for a, b in windows)]
    logging.info("Iris FFN %s GT_samples=%d median_MHz=%s", label, len(active),
                 median(active) if active else "unavailable")


def measure(x, w, linear, sync, label):
    logging.info("Iris FFN %s device=%s torch=%s precision=%s threads=%d strides=%s/%s",
                 label, x.device, torch.__version__, torch.get_float32_matmul_precision(),
                 torch.get_num_threads(), x.stride(), w.stride())
    times = []
    windows = []
    with sample_gt_clock(label, windows):
        for i in range(6):
            sync()
            start = perf_counter()
            value = linear(x, w)
            sync()
            end = perf_counter()
            windows.append((start, end))
            times.append((end - start) * 1000)
            if i == 0:
                output = value
            del value
    logging.info("Iris FFN %s first_ms=%.2f warm_median_ms=%.2f samples_ms=%s",
                 label, times[0], median(times[1:]), [round(t, 2) for t in times])
    return output


def capture(path, x, w, linear):
    sync = torch.xpu.current_stream(x.device).synchronize
    output = measure(x, w, linear, sync, "live")
    data = dict(x=x.detach().cpu(), w=w.detach().cpu(), reference=output.detach().cpu(),
                threads=torch.get_num_threads(), precision=torch.get_float32_matmul_precision())
    check = measure(data["x"].to(x.device), data["w"].to(w.device), linear, sync, "reuploaded")
    logging.info("Iris FFN reuploaded exact=%s", torch.equal(check.cpu(), data["reference"]))
    # Publish only a complete capture. Never overwrite a previous experiment.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt") as tmp:
        torch.save(data, tmp)
        tmp.flush()
        os.link(tmp.name, path)
    logging.info("Iris FFN capture ready: %s", path)
    return output


def sustain(x, w, sync, seconds):
    # Sample the i915 GT on single-GT systems only.
    counters = list(Path("/sys/class/drm").glob("card*/gt/gt*/rps_act_freq_mhz"))
    freq = counters[0] if len(counters) == 1 else None
    start = perf_counter()
    last_report = start
    times, clocks = [], []
    while perf_counter() - start < seconds:
        tick = perf_counter()
        out = torch.nn.functional.linear(x, w)
        sync()
        now = perf_counter()
        times.append((now - tick) * 1000)
        del out
        if freq is not None:
            try:
                clocks.append(int(freq.read_text()))
            except (OSError, ValueError):
                freq = None
        if now - last_report >= 10 or now - start >= seconds:
            logging.info("Iris FFN sustained elapsed_s=%.1f calls=%d median_ms=%.2f "
                         "sampled_GT_MHz=%s", now - start, len(times), median(times),
                         median(clocks) if clocks else "unavailable")
            last_report = now
            times.clear()
            clocks.clear()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--sustain-seconds", type=int, default=0,
                        help="Continue replaying the resident projection and report 10-second windows")
    args = parser.parse_args()
    if args.sustain_seconds < 0:
        parser.error("--sustain-seconds must be nonnegative")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    replay(args.capture, "standalone", sustain_seconds=args.sustain_seconds)


@torch.inference_mode()
def replay(path, label, *, sustain_seconds=0):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if label == "standalone":
        torch.set_num_threads(data["threads"])
        torch.set_float32_matmul_precision(data["precision"])
    device = torch.device("xpu:0")
    x, w = (data[k].to(device) for k in ("x", "w"))
    sync = torch.xpu.current_stream(device).synchronize
    out = measure(x, w, torch.nn.functional.linear, sync, label)
    logging.info("Iris FFN %s exact=%s", label, torch.equal(out.cpu(), data["reference"]))
    if sustain_seconds:
        sustain(x, w, sync, sustain_seconds)


if __name__ == "__main__":
    main()
