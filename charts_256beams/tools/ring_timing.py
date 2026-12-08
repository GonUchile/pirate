#!/usr/bin/env python
"""Wall-clock time at which pirate finishes receiving and finishes processing each chunk (pirate environment).

Polls GetStatus every --period seconds and writes OUT/ring_timing.csv with one row per chunk:
    ichunk, t_assembled_unix, t_processed_unix
t_assembled: the last frame of the chunk (all beams) has arrived from the network (rb_assembled crossed the chunk).
t_processed: the GPU has dedispersed the whole chunk (rb_processed crossed it); the grouper gets its output then.
With the timestamps of fetch_events.csv this splits "transport + pirate + grouper" (see stage_times.py):
    transport = t_assembled − nominal end of the chunk,  pirate = t_processed − t_assembled,
    grouper   = t_received at fetch_stage − t_processed.
Resolution: the polling period (10 ms by default). Does not touch pirate; it only reads its status.

Usage: python ring_timing.py --pirate 127.0.0.1:6000 --nbeams 256 --out OUT
"""
import argparse
import csv
import time
from pathlib import Path

from pirate_frb.rpc import FrbSearchClient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pirate", default="127.0.0.1:6000")
    ap.add_argument("--nbeams", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--period", type=float, default=0.01)
    a = ap.parse_args()

    client = None
    while client is None:
        try:
            client = FrbSearchClient(a.pirate)
            client.get_status()
        except Exception:
            client = None
            time.sleep(1)
    print(f"ring_timing: connected to {a.pirate}, polling every {a.period * 1e3:.0f} ms", flush=True)

    last_asm = last_proc = None          # last completed chunk index seen
    t_asm = {}
    with open(a.out / "ring_timing.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ichunk", "t_assembled_unix", "t_processed_unix"])
        while True:
            try:
                st = client.get_status()
            except Exception as e:                       # server gone: end of the run
                print(f"ring_timing: GetStatus failed ({e!r}); stopping", flush=True)
                return
            now = time.time()
            asm = st.rb_assembled // a.nbeams - 1        # last chunk with every beam assembled
            proc = st.rb_processed // a.nbeams - 1       # last chunk fully processed by the GPU
            if last_asm is None:
                last_asm, last_proc = asm, proc          # chunks finished before we started: no time
            for k in range(last_asm + 1, asm + 1):
                t_asm[k] = now
            last_asm = max(last_asm, asm)
            for k in range(last_proc + 1, proc + 1):
                if k in t_asm:
                    w.writerow([k, f"{t_asm.pop(k):.3f}", f"{now:.3f}"])
                    fh.flush()
            last_proc = max(last_proc, proc)
            time.sleep(a.period)


if __name__ == "__main__":
    main()
