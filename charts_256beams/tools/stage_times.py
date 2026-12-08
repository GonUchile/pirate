#!/usr/bin/env python
"""Average time per pipeline stage, per event, for one run (pirate environment).

Stages, from the burst reaching the bottom of the band to the baseband sifter:
  chunk fill   nominal end of the chunk holding the event − arrival at the bottom of the band
  transport    chunk fully received by pirate − nominal end of the chunk (kotekan sending + network)
  pirate       chunk fully dedispersed − chunk fully received
  grouper      fetch_stage receives the event − chunk fully dedispersed
  FETCH        fetch_stage sends it on − fetch_stage receives it: queue (fetch_stage handles one grouper
               message at a time, so a message waits while the previous one is still being processed), raw
               data, the wait for the grouper's DM-time window (what is left), images and CNN
  sifter       sifter receives it − fetch_stage sends it
The nominal chunk end comes from unix_ns_at_seq_0 (run_info.yaml, written by the ms-x00 side). Without
ring_timing.csv (runs before 2026-12-02) transport, pirate and grouper are reported together.
Averages, so the stages add up to the total.

Usage: python stage_times.py runs/<run>
"""
import csv
import statistics as st
import sys
from pathlib import Path

import yaml

SEQ_NS = 3333                      # one fpga seq: 1.06656 ms / 320
SEQ_PER_CHUNK = 2048 * 320


def main():
    run = Path(sys.argv[1])
    u0 = yaml.safe_load(open(run / "run_info.yaml"))["unix_ns_at_seq_0"] * 1e-9
    ring = {}
    if (run / "ring_timing.csv").exists():
        ring = {int(r["ichunk"]): (float(r["t_assembled_unix"]), float(r["t_processed_unix"]))
                for r in csv.DictReader(open(run / "ring_timing.csv"))}
    fetch_rows = list(csv.DictReader(open(run / "fetch_events.csv")))
    fetch = {(r["chunk_fpga_start"], r["beam"], r["fpga"]): r for r in fetch_rows}
    # one grouper message per chunk; queue = time it waited for the previous message to be sent on
    msgs = sorted({r["chunk_fpga_start"]: (float(r["t_received_unix"]), float(r["t_sent_unix"])) for r in fetch_rows}.items(),
                  key=lambda kv: kv[1][0])
    queue = {msgs[0][0]: 0.0}
    for (_, (_, tx_prev)), (k, (rx, _)) in zip(msgs, msgs[1:]):
        queue[k] = max(0.0, tx_prev - rx)

    rows = []
    for e in csv.DictReader(open(run / "sifter_events.csv")):
        f = fetch.get((e["chunk_fpga_start"], e["beam"], e["fpga"]))
        if not f or not f["ms_raw"]:
            continue                                     # not classified: no FETCH timings
        ichunk = int(e["chunk_fpga_start"]) // SEQ_PER_CHUNK
        t_edge = float(e["t_edge_unix"])
        t_end = u0 + (ichunk + 1) * SEQ_PER_CHUNK * SEQ_NS * 1e-9
        t_rx, t_tx, t_sift = float(f["t_received_unix"]), float(f["t_sent_unix"]), float(e["t_received_unix"])
        raw, img, cnn = (float(f[k] or 0) / 1e3 for k in ("ms_raw", "ms_images", "ms_network"))
        r = {"chunk fill": t_end - t_edge}
        if ichunk in ring:
            t_asm, t_proc = ring[ichunk]
            r.update({"transport": t_asm - t_end, "pirate": t_proc - t_asm, "grouper": t_rx - t_proc})
        elif ring:
            continue                                     # chunk missing from ring_timing.csv
        else:
            r["transport + pirate + grouper"] = t_rx - t_end
        # FETCH: queue, raw frames, then the wait for the grouper's DM-time window (the rest), then images and CNN
        q = queue[e["chunk_fpga_start"]]
        r.update({"FETCH queue": q, "FETCH raw data": raw, "FETCH DM-time window": (t_tx - t_rx) - q - raw - img - cnn,
                  "FETCH images": img, "FETCH CNN": cnn, "sifter": t_sift - t_tx})
        r["total"] = t_sift - t_edge
        rows.append(r)

    print(f"# {run.name}: {len(rows)} classified events" + ("" if ring else " (no ring_timing.csv)"))
    print(f"{'stage':<30}{'average':>9}{'median':>9}{'max':>9}")
    for k in rows[0]:
        v = sorted(r[k] for r in rows)
        print(f"{k:<30}{st.mean(v):>9.3f}{v[len(v) // 2]:>9.3f}{v[-1]:>9.3f}")


if __name__ == "__main__":
    main()
