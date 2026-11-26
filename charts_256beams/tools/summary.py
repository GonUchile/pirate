#!/usr/bin/env python
"""Summary of a chain run: events, FETCH classification, baseband flags and latencies.

Usage: python summary.py RUN_FOLDER   → prints and writes RUN_FOLDER/summary.md
"""
import csv
import sys
from pathlib import Path

import numpy as np


def read(p):
    return list(csv.DictReader(open(p))) if p.exists() else []


def pct(x, q):
    return f"{np.percentile(x, q):.2f}" if len(x) else "—"


def main():
    d = Path(sys.argv[1])
    ev, bb, fe = read(d / "sifter_events.csv"), read(d / "baseband_flags.csv"), read(d / "fetch_events.csv")
    lat = np.array([float(r["latency_s"]) for r in ev])
    lat_c = np.array([float(r["latency_s"]) for r in ev if r["classified"] == "1"])
    classified = [r for r in fe if r["classified"] == "1"]
    reasons = {}
    for r in fe:
        if r["classified"] != "1" and r["reason"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    ms = {k: np.array([float(r[k]) for r in classified]) for k in ("ms_raw", "ms_images", "ms_network")}
    t = [float(r["t_received_unix"]) for r in ev]
    dur = (max(t) - min(t)) if t else 0.0
    lines = [
        f"# Summary of {d.name}",
        "",
        f"- Duration with events: {dur / 60:.1f} min · events at the sifter: {len(ev)}",
        f"- Classified by FETCH: {len(classified)} · not classified, by reason: {reasons or '—'}",
        f"- Baseband flags: {sum(r['flag'] == 'BASEBAND' for r in bb)} in time, "
        f"{sum(r['flag'] == 'BASEBAND_LATE' for r in bb)} late",
        "",
        "| Latency (s), arrival at the bottom edge → sifter | p50 | p90 | max |",
        "|---|---|---|---|",
        f"| All events | {pct(lat, 50)} | {pct(lat, 90)} | {pct(lat, 100)} |",
        f"| Classified by FETCH | {pct(lat_c, 50)} | {pct(lat_c, 90)} | {pct(lat_c, 100)} |",
        "",
        "| FETCH per message (ms) | p50 | p90 | max |",
        "|---|---|---|---|",
    ] + [f"| {k} | {pct(v, 50)} | {pct(v, 90)} | {pct(v, 100)} |" for k, v in ms.items()]
    text = "\n".join(lines) + "\n"
    (d / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
