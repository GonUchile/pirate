#!/usr/bin/env python
"""Compares the metadata sent by the X-engine with pirate's dedispersion config (pirate environment).

pirate overwrites zone_freq_edges, time_sample_ms and beams_per_gpu with the metadata, but the tree (and its maximum
DM) was planned with the config: if they differ, it searches with a different DM range than intended. This tool waits
for the first sender and compares. Exit code 0 if everything matches, 1 if something does not, 2 if no metadata
arrived in time.

Usage: python verify_metadata.py DEDISPERSION_CONFIG.yml [--pirate 127.0.0.1:6000] [--wait 600]
"""
import argparse
import sys
import time

import yaml
from pirate_frb.rpc import FrbSearchClient


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="pirate dedispersion config (configs/dedispersion_256b.yml)")
    ap.add_argument("--pirate", default="127.0.0.1:6000")
    ap.add_argument("--wait", type=float, default=600, help="maximum seconds waiting for the first sender")
    ap.add_argument("--any-beams", action="store_true", help="do not require the same number of beams (pirate adapts)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    t_lim = time.time() + a.wait
    xmd = None
    with FrbSearchClient(a.pirate) as c:
        while time.time() < t_lim:
            try:
                s = c.xengine_metadata_yaml_string          # property; raises RuntimeError until they arrive
                if s:
                    xmd = yaml.safe_load(s)
                    break
            except Exception:
                pass
            time.sleep(2)
    if xmd is None:
        print(f"verify_metadata: no X-engine metadata arrived in {a.wait:.0f} s")
        return 2
    t_ms = int(xmd["dt_ns_per_seq"]) * int(xmd["seq_per_frb_time_sample"]) / 1e6
    rows = [
        ("zone_nfreq", list(cfg["zone_nfreq"]), [int(v) for v in xmd["zone_nfreq"]], lambda p, x: p == x),
        ("zone_freq_edges (MHz)", list(cfg["zone_freq_edges"]), [float(v) for v in xmd["zone_freq_edges"]],
         lambda p, x: len(p) == len(x) and all(abs(u - v) <= 1e-3 for u, v in zip(p, x))),
        ("time_sample_ms", float(cfg["time_sample_ms"]), t_ms, lambda p, x: abs(p - x) <= 1e-6),
        ("beams", int(cfg["beams_per_gpu"]), len(xmd.get("beam_ids", [])),
         (lambda p, x: True) if a.any_beams else (lambda p, x: p == x)),
    ]
    ok = True
    print(f"{'field':<24}{'pirate':<34}{'X-engine':<34}")
    for name, p, x, same in rows:
        good = same(p, x)
        ok &= good
        print(f"{name:<24}{str(p):<34}{str(x):<34}{'OK' if good else 'DIFFERENT'}")
    chans = xmd.get("freq_channels")
    if chans is not None:
        print(f"freq_channels of this sender: {len(chans)} channels ({min(chans)}–{max(chans)})")
    print("verify_metadata:", "everything matches" if ok else "DIFFERENCES: fix the dedispersion config")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
