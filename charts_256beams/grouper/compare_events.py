#!/usr/bin/env python
"""Compares the events two runs delivered to the sifter (sifter.log), event by event.

Used to check that a grouper change delivers the same as before (e.g. grouper v2 against pirate's toy grouper, or
the C grouping against the Python one). Only the chunks both runs processed are compared (at shutdown each one may
stop at a different chunk). An event is identified by (chunk, beam); DM, time, width and S/N are compared.

Usage: python compare_events.py RUN_A RUN_B
"""
import re
import sys
from pathlib import Path

HEAD = re.compile(r"fpga=\[(\d+):(\d+)\]")
EV = re.compile(r"beam_id=(\d+), dm=([\d.e+-]+), fpga_timestamp=(-?\d+), width=([\d.e+-]+) ms.*snr=([\d.e+-]+)")


def read(folder):
    """{(chunk_fpga_start, beam): (dm, fpga, width, snr)}"""
    ev, chunk = {}, None
    for line in (Path(folder) / "sifter.log").read_text(errors="replace").splitlines():
        if "FROM_SIMULATOR" in line:
            chunk = None
            continue
        m = HEAD.search(line)
        if m and "beamset" in line:
            chunk = int(m.group(1))
            continue
        m = EV.search(line)
        if m and chunk is not None:
            ev[(chunk, int(m.group(1)))] = (float(m.group(2)), int(m.group(3)), float(m.group(4)), float(m.group(5)))
    return ev


a, b = read(sys.argv[1]), read(sys.argv[2])
chunks = sorted({k[0] for k in a} & {k[0] for k in b})
ka = {k for k in a if k[0] in chunks}
kb = {k for k in b if k[0] in chunks}
common = ka & kb
different = [k for k in common if a[k] != b[k]]
print(f"common chunks: {len(chunks)} | events A: {len(ka)} | events B: {len(kb)} | "
      f"only in A: {len(ka - kb)} | only in B: {len(kb - ka)} | in both with different values: {len(different)}")
for k in sorted(different)[:10]:
    print("  different", k, a[k], b[k])
for k in sorted(ka - kb)[:5]:
    print("  only A", k, a[k])
for k in sorted(kb - ka)[:5]:
    print("  only B", k, b[k])
print("IDENTICAL" if not different and ka == kb else "DIFFERENCES")
