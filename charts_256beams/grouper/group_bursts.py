"""Per-burst grouping of grouper v2: C version (group_bursts.c, via ctypes) and Python reference version.

Both apply the same rule in the same order (by beam and descending S/N, stable order), so they must give exactly the
same events; grouper v2 can run both and compare them (--group verify).

prev = (beam, t_top, S/N) of the candidates accepted in the previous chunk, sorted by beam.
They return (everything, accepted, new_prev): indices of the events (S/N > threshold) and of those that go to the
sifter (k per beam), in beam order and descending S/N, and the accepted ones of this chunk for the next one.
"""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC, LIB = HERE / "group_bursts.c", HERE / "libgroup_bursts.so"  # not group_bursts.so: it would shadow group_bursts.py on import
EMPTY = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
_lib = None


def _load():
    if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(SRC), "-o", str(LIB), "-lm"], check=True)
    lib = ctypes.CDLL(str(LIB))
    P = np.ctypeslib.ndpointer
    lib.group_bursts.restype = ctypes.c_long
    lib.group_bursts.argtypes = [ctypes.c_long, P(np.int64, flags="C"), P(np.float64, flags="C"), P(np.float64, flags="C"),
                                 P(np.uint8, flags="C"), ctypes.c_long, P(np.int64, flags="C"), P(np.float64, flags="C"),
                                 P(np.float64, flags="C"), ctypes.c_double, ctypes.c_double, ctypes.c_long,
                                 P(np.uint8, flags="C"), P(np.uint8, flags="C"), P(np.uint8, flags="C")]
    return lib


def candidate_order(hb, snr):
    """By ascending beam and descending S/N; stable on ties."""
    return np.lexsort((-np.asarray(snr, np.float64), np.asarray(hb)))


def group_c(hb, t, snr, remove, prev, tol, threshold, k):
    global _lib
    if _lib is None:
        _lib = _load()
    o = candidate_order(hb, snr)
    b = np.ascontiguousarray(np.asarray(hb)[o], np.int64)
    tt = np.ascontiguousarray(np.asarray(t)[o], np.float64)
    ss = np.ascontiguousarray(np.asarray(snr)[o], np.float64)
    qq = np.ascontiguousarray(np.asarray(remove)[o], np.uint8)
    pb, pt, ps = (np.ascontiguousarray(x, d) for x, d in zip(prev, (np.int64, np.float64, np.float64)))
    n = len(o)
    acc, evr, acp = np.zeros(n, np.uint8), np.zeros(n, np.uint8), np.zeros(n, np.uint8)
    if _lib.group_bursts(n, b, tt, ss, qq, len(pb), pb, pt, ps, float(tol), float(threshold), int(k), acc, evr, acp) < 0:
        raise MemoryError("group_bursts.c: out of memory")
    m = acc.astype(bool)
    return o[evr.astype(bool)].tolist(), o[acp.astype(bool)].tolist(), (b[m], tt[m], ss[m])


def group_python(hb, t, snr, remove, prev, tol, threshold, k):
    """Reference: the original grouper v2 loop, walking the candidates in the same order as the C version."""
    previous = {}
    for bb, tp, sp in zip(*prev):
        previous.setdefault(int(bb), []).append((float(tp), float(sp)))
    t = np.asarray(t, np.float64)
    s = np.asarray(snr, np.float64)
    everything, accepted, acc = [], [], []
    b_cur, seen, nb = None, [], 0
    for i in candidate_order(hb, snr):
        b = int(hb[i])
        if b != b_cur:
            b_cur, seen, nb = b, list(previous.get(b, [])), 0
        if remove[i]:
            continue
        if any(abs(t[i] - tp) <= tol and sp >= s[i] for tp, sp in seen):
            continue
        seen.append((t[i], s[i]))
        acc.append(i)
        if s[i] > threshold:
            everything.append(int(i))
            if nb < k:
                accepted.append(int(i))
                nb += 1
    acc = np.array(acc, dtype=np.int64)
    return everything, accepted, (np.asarray(hb)[acc].astype(np.int64), t[acc], s[acc])
