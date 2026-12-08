"""Per-burst grouping by dispersion trajectory, for grouper_v2.py --group-mode track.

One pulse produces several peaks in pirate's map: besides the true (DM, width), the wide boxcars find it again at a
DM shifted by a few units, at a different arrival time and with almost the same S/N. Those peaks do not share t_top,
so grouping by |t_top - t_top'| (grouper_v2.py --group-mode v2) reports them as separate events. Here two peaks of the
same beam belong to the same burst when their dispersion trajectories touch inside the band.

group_track() groups one set of candidates. DelayedTrackGrouper applies it to a stream of chunks, deciding each chunk
one chunk late, so that a pulse whose strongest piece lands in the next chunk is still reported once.

Usage: python group_track.py --test [-n NITER]   (randomized comparison against a simple reference implementation)
"""
import numpy as np


def group_track(beam, t, dm, w, snr, k_band, tol=0.05, eps=0.05):
    """Groups candidates by dispersion trajectory.

    beam, t, dm, w, snr: 1-D arrays of the same length; t is the arrival time (s) at the bottom edge of the band and
    w the boxcar width (s). k_band: seconds of dispersion delay per unit DM across the whole band.

    Within each beam, from highest to lowest S/N, a candidate joins the group of the first earlier head whose
    trajectory crosses its own inside the band, or comes closer than tol + (w1 + w2)/2. The representative of a group
    is its narrowest candidate with S/N >= (1 - eps) * the head's S/N (on ties, the higher S/N): a narrow pulse is then
    reported with its own width, not with the wide boxcar that found it with a shifted DM.

    Returns (gid, reps): gid[i] is the index of the head of i's group; reps holds one representative index per group.
    """
    beam, t, dm, w, snr = (np.asarray(x) for x in (beam, t, dm, w, snr))
    n = len(snr)
    gid = np.full(n, -1, np.int64)
    reps = []
    if n == 0:
        return gid, np.zeros(0, np.int64)
    order = np.lexsort((-snr, beam))
    bs = beam[order]
    cuts = np.flatnonzero(np.diff(bs)) + 1
    for idx in np.split(order, cuts):
        heads = []
        for i in idx:
            if heads:
                # Two trajectories differ linearly in f^-2, so they touch inside the band iff the time differences
                # at the two edges have opposite signs, or one of them is within the tolerance.
                h = np.asarray(heads)
                d_lo = t[i] - t[h]
                d_hi = d_lo - (dm[i] - dm[h]) * k_band
                join = (d_lo * d_hi <= 0) | (np.minimum(np.abs(d_lo), np.abs(d_hi)) <= tol + 0.5 * (w[i] + w[h]))
                if join.any():
                    gid[i] = h[np.argmax(join)]
                    continue
            heads.append(i)
            gid[i] = i
        for hd in heads:
            mem = idx[gid[idx] == hd]
            ok = mem[snr[mem] >= (1.0 - eps) * snr[hd]]
            reps.append(ok[np.lexsort((-snr[ok], w[ok]))[0]])
    return gid, np.asarray(reps, np.int64)


class DelayedTrackGrouper:
    """Streams group_track() over chunks, deciding each chunk one chunk late.

    Call add(c, rec) when chunk c is done, then decide(c - 1). decide(c) groups the candidates of chunks c-1, c and c+1
    and returns the representatives that fall in chunk c, skipping groups already reported with chunk c-1. Each
    candidate is therefore reported at most once, and a burst at most once as long as it spans <= 2 chunks.

    rec is a dict of 1-D arrays, one entry per candidate of the chunk, with at least 'beam', 't', 'dm', 'w', 'snr'
    (as in group_track()); other keys are kept untouched for the caller. decide() returns (rec, sel): that chunk's
    record and the indices of the candidates to report, in descending S/N.
    """

    def __init__(self, k_band, tol=0.05, eps=0.05):
        self.k_band, self.tol, self.eps = k_band, tol, eps
        self.recs = {}

    def add(self, ichunk, rec):
        rec["emitted"] = np.zeros(len(rec["snr"]), bool)
        self.recs[ichunk] = rec
        for old in [c for c in self.recs if c < ichunk - 3]:
            del self.recs[old]

    def decide(self, ichunk):
        if ichunk not in self.recs:
            return None, np.zeros(0, np.int64)
        chunks = [c for c in (ichunk - 1, ichunk, ichunk + 1) if c in self.recs]
        cat = {k: np.concatenate([self.recs[c][k] for c in chunks]) for k in ("beam", "t", "dm", "w", "snr", "emitted")}
        src = np.concatenate([np.full(len(self.recs[c]["snr"]), c) for c in chunks])
        loc = np.concatenate([np.arange(len(self.recs[c]["snr"])) for c in chunks])
        gid, reps = group_track(cat["beam"], cat["t"], cat["dm"], cat["w"], cat["snr"], self.k_band, self.tol, self.eps)
        # A group can extend back into chunk c-1, which was decided (and possibly reported) in the previous call.
        done = set(gid[cat["emitted"]].tolist())
        sel = [loc[r] for r in reps if src[r] == ichunk and gid[r] not in done]
        rec = self.recs[ichunk]
        sel = np.asarray(sorted(sel, key=lambda i: -rec["snr"][i]), np.int64)
        rec["emitted"][sel] = True
        return rec, sel


def _group_reference(beam, t, dm, w, snr, k_band, tol, eps):
    """Plain-loop version of group_track(), for the test: same rule, sampling the trajectories at many frequencies."""
    n = len(snr)
    gid = np.full(n, -1, np.int64)
    x = np.linspace(0.0, 1.0, 2001)                  # fraction of the band delay, linear in f^-2
    reps = []
    for b in sorted(set(beam.tolist())):
        idx = [i for i in sorted(range(n), key=lambda i: -snr[i]) if beam[i] == b]
        heads = []
        for i in idx:
            for h in heads:
                diff = (t[i] - t[h]) - (dm[i] - dm[h]) * k_band * x
                if diff.min() <= 0 <= diff.max() or np.abs(diff).min() <= tol + 0.5 * (w[i] + w[h]) + 1e-12:
                    gid[i] = h
                    break
            else:
                heads.append(i)
                gid[i] = i
        for h in heads:
            ok = [i for i in idx if gid[i] == h and snr[i] >= (1 - eps) * snr[h]]
            reps.append(min(ok, key=lambda i: (w[i], -snr[i])))
    return gid, np.asarray(reps, np.int64)


def _random_candidates(rng, n):
    beam = rng.integers(0, 4, n)
    t = rng.uniform(0, 6, n)
    dm = rng.uniform(0, 1100, n)
    w = rng.choice([1, 2, 4, 8, 17, 34, 51], n) * 1e-3
    snr = np.round(rng.uniform(7, 15, n), 2)          # rounding creates S/N ties
    # Plant bursts: copies of a candidate with shifted DM and time on its trajectory, as the wide boxcars produce.
    for i in rng.choice(n, n // 3, replace=False):
        j = rng.integers(0, n)
        beam[j], dm[j] = beam[i], dm[i] + rng.uniform(-5, 5)
        t[j] = t[i] + rng.uniform(0, 1) * (dm[j] - dm[i]) * 0.0296 + rng.normal(0, 0.01)
    return beam, t, dm, w, snr


def test(niter=100, seed=137):
    rng = np.random.default_rng(seed)
    for _ in range(niter):
        n = int(rng.integers(0, 60))
        k_band, tol, eps = 0.0296, float(rng.uniform(0, 0.1)), float(rng.uniform(0, 0.2))
        beam, t, dm, w, snr = _random_candidates(rng, n)
        gid, reps = group_track(beam, t, dm, w, snr, k_band, tol, eps)
        gref, rref = _group_reference(beam, t, dm, w, snr, k_band, tol, eps)
        assert np.array_equal(gid, gref), "group_track: groups differ from the reference"
        assert sorted(reps.tolist()) == sorted(rref.tolist()), "group_track: representatives differ"

        # DelayedTrackGrouper: split the same candidates into chunks of 2 s and stream them.
        g = DelayedTrackGrouper(k_band, tol, eps)
        ic = np.clip(t // 2, 0, 3).astype(int)
        out = []
        for c in range(4):
            m = np.flatnonzero(ic == c)
            g.add(c, {"beam": beam[m], "t": t[m], "dm": dm[m], "w": w[m], "snr": snr[m], "idx": m})
            rec, sel = g.decide(c - 1)
            if rec is not None:
                out += rec["idx"][sel].tolist()
        rec, sel = g.decide(3)
        out += rec["idx"][sel].tolist()
        assert len(out) == len(set(out)), "DelayedTrackGrouper: a candidate was reported twice"
        # A candidate alone in its beam is always reported.
        for i in range(n):
            if np.sum(beam == beam[i]) == 1:
                assert i in out, "DelayedTrackGrouper: an isolated candidate was dropped"
    print(f"group_track: {niter} randomized iterations OK (seed {seed})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("-n", "--niter", type=int, default=100)
    ap.add_argument("-s", "--seed", type=int, default=137)
    a = ap.parse_args()
    if a.test:
        test(a.niter, a.seed)
