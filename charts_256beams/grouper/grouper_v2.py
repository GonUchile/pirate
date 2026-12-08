#!/usr/bin/env python
"""Testbench grouper, version 2: like v1 (charts/08_server/grouper/grouper_v1.py), but the region step is a CUDA kernel.

Difference from v1, only in step 1 and in the v0 computation:
  - v1: cells with S/N >= --cell-threshold joined into connected regions (cupyx ndimage.label, several passes) and
    the maximum of each region (lexsort of all marked cells), with tens of operations per batch.
  - v2: ONE kernel per batch and tree reads the map once and marks the LOCAL MAXIMA: cells with
    S/N >= --cell-threshold greater than or equal to their 8 neighbours (ties: the first in memory order wins).
    It writes them to a compact list (atomic counter), and the same kernel computes v0 (maximum of each beam)
    with a reduction. The counter is read once per chunk.
  The maximum of a region is always a local maximum, so v2 finds the same peaks as v1 and, if a region has several
  local maxima, a few more; the per-burst grouping (step 3) joins them. Steps 2 to 4, windows, logs and output
  format are the same as v1.

Steps, for reference (per chunk, per batch of beams and per tree):
  1. Peaks (above).
  2. The --max-cand highest-S/N candidates per beam are kept and decoded with create_events (exact DM, arrival at
     the bottom edge, width).
  3. Per-burst grouping: in pirate's map a burst is a long diagonal, and all its cells share the arrival at the top
     frequency, t_top = t_event - K*DM (K: delay per unit DM between the bottom edge and --f-top-mhz). Within each
     beam, from highest to lowest S/N, a candidate is discarded if an already accepted event (from this chunk or
     the previous one, from any tree) has |t_top - t_top'| <= --tol-t and an equal or higher S/N. Done in C
     (group_bursts.c) by default; --group python runs the reference and --group verify runs both and compares.
  4. Up to --k events per beam with S/N >= --threshold go to the sifter (at most --k-total per chunk). With --log-all
     FILE, ALL grouped events with S/N >= --threshold are also written, without the --k and --k-total caps.
  Optional (off by default): RFI filter by coincidence between beams (--coincidence N,W[,dm_tol]); in the simulated
  site RFI it removed the FRBs too (see docs/RESULTS_256beams.md, T20).

Timing: seconds per seq count come from the X-engine metadata (dt_ns_per_seq) and the delay per DM from pirate's
config (time_sample_ms), so it works with the real CHARTS clock (charts/constants.py) and with the old 1 ms runs.
The v0 result (one maximum per chunk and beam) is written to events_v0.log, map windows to --out (one .npz per chunk).

Usage (pirate environment):
  python grouper_v2.py 127.0.0.1:7000 -s 127.0.0.1:7600 -t 7 --out DIR/windows [--k-total 1024 --profile]
"""
import argparse
import collections
import contextlib
import itertools
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHARTS = HERE.parents[1] / "charts"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CHARTS / "08_server" / "grouper"))
sys.path.insert(0, str(CHARTS))
from grouper_testbench import VDM, PATCH, writer      # noqa: E402  (shared with v0/v1)
from group_bursts import EMPTY, group_c, group_python  # noqa: E402
from group_track import DelayedTrackGrouper           # noqa: E402
import constants                                       # noqa: E402

THREADS = 256                 # threads per block of the peak kernel (each block falls within a single beam)

_PEAK_SOURCE = r'''
#include <cuda_fp16.h>
extern "C" __global__ void peaks_NAME(const TYPE* x, const unsigned int* tok, int ndm, int nt, float thr,
        int beam0, int itree, unsigned long long* v0key, int* cnt, int cap,
        long long* ob, long long* otr, long long* odm, long long* oti, float* osnr, unsigned int* otok) {
    long long n_beam = (long long)ndm * nt;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int bb = (int)(idx / n_beam);
    int rem = (int)(idx - (long long)bb * n_beam);
    int i = rem / nt, j = rem - i * nt;
    float v = READ(x[idx]);
    // 1. local maximum above the threshold (8-neighbourhood in DM-time, without crossing beams)
    if (v >= thr) {
        bool peak = true;
        for (int di = -1; di <= 1 && peak; di++) {
            int ii = i + di;
            if (ii < 0 || ii >= ndm) continue;
            for (int dj = -1; dj <= 1; dj++) {
                if (di == 0 && dj == 0) continue;
                int jj = j + dj;
                if (jj < 0 || jj >= nt) continue;
                float w = READ(x[idx + (long long)di * nt + dj]);
                bool before = (di < 0) || (di == 0 && dj < 0);      // ties: the first in memory wins
                if (before ? !(v > w) : !(v >= w)) { peak = false; break; }
            }
        }
        if (peak) {
            int p = atomicAdd(cnt, 1);
            if (p < cap) {
                ob[p] = beam0 + bb; otr[p] = itree; odm[p] = i; oti[p] = j; osnr[p] = v; otok[p] = tok[idx];
            }
        }
    }
    // 2. v0: maximum of the beam. Sortable 64-bit key: value (high 32 bits), tree and cell (low bits).
    unsigned int u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    unsigned long long key = ((unsigned long long)u << 32)
                           | (unsigned long long)(0xFFFFFFFFu - (((unsigned int)itree << 24) | (unsigned int)rem));
    __shared__ unsigned long long sk[THREADS];
    sk[threadIdx.x] = key;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && sk[threadIdx.x + s] > sk[threadIdx.x]) sk[threadIdx.x] = sk[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(v0key + beam0 + bb, sk[0]);
}

extern "C" __global__ void token_v0(const unsigned int* tok, long long n_beam, int b, int beam0, int itree,
        const unsigned long long* v0key, unsigned int* v0tok) {
    int bb = blockIdx.x * blockDim.x + threadIdx.x;
    if (bb >= b) return;
    unsigned int low = 0xFFFFFFFFu - (unsigned int)(v0key[beam0 + bb] & 0xFFFFFFFFull);
    if ((int)(low >> 24) == itree) v0tok[beam0 + bb] = tok[(long long)bb * n_beam + (low & 0xFFFFFF)];
}
'''


def compile_kernels():
    """Peak kernels for float16 and float32 (according to the dtype of out_max) and the v0 token kernel."""
    import cupy as cp
    src = (_PEAK_SOURCE.replace("THREADS]", f"{THREADS}]")
           .replace("peaks_NAME", "peaks_f16").replace("TYPE*", "__half*").replace("READ(", "__half2float("))
    src32 = (_PEAK_SOURCE.split("extern \"C\" __global__ void token_v0")[0]
             .replace("#include <cuda_fp16.h>", "").replace("THREADS]", f"{THREADS}]")
             .replace("peaks_NAME", "peaks_f32").replace("TYPE*", "float*").replace("READ(", "("))
    m = cp.RawModule(code=src + src32)
    return {cp.dtype(cp.float16): m.get_function("peaks_f16"), cp.dtype(cp.float32): m.get_function("peaks_f32"),
            "token_v0": m.get_function("token_v0")}


def launch_peaks(ker, tree_out, tok, threshold, beam0, itree, v0key, cnt, buf):
    """One peak kernel on a batch (b, ndm, nt) of one tree. buf: dict of output arrays (cap)."""
    b, ndm, nt = tree_out.shape
    n_beam = ndm * nt
    if n_beam % THREADS or n_beam >= (1 << 24) or itree >= 256:
        raise ValueError(f"grouper_v2: shape {tree_out.shape} or tree {itree} not supported by the kernel")
    x = tree_out if tree_out.flags.c_contiguous else tree_out.copy()
    t = tok if tok.flags.c_contiguous else tok.copy()
    ker[x.dtype](((b * n_beam) // THREADS,), (THREADS,),
                 (x, t, np.int32(ndm), np.int32(nt), np.float32(threshold), np.int32(beam0), np.int32(itree),
                  v0key, cnt, np.int32(buf["cap"]), buf["b"], buf["tree"], buf["idm"], buf["it"], buf["snr"], buf["tok"]))
    ker["token_v0"](((b + 127) // 128,), (128,), (t, np.int64(n_beam), np.int32(b), np.int32(beam0), np.int32(itree),
                                                  v0key, buf["v0tok"]))


def beam_coincidence(t, b, dm, sel, prev, N, W, dm_tol):
    """RFI filter by coincidence between beams (T20). Marks remove[i] for each candidate i with sel[i] if, within
    |Δt_top| <= W s and (if dm_tol is not None) |ΔDM| <= max(dm_tol·DM, 5), there are candidates in N or more distinct
    beams, counting its own. 'prev' = (t, beam, dm) of the candidates of the previous chunks, to look back at the edge."""
    remove = np.zeros(len(t), bool)
    ii = np.flatnonzero(sel)
    if not len(ii):
        return remove
    pt = np.concatenate([t[ii], prev[0]]); pb = np.concatenate([b[ii], prev[1]]); pd = np.concatenate([dm[ii], prev[2]])
    o = np.argsort(pt, kind="stable"); pt, pb, pd = pt[o], pb[o], pd[o]
    lo = np.searchsorted(pt, t[ii] - W, "left"); hi = np.searchsorted(pt, t[ii] + W, "right")
    for k, i in enumerate(ii):
        if hi[k] - lo[k] < N:                       # not even counting all of them does it reach N beams
            continue
        bs = pb[lo[k]:hi[k]]
        if dm_tol is not None:
            bs = bs[np.abs(pd[lo[k]:hi[k]] - dm[i]) <= max(dm_tol * dm[i], 5.0)]
        if len(np.unique(bs)) >= N:
            remove[i] = True
    return remove


def parse_coincidence(s):
    """'N,W' or 'N,W,dm_tol' → (N, W, dm_tol or None)."""
    p = s.split(",")
    if len(p) not in (2, 3):
        raise argparse.ArgumentTypeError("--coincidence expects N,W or N,W,dm_tol (e.g. 16,0.02)")
    return int(p[0]), float(p[1]), (float(p[2]) if len(p) == 3 else None)


def decode_v0(v0key, nt_per_tree):
    """From the 64-bit keys to (v0_max, v0_tree, v0_idm, v0_it) per beam (cupy)."""
    import cupy as cp
    high = (v0key >> 32).astype(cp.uint32)
    orig = cp.where(high >> 31 == 1, high & cp.uint32(0x7FFFFFFF), ~high)
    v0_max = orig.view(cp.float32)
    low = cp.uint32(0xFFFFFFFF) - (v0key & cp.uint64(0xFFFFFFFF)).astype(cp.uint32)
    v0_tree = (low >> 24).astype(cp.int64)
    rem = (low & cp.uint32(0xFFFFFF)).astype(cp.int64)
    nt = cp.asarray(nt_per_tree, dtype=cp.int64)[v0_tree]
    return v0_max, v0_tree, rem // nt, rem % nt


def band_delay(cfg_yaml):
    """(f_lo, f_hi, seconds of dispersion delay per unit DM between the two edges of the band), from pirate's config."""
    import pirate_frb as pf
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
        f.write(cfg_yaml)
    cfg = pf.DedispersionConfig.from_yaml(f.name)
    Path(f.name).unlink()
    return cfg.zone_freq_edges[0], cfg.zone_freq_edges[-1], cfg.time_sample_ms * 1e-3 / cfg.dm_per_unit_delay()


def delay_edge_to_top(cfg_yaml, f_top_mhz):
    """Seconds per unit DM between the bottom edge of the band and f_top_mhz (the t_top reference)."""
    f_lo, f_hi, s_per_dm_band = band_delay(cfg_yaml)
    return s_per_dm_band * (f_lo ** -2 - f_top_mhz ** -2) / (f_lo ** -2 - f_hi ** -2)


def sifter_line(ev, i):
    return (f"    beam_id={int(ev.beam_ids[i])}, dm={float(ev.dms[i]):.4g}, "
            f"fpga_timestamp={int(ev.fpga_timestamps[i])}, width={float(ev.widths_ms[i]):.4g} ms, "
            f"subband=[{float(ev.subband_freqs_lo_MHz[i]):.1f},{float(ev.subband_freqs_hi_MHz[i]):.1f}] MHz, "
            f"snr={float(ev.snrs[i]):.4g}, tree_index={int(ev.tree_index[i])}")


class Clock:
    """Time per stage within a chunk. With profile=True it synchronizes the GPU at each mark (exact measurement)."""

    STAGES = ("wait_pirate", "copies", "v0", "peaks", "v0_decode", "selection", "v1_decode", "group",
              "send", "save", "queue_wait", "patches")

    def __init__(self, profile, path):
        import cupy as cp
        self.cp, self.profile = cp, profile
        self.f = open(path, "w") if profile else None
        if self.f:
            self.f.write("ichunk,total_ms," + ",".join(e + "_ms" for e in self.STAGES) + ",n_cand,n_v2\n")

    def new(self):
        self.acc = dict.fromkeys(self.STAGES, 0.0)
        self.t0 = self.t = time.perf_counter()

    def mark(self, stage):
        if self.profile:
            self.cp.cuda.get_current_stream().synchronize()
        now = time.perf_counter()
        self.acc[stage] += now - self.t
        self.t = now

    def end(self, ichunk, n_cand, n_v2):
        total = time.perf_counter() - self.t0
        if self.f:
            self.f.write(f"{ichunk},{1e3 * total:.2f}," + ",".join(f"{1e3 * self.acc[e]:.2f}" for e in self.STAGES)
                         + f",{n_cand},{n_v2}\n")
            self.f.flush()
        return total


def run(grouper, sifter, a):
    import cupy as cp
    from pirate_frb.rpc import FrbSifterEvents
    from pirate_frb.utils import atomic_print

    nbeams, nbatches = grouper.total_beams, grouper.nbatches
    bpb = nbeams // nbatches
    beam_set_id = grouper.xengine_metadata.beamset
    K = delay_edge_to_top(grouper.dedispersion_config_yaml_string, a.f_top_mhz)
    s_seq = grouper.xengine_metadata.dt_ns_per_seq * 1e-9          # seconds per seq count (from the X-engine)
    if sifter is not None:
        sifter.send_configuration(
            pirate_yaml=grouper.dedispersion_config_yaml_string,
            xengine_yaml=grouper.xengine_metadata_yaml_string,
            dedispersion_plan_yaml=grouper.dedispersion_plan_yaml_string,
            grouper_yaml={"grouper_testbench": "v2", "cell_threshold": a.cell_threshold, "tol_t": a.tol_t, "k": a.k,
                          "group_mode": a.group_mode, "track_tol": a.track_tol, "track_eps": a.track_eps},
            search_ip_addr=grouper.search_ip_addr)

    a.out.mkdir(parents=True, exist_ok=True)
    log_all = open(a.log_all, "w") if a.log_all else None
    if log_all:
        log_all.write("grouper v2 events without the --k/--k-total caps (all grouped events with S/N > threshold)\n")
    log_v0 = open(a.out.parent / "events_v0.log", "w")
    log_v0.write("grouper v0 events (maximum per chunk and beam) computed on the same map as v2\n")
    wqueue = queue.Queue(maxsize=64)
    thread = threading.Thread(target=writer, args=(wqueue, a.out), daemon=True)
    thread.start()
    ker = compile_kernels()
    cap = nbeams * a.cap_per_beam                 # peaks that fit per chunk (those that do not are counted)
    buf = {"cap": cap, "b": cp.empty(cap, cp.int64), "tree": cp.empty(cap, cp.int64), "idm": cp.empty(cap, cp.int64),
           "it": cp.empty(cap, cp.int64), "snr": cp.empty(cap, cp.float32), "tok": cp.empty(cap, cp.uint32),
           "v0tok": cp.zeros(nbeams, cp.uint32)}
    cnt = cp.zeros(1, cp.int32)
    v0key = cp.zeros(nbeams, cp.uint64)
    nt_per_tree = None
    overflows = 0
    # T20 filter history: events (t_top, beam, dm) of the last --coincidence-memory chunks. The same RFI is detected
    # in each beam at a different DM and therefore in different chunks (up to ~30 s later at DM 1105).
    hist_coinc = collections.deque(maxlen=max(1, a.coincidence_memory))
    log_removed = open(a.log_removed, "w") if (a.coincidence and a.log_removed) else None
    if log_removed:
        log_removed.write(f"events removed by coincidence between beams (N, W, dm_tol) = {a.coincidence}\n")

    ring = tokens = None
    fpga_start, pending = {}, None
    previous = EMPTY                              # (beam, t_top, S/N) of the accepted ones in the previous chunk
    group_diff = 0                                # chunks where C and Python disagree (--group verify)
    clock = Clock(a.profile, a.out.parent / "grouper_timings.csv")
    meta_info = {"nbeams": nbeams, "nbatches": nbatches, "VDM": VDM, "PATCH": PATCH, "version": "v2",
                 "full_steady_ichunk": int(grouper.full_steady_ichunk), "args": {k: str(v) for k, v in vars(a).items()}}

    def save(pend, ichunk_ev):
        if pend is None or not len(pend["snr"]):
            return
        windows, valid = [], []
        for k in range(len(pend["snr"])):
            it, b, idm = int(pend["tree"][k]), int(pend["ibeam"][k]), int(pend["idm"][k])
            rg = ring[it]
            ndm, nt = rg.shape[2], rg.shape[3]
            order = [(ichunk_ev + d) % 3 for d in (-1, 0, 1)]
            avail = [ichunk_ev - 1 >= 0, True, (ichunk_ev + 1) in fpga_start]
            lo, hi = max(0, idm - VDM), min(ndm, idm + VDM)
            v = cp.zeros((2 * VDM, 3 * nt), dtype=cp.float16)
            for j, (slot, ok) in enumerate(zip(order, avail)):
                if ok:
                    v[lo - (idm - VDM): hi - (idm - VDM), j * nt:(j + 1) * nt] = rg[slot, b, lo:hi, :].astype(cp.float16)
            windows.append(v)
            valid.append((lo - (idm - VDM), hi - (idm - VDM), int(avail[0]), int(avail[2])))
        data = {k: v for k, v in pend.items() if k != "tok"}
        data["window"] = cp.asnumpy(cp.stack(windows))
        data["tokens"] = pend["tok"]
        data["valid"] = np.array(valid, dtype=np.int32)
        data["chunk_fpga_start"] = np.int64(fpga_start[ichunk_ev])
        data["meta"] = np.array(json.dumps(meta_info))
        clock.mark("save")
        wqueue.put((f"chunk_{ichunk_ev:06d}.npz", data))
        clock.mark("queue_wait")

    def cut_patches(idx, ht, hb, hd, hi):
        """Token patches (2*PATCH x 2*PATCH around each candidate) of the CURRENT chunk: call before the next chunk
        overwrites `tokens`."""
        patches = []
        for i in idx:
            tk = tokens[int(ht[i])]
            ndm, nt = tk.shape[1], tk.shape[2]
            p = cp.zeros((2 * PATCH, 2 * PATCH), dtype=cp.uint32)
            a0, a1 = max(0, hd[i] - PATCH), min(ndm, hd[i] + PATCH)
            b0, b1 = max(0, hi[i] - PATCH), min(nt, hi[i] + PATCH)
            p[a0 - (hd[i] - PATCH):a1 - (hd[i] - PATCH), b0 - (hi[i] - PATCH):b1 - (hi[i] - PATCH)] = tk[hb[i], a0:a1, b0:b1]
            patches.append(p)
        return cp.asnumpy(cp.stack(patches)) if patches else np.zeros((0, 2 * PATCH, 2 * PATCH), np.uint32)

    # --group-mode track: candidates with S/N > threshold are kept for 3 chunks and chunk c-1 is decided (sent to the
    # sifter, windows saved) when chunk c is done. See group_track.DelayedTrackGrouper.
    tracker = None
    if a.group_mode == "track":
        tracker = DelayedTrackGrouper(band_delay(grouper.dedispersion_config_yaml_string)[2], a.track_tol, a.track_eps)

    def track_record(ichunk, ev0, v0_max, cand_arrays):
        """Record of one chunk for DelayedTrackGrouper: its candidates with S/N > threshold and what emit_track() needs."""
        rec = {"chunk": {"fpga_start": int(ev0.chunk_fpga_start), "fpga_end": int(ev0.chunk_fpga_end), "v0_max": v0_max,
                         "steady": ichunk >= grouper.full_steady_ichunk}}
        if cand_arrays is None:
            sel, evc = np.zeros(0, int), None
        else:
            evc, hb, ht, hd, hi, snr = cand_arrays
            sel = np.flatnonzero(snr > a.threshold)
        col = (lambda x: np.asarray(x)[sel]) if evc is not None else (lambda x: np.zeros(0))
        if evc is not None:
            rec.update(fpga_timestamp=col(evc.fpga_timestamps), dm=col(evc.dms), snr=snr[sel], width_ms=col(evc.widths_ms),
                       beam=col(evc.beam_ids), sub_lo=col(evc.subband_freqs_lo_MHz), sub_hi=col(evc.subband_freqs_hi_MHz),
                       tree_index=col(evc.tree_index), tree=ht[sel].astype(np.int32), ibeam=hb[sel], idm=hd[sel], itime=hi[sel],
                       tok=cut_patches(sel, ht, hb, hd, hi) if not a.no_windows else None)
        else:
            rec.update({k: np.zeros(0) for k in ("fpga_timestamp", "dm", "snr", "width_ms", "beam", "sub_lo", "sub_hi",
                                                  "tree_index", "tree", "ibeam", "idm", "itime")}, tok=None)
            rec["beam"] = rec["beam"].astype(np.int64)
        rec["t"] = rec["fpga_timestamp"] * s_seq
        rec["w"] = rec["width_ms"] * 1e-3
        return rec

    def emit_track(c):
        """Decides chunk c (DelayedTrackGrouper), sends its events to the sifter and saves their map windows.
        The map ring must still hold chunks c-1..c+1, i.e. call when chunk c+1 is the current one."""
        rec, sel = tracker.decide(c)
        if rec is None:
            return 0
        ch = rec["chunk"]
        if log_all and len(sel):
            log_all.write(f"toy_sifter beamset={beam_set_id} fpga=[{ch['fpga_start']}:{ch['fpga_end']}] n_all={len(sel)}\n"
                          + "\n".join(f"    beam_id={int(rec['beam'][i])}, dm={rec['dm'][i]:.4g}, "
                                      f"fpga_timestamp={int(rec['fpga_timestamp'][i])}, width={rec['width_ms'][i]:.4g} ms, "
                                      f"subband=[{rec['sub_lo'][i]:.4g},{rec['sub_hi'][i]:.4g}] MHz, snr={rec['snr'][i]:.4g}, "
                                      f"tree_index={int(rec['tree_index'][i])}" for i in sel) + "\n")
            log_all.flush()
        per_beam, out = {}, []                       # --k per beam, then --k-total (sel is in descending S/N)
        for i in sel:
            b = int(rec["beam"][i])
            if per_beam.get(b, 0) < a.k:
                per_beam[b] = per_beam.get(b, 0) + 1
                out.append(i)
        out = np.asarray(out[:a.k_total], dtype=int)
        ev = FrbSifterEvents(
            beam_ids=rec["beam"][out], fpga_timestamps=rec["fpga_timestamp"][out], dms=rec["dm"][out], snrs=rec["snr"][out],
            rfi_probs=np.zeros(len(out)), widths_ms=rec["width_ms"][out], subband_freqs_lo_MHz=rec["sub_lo"][out],
            subband_freqs_hi_MHz=rec["sub_hi"][out], tree_index=rec["tree_index"][out],
            chunk_fpga_start=ch["fpga_start"], chunk_fpga_end=ch["fpga_end"])
        if sifter is not None:
            sifter.send_events(beam_set_id=beam_set_id, events=ev, coarsegrain_snr=ch["v0_max"])
        if len(out) and not a.no_windows:
            save({"beam": rec["beam"][out], "fpga_timestamp": rec["fpga_timestamp"][out], "dm": rec["dm"][out],
                  "snr": rec["snr"][out], "width_ms": rec["width_ms"][out], "tree": rec["tree"][out],
                  "ibeam": rec["ibeam"][out], "idm": rec["idm"][out], "itime": rec["itime"][out],
                  "ichunk": np.full(len(out), c, dtype=np.int64), "steady": np.full(len(out), ch["steady"]),
                  "tok": rec["tok"][out]}, c)
        return len(out)

    ichunk = -1
    try:
        for ichunk in itertools.count():
            clock.new()
            cnt.fill(0)
            v0key.fill(0)
            buf["v0tok"].fill(0)

            for ibatch in range(nbatches):
                beam0 = ibatch * bpb
                sl = slice(beam0, beam0 + bpb)
                clock.mark("copies")                 # (what is left from the previous round)
                with grouper.get_output(ichunk, ibatch) as outputs:
                    clock.mark("wait_pirate")
                    if ring is None:
                        ring = [cp.zeros((3, nbeams) + t.shape[1:], dtype=cp.float32) for t in outputs.out_max]
                        tokens = [cp.zeros((nbeams,) + t.shape[1:], dtype=cp.uint32) for t in outputs.out_argmax]
                        meta_info["shapes"] = [list(t.shape[1:]) for t in outputs.out_max]
                        nt_per_tree = [int(t.shape[2]) for t in outputs.out_max]
                    for itree, tree_out in enumerate(outputs.out_max):
                        tok = outputs.out_argmax[itree]
                        if not a.no_windows:
                            ring[itree][ichunk % 3, sl] = tree_out
                            tokens[itree][sl] = tok
                        clock.mark("copies")
                        # --- v2: local maxima + v0 in one kernel (and a minimal one for the v0 token) ---
                        launch_peaks(ker, tree_out, tok, a.cell_threshold, beam0, itree, v0key, cnt, buf)
                        clock.mark("peaks")

            # v0 and peak list: a single read of the counter per chunk
            v0_max, v0_tree, v0_idm, v0_it = decode_v0(v0key, nt_per_tree)
            v0_tok = buf["v0tok"]
            n_peaks = int(cnt.get()[0])
            if n_peaks > cap:
                overflows += 1
                atomic_print(f"grouper_v2: ichunk={ichunk}: {n_peaks} peaks, {cap} fit; the rest are lost "
                             f"(raise --cap-per-beam)")
                n_peaks = cap
            cand = ([(buf["b"][:n_peaks], buf["tree"][:n_peaks], buf["idm"][:n_peaks], buf["it"][:n_peaks],
                      buf["snr"][:n_peaks], buf["tok"][:n_peaks])] if n_peaks else [])
            clock.mark("v0")

            # v0 events (to the comparison log)
            ib0 = cp.nonzero(v0_max > a.threshold)[0]
            ev0 = grouper.create_events(ichunk, v0_tree[ib0], ib0, v0_idm[ib0], v0_it[ib0], v0_max[ib0], v0_tok[ib0])
            fpga_start[ichunk] = int(ev0.chunk_fpga_start)
            for old in [c for c in fpga_start if c < ichunk - 3]:
                del fpga_start[old]
            lines = [f"toy_sifter beamset={beam_set_id} fpga=[{ev0.chunk_fpga_start}:{ev0.chunk_fpga_end}] "
                     f"coarse_snr_max={float(v0_max.max()):.4g}"]
            lines += [sifter_line(ev0, i) for i in range(len(ev0))]
            log_v0.write("\n".join(lines) + "\n")
            clock.mark("v0_decode")
            n_cand = 0
            n_removed = 0
            cand_arrays = None

            # v2 candidates: the max_cand highest-S/N per beam
            if cand:
                cb, ct, cd, ci, cs, ck = (cp.concatenate([c[j] for c in cand]) for j in range(6))
                o = cp.lexsort(cp.stack((-cs, cb)))
                cb, ct, cd, ci, cs, ck = cb[o], ct[o], cd[o], ci[o], cs[o], ck[o]
                start = cp.ones(cb.shape, dtype=bool)
                start[1:] = cb[1:] != cb[:-1]
                group = cp.cumsum(start) - 1                      # index of the beam in the ordering
                rank = cp.arange(cb.size) - cp.flatnonzero(start)[group]   # position within its beam
                sel = rank < a.max_cand
                cb, ct, cd, ci, cs, ck = cb[sel], ct[sel], cd[sel], ci[sel], cs[sel], ck[sel]
                n_cand = int(cb.size)
                clock.mark("selection")
                evc = grouper.create_events(ichunk, ct, cb, cd, ci, cs, ck)
                hb, ht, hd, hi = (cp.asnumpy(x) for x in (cb, ct, cd, ci))
                snr = np.asarray(evc.snrs)
                cand_arrays = (evc, hb, ht, hd, hi, snr)
                t_top = np.asarray(evc.fpga_timestamps) * s_seq - np.asarray(evc.dms) * K
                dms = np.asarray(evc.dms)
                remove = np.zeros(len(snr), bool)

                def coincidence_filter(sel_c):
                    """RFI filter by coincidence between beams on the candidates sel_c; logs the removed ones."""
                    prev = tuple(np.concatenate([h[j] for h in hist_coinc]) if hist_coinc else np.zeros(0)
                                 for j in range(3))
                    q = beam_coincidence(t_top, hb, dms, sel_c, prev, *a.coincidence)
                    hist_coinc.append((t_top[sel_c], hb[sel_c], dms[sel_c]))
                    if log_removed is not None and q.any():
                        log_removed.write(f"toy_sifter beamset={beam_set_id} fpga=[{ev0.chunk_fpga_start}:{ev0.chunk_fpga_end}] "
                                          f"n_removed={int(q.sum())}\n" + "\n".join(sifter_line(evc, i) for i in np.flatnonzero(q)) + "\n")
                        log_removed.flush()
                    return q

                if a.coincidence and a.coincidence_stage == "before":   # on the candidates, before grouping
                    remove = coincidence_filter(snr > a.threshold)
                    n_removed = int(remove.sum())
                clock.mark("v1_decode")
                if a.group_mode == "v2":
                    # per-burst grouping (t_top) within each beam, against what was already accepted
                    args_g = (hb, t_top, snr, remove, previous, a.tol_t, a.threshold, a.k)
                    if a.group == "python":
                        everything, accepted, previous_n = group_python(*args_g)
                    else:
                        everything, accepted, previous_n = group_c(*args_g)
                    if a.group == "verify":
                        rp = group_python(*args_g)
                        if rp[0] != everything or rp[1] != accepted or not all(np.array_equal(x, y) for x, y in zip(rp[2], previous_n)):
                            group_diff += 1
                            atomic_print(f"grouper_v2: ichunk={ichunk}: grouping in C and in Python DIFFER "
                                         f"(all {len(everything)} vs {len(rp[0])}, accepted {len(accepted)} vs {len(rp[1])}; "
                                         f"chunks with differences so far: {group_diff})")
                    previous = previous_n
                    if a.coincidence and a.coincidence_stage == "after" and everything:
                        # on the grouped events: the RFI takes along the pieces it absorbed when grouping
                        sel_c = np.zeros(len(snr), bool); sel_c[everything] = True
                        q = coincidence_filter(sel_c)
                        n_removed = int(q.sum())
                        everything = [i for i in everything if not q[i]]          # in beam order and descending S/N
                        accepted, per_beam = [], {}
                        for i in everything:
                            if per_beam.get(int(hb[i]), 0) < a.k:
                                accepted.append(i)
                                per_beam[int(hb[i])] = per_beam.get(int(hb[i]), 0) + 1
                    accepted = np.array(sorted(accepted, key=lambda i: -snr[i])[:a.k_total], dtype=int)
                    if log_all and everything:
                        log_all.write(f"toy_sifter beamset={beam_set_id} fpga=[{ev0.chunk_fpga_start}:{ev0.chunk_fpga_end}] "
                                      f"n_all={len(everything)}\n" + "\n".join(sifter_line(evc, i) for i in everything) + "\n")
                        log_all.flush()                      # if the grouper is killed with SIGKILL, what was written stays
            else:
                evc, accepted, previous = None, np.zeros(0, int), EMPTY

            clock.mark("group")
            if tracker is not None:
                tracker.add(ichunk, track_record(ichunk, ev0, v0_max, cand_arrays))
                n_sent = emit_track(ichunk - 1)
                clock.mark("send")
                total = clock.end(ichunk, n_cand, n_sent)
                atomic_print(f"grouper_v2: ichunk={ichunk}, v0={len(ev0)}, track(ichunk-1)={n_sent}, peaks={n_peaks}, "
                             f"t={1e3 * total:.0f} ms")
                continue
            if len(accepted):
                ev1 = FrbSifterEvents(
                    beam_ids=np.asarray(evc.beam_ids)[accepted], fpga_timestamps=np.asarray(evc.fpga_timestamps)[accepted],
                    dms=np.asarray(evc.dms)[accepted], snrs=snr[accepted], rfi_probs=np.zeros(len(accepted)),
                    widths_ms=np.asarray(evc.widths_ms)[accepted],
                    subband_freqs_lo_MHz=np.asarray(evc.subband_freqs_lo_MHz)[accepted],
                    subband_freqs_hi_MHz=np.asarray(evc.subband_freqs_hi_MHz)[accepted],
                    tree_index=np.asarray(evc.tree_index)[accepted],
                    chunk_fpga_start=ev0.chunk_fpga_start, chunk_fpga_end=ev0.chunk_fpga_end)
            else:
                ev1 = FrbSifterEvents(*(np.zeros(0) for _ in range(9)),
                                      chunk_fpga_start=ev0.chunk_fpga_start, chunk_fpga_end=ev0.chunk_fpga_end)
            if sifter is not None:
                sifter.send_events(beam_set_id=beam_set_id, events=ev1, coarsegrain_snr=v0_max)
            clock.mark("send")

            if not a.no_windows:
                save(pending, ichunk - 1)
            pending = None
            if len(accepted) and not a.no_windows:
                patches = cut_patches(accepted, ht, hb, hd, hi)
                pending = {
                    "beam": np.asarray(evc.beam_ids)[accepted], "fpga_timestamp": np.asarray(evc.fpga_timestamps)[accepted],
                    "dm": np.asarray(evc.dms)[accepted], "snr": snr[accepted], "width_ms": np.asarray(evc.widths_ms)[accepted],
                    "tree": ht[accepted].astype(np.int32), "ibeam": hb[accepted], "idm": hd[accepted], "itime": hi[accepted],
                    "ichunk": np.full(len(accepted), ichunk, dtype=np.int64),
                    "steady": np.full(len(accepted), ichunk >= grouper.full_steady_ichunk),
                    "tok": patches,
                }
            clock.mark("patches")
            total = clock.end(ichunk, n_cand, len(accepted))
            atomic_print(f"grouper_v2: ichunk={ichunk}, v0={len(ev0)}, v2={len(accepted)}, peaks={n_peaks}, "
                         f"coinc={n_removed}, t={1e3 * total:.0f} ms")
    finally:
        if ring is not None and pending is not None:
            save(pending, ichunk)
        if tracker is not None and ring is not None and ichunk >= 0:
            try:
                emit_track(ichunk)                    # the last chunk, without the map of the next one
            except Exception as e:                    # the sifter may already be gone at shutdown
                atomic_print(f"grouper_v2: last chunk not sent ({e})")
        log_v0.close()
        if log_all:
            log_all.close()
        if log_removed:
            log_removed.close()
        wqueue.put(None)
        thread.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grouper_addr")
    ap.add_argument("-s", "--sifter", default=None)
    ap.add_argument("-t", "--threshold", type=float, default=5.0, help="minimum S/N of an event sent to the sifter")
    ap.add_argument("--cell-threshold", type=float, default=5.0, help="minimum S/N of a peak cell")
    ap.add_argument("--tol-t", type=float, default=0.1, help="t_top tolerance (s) to join candidates of the same burst")
    ap.add_argument("--group-mode", choices=("v2", "track"), default="v2",
                    help="v2: join by t_top (--tol-t) and send each chunk at once; track: join by dispersion trajectory "
                         "and send each chunk when the next one is done (group_track.py)")
    ap.add_argument("--track-tol", type=float, default=0.05, help="track mode: extra tolerance (s) between trajectories")
    ap.add_argument("--track-eps", type=float, default=0.05,
                    help="track mode: the narrowest candidate with S/N >= (1 - eps) * max represents the burst")
    ap.add_argument("--max-cand", type=int, default=32, help="candidates per beam and chunk that are decoded")
    ap.add_argument("--cap-per-beam", type=int, default=1024,
                    help="peaks per beam and chunk that fit in the kernel list (the rest are counted and reported)")
    ap.add_argument("--k", type=int, default=4, help="events per beam and chunk")
    ap.add_argument("--k-total", type=int, default=256, help="events per chunk")
    ap.add_argument("--out", type=Path, required=True, help="folder of the map windows (logs go to its parent)")
    ap.add_argument("--log-all", type=Path, default=None,
                    help="write all grouped events (without the --k/--k-total caps) to this file")
    ap.add_argument("--profile", action="store_true", help="time per stage in grouper_timings.csv (synchronizes the GPU)")
    ap.add_argument("--no-windows", action="store_true", help="do not save map windows (FETCH needs them)")
    ap.add_argument("--f-top-mhz", type=float, default=constants.F_TOP_MHZ,
                    help="reference frequency of t_top (default: highest channel of the real band; 501.6 for the old sets)")
    ap.add_argument("--coincidence", type=parse_coincidence, default=None,
                    help="RFI filter: N,W[,dm_tol] = remove candidates that appear in N or more beams within ±W s "
                         "(t_top) and, if dm_tol is given, with DM within ±max(dm_tol·DM, 5). E.g. 16,0.02")
    ap.add_argument("--log-removed", type=Path, default=None, help="write here the events removed by --coincidence")
    ap.add_argument("--group", choices=("c", "python", "verify"), default="c",
                    help="per-burst grouping: in C (group_bursts.c, default), the Python reference, or both comparing "
                         "chunk by chunk (verify; the measured time includes both)")
    ap.add_argument("--coincidence-memory", type=int, default=8,
                    help="chunks back that the filter looks at (no added latency). T20: 1 chunk removes 75 %% of the "
                         "RFI without mask, 8 chunks (~16 s) 96 %%")
    ap.add_argument("--coincidence-stage", choices=("after", "before"), default="after",
                    help="apply the filter after per-burst grouping (default; the RFI takes its pieces along) or "
                         "before, on the candidates (lets the weak pieces of the RFI through; T20)")
    ap.add_argument("--sifter-timeout", type=float, default=10.0,
                    help="deadline (s) of each send to the sifter; pirate's is 1 s, too short when the sifter is busy")
    a = ap.parse_args()
    if a.group_mode == "track" and a.coincidence:
        ap.error("--coincidence is only implemented for --group-mode v2")

    from pirate_frb.rpc import FrbGrouper, FrbSifterClient
    from pirate_frb.utils import atomic_print
    sifter_cm = FrbSifterClient(a.sifter, timeout=a.sifter_timeout) if a.sifter else contextlib.nullcontext()
    with sifter_cm as sifter, FrbGrouper(a.grouper_addr, restore_cuda_device=False) as grouper:
        try:
            run(grouper, sifter, a)
        except KeyboardInterrupt:
            atomic_print("grouper_v2: interrupted")
        except RuntimeError as e:
            if grouper.is_stopped:
                atomic_print(f"grouper_v2: pirate disconnected ({e}); exiting")
            else:
                raise


if __name__ == "__main__":
    main()
