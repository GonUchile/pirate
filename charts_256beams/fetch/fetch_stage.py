#!/usr/bin/env python
"""FETCH stage between the grouper and the sifter (pirate environment).

    grouper v2  --FrbEvents-->  fetch_stage (this process)  --FrbEvents with rfi_prob-->  baseband sifter

It acts as the sifter for the grouper (same FrbSifter gRPC service) and as the grouper for the real sifter. Per message:
  1. Chooses the events to classify: S/N >= --snr-min, the --max-per-block of highest S/N.
  2. Asks pirate for the raw data of those beams (WriteFiles RPC → .asdf frames in nfs_dir, which is in /dev/shm)
     and waits for the notification that they are written.
  3. Builds the two FETCH images as in training (tests T11b/T11c, see the thesis repository 06_fetch):
       frequency-time 256 × 256 from the raw data (decimation max(1, width/2), 256 samples from the arrival at the
       reference frequency following each channel's delay, 21 504 channels averaged to 256, from high to low frequency);
       DM-time 256 × 256 cut from the map window the grouper saves (--out of grouper v2).
  4. Asks fetch_model.py (s-engine environment) for the probability and fills rfi_prob = 1 − p_frb.
  5. Forwards the whole message to the sifter. Unclassified events: rfi_prob = −1.
Logs every event in fetch_events.csv (with the time of each step).

Band, clock and channel order come from the X-engine metadata. The time reference is the highest channel of the band;
with the old 1 ms grid (edge 501.75 MHz) the 501.6 MHz of the group-3 manifests used for training is kept.

Usage (pirate environment):
  python fetch_stage.py --listen 127.0.0.1:7600 --sifter 127.0.0.1:7500 --pirate 127.0.0.1:6000 \\
      --model 127.0.0.1:7650 --windows OUT/windows --out OUT
"""
import argparse
import csv
import json
import queue
import shutil
import sys
import threading
import time
from concurrent import futures
from multiprocessing.connection import Client
from pathlib import Path

import grpc
import numpy as np
import yaml

from pirate_frb.core import AssembledFrame
from pirate_frb.rpc import FrbSearchClient, FrbSifterClient
from pirate_frb.rpc.FrbSifterClient import FrbSifterEvents
from pirate_frb.rpc.grpc import frb_sifter_pb2, frb_sifter_pb2_grpc

KDM = 4.148808e3                  # pirate's k_dm (MHz² pc⁻¹ cm³ s): the event DMs are in its convention
NT = NF = NDM = 256
VDM, NTC = 128, 128               # grouper window: ±128 DM rows, chunks of 128 cells
KEY = b"charts-fetch"


def f_ref_mhz(edges, nfreq):
    """Time reference: the highest channel of the band; with the old grid (edge 501.75 MHz) the 501.6 MHz of the
    group-3 manifests, used to train FETCH (T11b/T11c), is kept."""
    if abs(edges[-1] - 501.7502235469449) < 1e-3:
        return 501.6
    return edges[-1] - (edges[-1] - edges[0]) / nfreq / 2


class Band:
    """Frequencies and clock, from the X-engine YAML that arrives in CheckConfiguration."""

    def __init__(self, xmd):
        edges = [float(v) for v in xmd["zone_freq_edges"]]
        nf = [int(v) for v in xmd["zone_nfreq"]]
        f = np.concatenate([lo + (np.arange(n) + 0.5) * (hi - lo) / n for lo, hi, n in zip(edges[:-1], edges[1:], nf)])
        self.f_asc = f                                         # channel 0 = lowest frequency (pirate's order)
        self.nchan = len(f)
        self.f_lo_edge = edges[0]
        self.spfts = int(xmd["seq_per_frb_time_sample"])
        self.dt_s = int(xmd["dt_ns_per_seq"]) * self.spfts * 1e-9
        self.unix0 = int(xmd["unix_ns_at_seq_0"]) * 1e-9
        self.dt_ns_seq = int(xmd["dt_ns_per_seq"])
        f_desc = f[::-1]                                       # order of the training .fil files
        self.df2_desc = f_desc ** -2 - f_desc[0] ** -2
        # pirate timestamps the event at the bottom edge of the band; it is referred to the highest channel
        self.f_ref = f_ref_mhz(edges, self.nchan)
        self.delay_edge_to_ref = KDM * (self.f_lo_edge ** -2 - self.f_ref ** -2)
        if self.nchan % NF:
            raise ValueError(f"{self.nchan} channels do not divide into {NF}")

    def unix_of_seq(self, seq):
        return self.unix0 + seq * self.dt_ns_seq * 1e-9


def geometry(band, ev):
    """For one event: decimation, first decimated column (absolute index) and per-channel delays (decimated)."""
    width = max(1, int(round(ev.width_ms * 1e-3 / band.dt_s)))
    dec = max(1, width // 2)
    tsamp = band.dt_s * dec
    t_ref = ev.fpga_timestamp / band.spfts * band.dt_s - ev.dm * band.delay_edge_to_ref   # absolute s
    i0 = int(round(t_ref / tsamp)) - NT // 2
    d = np.rint(KDM * ev.dm * band.df2_desc / tsamp).astype(np.int64)
    return dec, i0, d


def sample_range(band, ev):
    dec, i0, d = geometry(band, ev)
    return i0 * dec - dec, (i0 + NT + int(d.max()) + 1) * dec + dec          # absolute samples [a, b)


def load_beam(frames, xp):
    """Joins the frames of one beam: packed raw data (nchan, ntot/2), scale/offset (nchan, nmc, 2) and the absolute
    sample of the first column. xp = numpy or cupy (with cupy they are uploaded once per beam and message)."""
    frames = sorted(frames, key=lambda fr: fr.time_chunk_index)
    s0 = frames[0].time_chunk_index * frames[0].ntime
    packed = np.concatenate([np.asarray(fr.data) for fr in frames], axis=1)
    so = np.concatenate([np.asarray(fr.scales_offsets) for fr in frames], axis=1).astype(np.float32)
    return xp.asarray(packed), xp.asarray(so), s0


def ft_image(band, ev, packed, so, s0, xp):
    """Frequency-time (t, f) as in training (T11b), from pirate's raw data (int4 + scale/offset)."""
    dec, i0, d = geometry(band, ev)
    d = xp.asarray(d)
    ntot = packed.shape[1] * 2
    ft_desc = xp.empty((band.nchan, NT), xp.float32)
    k = xp.arange(NT * dec, dtype=xp.int64)                               # samples of the 256 decimated columns
    block = max(64, int(1.2e7 // (NT * dec)))                             # channels per block (~0.5 GB of temporaries)
    for c0 in range(0, band.nchan, block):
        c1 = min(band.nchan, c0 + block)
        cd = xp.arange(c0, c1)                                            # index in descending order
        ca = band.nchan - 1 - cd                                          # index in pirate's order
        r = (i0 + d[cd, None]) * dec + k[None, :] - s0                     # column relative to the frames
        outside = (r < 0) | (r >= ntot)
        rc = xp.clip(r, 0, ntot - 1)
        byte = packed[ca[:, None], rc // 2]
        nib = xp.where(rc % 2 == 0, byte & 0x0F, byte >> 4).astype(xp.int16)
        q = xp.where(nib >= 8, nib - 16, nib)
        mc = rc // 256
        scale, off = so[ca[:, None], mc, 0], so[ca[:, None], mc, 1]
        q = xp.where((q == -8) | outside, 0, q)                           # missing or outside the ring: q = 0
        x = q * scale + off
        ft_desc[c0:c1] = x.reshape(c1 - c0, NT, dec).mean(axis=2)
    ft = ft_desc.reshape(NF, band.nchan // NF, NT).mean(axis=1)           # 256 channels, from high to low frequency
    ft = ft.T                                                             # (t, f), like the h5 files of `your`
    return ft.get() if hasattr(ft, "get") else ft


def map_cutout(z, k):
    """DM-time (variant B of T11b): 256 × 256 of the window the grouper saved, centred on the event."""
    v = z["window"][k].astype(np.float32)
    c = NTC + int(z["itime"][k])
    out = np.full((NDM, NT), np.nan, np.float32)
    a, b = max(0, c - NT // 2), min(v.shape[1], c + NT // 2)
    out[:, a - (c - NT // 2): b - (c - NT // 2)] = v[:, a:b]
    lo, hi = int(z["valid"][k, 0]), int(z["valid"][k, 1])
    out[:lo], out[hi:] = np.nan, np.nan
    med = np.nanmedian(out)
    return np.nan_to_num(out, nan=med)


class Windows:
    """Indexes the chunk_*.npz files that grouper v2 writes, by chunk_fpga_start."""

    def __init__(self, folder):
        self.folder, self.seen, self.by_fpga = Path(folder), set(), {}

    def find(self, fpga_start, timeout):
        t_lim = time.time() + timeout
        while True:
            for p in self.folder.glob("chunk_*.npz"):
                if p.name in self.seen:
                    continue
                try:
                    with np.load(p) as z:
                        self.by_fpga[int(z["chunk_fpga_start"])] = p
                    self.seen.add(p.name)
                except Exception:                                   # the grouper's writer has not finished yet
                    pass
            if fpga_start in self.by_fpga:
                return np.load(self.by_fpga[fpga_start])
            if time.time() > t_lim:
                return None
            time.sleep(0.05)


class Files:
    """One subscription to the WriteFiles notifications; hands each written file to whoever waits for it."""

    def __init__(self, client):
        self.client, self.ready, self.cv = client, {}, threading.Condition()
        self.sub = client.subscribe_files()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for name, error, _ in self.sub:
            with self.cv:
                self.ready[name] = error
                self.cv.notify_all()

    def wait(self, names, timeout):
        t_lim = time.time() + timeout
        with self.cv:
            while not all(n in self.ready for n in names):
                left = t_lim - time.time()
                if left <= 0:
                    break
                self.cv.wait(left)
            return {n: self.ready.pop(n, "timeout") for n in names}


class Stage(frb_sifter_pb2_grpc.FrbSifterServicer):
    def __init__(self, a):
        self.a = a
        self.queue = queue.Queue()
        self.band = None
        self.sifter = FrbSifterClient(a.sifter, timeout=a.sifter_timeout)
        self.pirate = None
        self.files = None
        self.windows = Windows(a.windows)
        if a.images == "gpu":
            import cupy
            self.xp = cupy
        else:
            self.xp = np
        ip, port = a.model.rsplit(":", 1)
        self.model = Client((ip, int(port)), authkey=KEY)
        a.out.mkdir(parents=True, exist_ok=True)
        self.log = open(a.out / "fetch_events.csv", "w", newline="")
        self.w = csv.writer(self.log)
        self.w.writerow(["chunk_fpga_start", "beam", "fpga", "dm", "snr", "width_ms", "classified", "p_frb",
                         "reason", "t_received_unix", "t_sent_unix", "ms_raw", "ms_images", "ms_network"])
        threading.Thread(target=self._work, daemon=True).start()

    # --- gRPC: what the grouper sends ---
    def CheckConfiguration(self, request, context):
        xmd = yaml.safe_load(request.xengine_yaml)
        self.band = Band(xmd)
        print(f"fetch_stage: configuration received: {self.band.nchan} channels, sample {1e3 * self.band.dt_s:.5f} ms, "
              f"band {self.band.f_asc[0]:.4f}–{self.band.f_asc[-1]:.4f} MHz, reference {self.band.f_ref:.4f} MHz", flush=True)
        self.sifter.send_configuration(request.pirate_yaml, request.xengine_yaml, request.dedispersion_plan_yaml,
                                       request.grouper_yaml, request.search_ip_addr)
        return frb_sifter_pb2.ConfigReply(ok=True)

    def FrbEvents(self, request, context):
        self.queue.put((time.time(), request))
        return frb_sifter_pb2.FrbEventsReply(ok=True, message="")

    # --- work ---
    def _connect_pirate(self):
        if self.pirate is None:
            self.pirate = FrbSearchClient(self.a.pirate)
            self.nfs = Path(self.pirate.config.nfs_dir)
            self.files = Files(self.pirate)

    def _work(self):
        while True:
            t_rx, msg = self.queue.get()
            try:
                self._process(t_rx, msg)
            except Exception as e:                                  # never stop the chain because of a FETCH error
                print(f"fetch_stage: ERROR in chunk {msg.chunk_fpga_start}: {e!r}; forwarding unclassified", flush=True)
                self._forward(msg, {}, t_rx, {}, f"error: {e!r}"[:200])
            if self.queue.qsize() > 3:
                print(f"fetch_stage: WARNING queue of {self.queue.qsize()} messages (FETCH is not keeping up)", flush=True)

    def _process(self, t_rx, msg):
        evs = list(msg.events)
        cand = [i for i, e in enumerate(evs) if e.snr >= self.a.snr_min and self.band is not None]
        cand = sorted(cand, key=lambda i: -evs[i].snr)[: self.a.max_per_block]
        if not cand:
            self._forward(msg, {}, t_rx, {}, "below snr-min" if evs else "")
            return
        self._connect_pirate()
        times = {}
        t0 = time.perf_counter()
        # raw data: one WriteFiles per beam, with the union of the ranges of its events
        per_beam = {}
        for i in cand:
            a_, b_ = sample_range(self.band, evs[i])
            lo, hi = per_beam.get(evs[i].beam_id, (a_, b_))
            per_beam[evs[i].beam_id] = (min(lo, a_), max(hi, b_))
        requests = {}
        st = self.pirate.get_status()
        nt_chunk = int(self.pirate.config.time_samples_per_chunk)
        for beam, (a_, b_) in per_beam.items():
            acq = f"fetch/c{msg.chunk_fpga_start}_b{beam}"
            names = self.pirate.write_files([int(beam)], int(a_ * self.band.spfts), int(b_ * self.band.spfts), acq)
            requests[beam] = (acq, names)
            print(f"fetch_stage: request beam {beam}: chunks {a_ // nt_chunk}–{(b_ - 1) // nt_chunk} → {len(names)} files; "
                  f"ring start={st.rb_start} reaped={st.rb_reaped} processed={st.rb_processed} "
                  f"assembled={st.rb_assembled} end={st.rb_end}", flush=True)
        everything = [n for _, ns in requests.values() for n in ns]
        status = self.files.wait(everything, self.a.timeout_raw)
        times["ms_raw"] = 1e3 * (time.perf_counter() - t0)
        # map window (the grouper writes it when the next chunk finishes)
        z = self.windows.find(int(msg.chunk_fpga_start), self.a.timeout_windows)
        t1 = time.perf_counter()
        ft, dt, ok, reason, reason_beam = [], [], [], {}, {}
        frames_per_beam, loaded = {}, {}
        for beam, (acq, names) in requests.items():
            good = [n for n in names if status.get(n) == ""]
            frames_per_beam[beam] = [AssembledFrame.from_asdf(str(self.nfs / n)) for n in good]
            if len(good) < len(names):
                errors = sorted({str(status.get(n))[:80] for n in names if status.get(n) != ""})
                reason_beam[beam] = f"{len(names) - len(good)} of {len(names)} frames missing"
                print(f"fetch_stage: beam {beam}: {reason_beam[beam]}; errors: {errors}; "
                      f"missing: {[n for n in names if status.get(n) != ''][:3]}", flush=True)
        for i in cand:
            e = evs[i]
            if e.beam_id in reason_beam:                            # incomplete: the image would have gaps
                reason[i] = reason_beam[e.beam_id]
                continue
            if not frames_per_beam.get(e.beam_id):
                reason[i] = "no raw data"
                continue
            if z is None:
                reason[i] = "no grouper window"
                continue
            k = np.flatnonzero((z["beam"] == e.beam_id) & (z["fpga_timestamp"] == e.fpga_timestamp))
            if not len(k):
                reason[i] = "event not in the window"
                continue
            if e.beam_id not in loaded:
                loaded[e.beam_id] = load_beam(frames_per_beam[e.beam_id], self.xp)
            ft.append(ft_image(self.band, e, *loaded[e.beam_id], self.xp))
            dt.append(map_cutout(z, int(k[0])))
            ok.append(i)
        loaded.clear()
        if self.xp is not np:
            self.xp.get_default_memory_pool().free_all_blocks()
        if z is not None:
            z.close()
        for acq, _ in requests.values():                             # the frames are in memory now: delete them
            shutil.rmtree(self.nfs / acq, ignore_errors=True)
        times["ms_images"] = 1e3 * (time.perf_counter() - t1)
        prob = {}
        if ok:
            self.model.send_bytes(json.dumps({"n": len(ok)}).encode())
            self.model.send_bytes(np.ascontiguousarray(np.stack(ft), np.float32).tobytes())
            self.model.send_bytes(np.ascontiguousarray(np.stack(dt), np.float32).tobytes())
            r = json.loads(self.model.recv_bytes())
            prob = dict(zip(ok, r["p_frb"]))
            times["ms_network"] = r["ms"]
        reasons = {i: reason.get(i, "") for i in cand if i not in prob}
        reasons.update({i: "below snr-min or beyond the maximum per block" for i in range(len(evs)) if i not in cand})
        self._forward(msg, prob, t_rx, times, reasons)

    def _forward(self, msg, prob, t_rx, times, reasons):
        evs = list(msg.events)
        rfi = np.array([1.0 - prob[i] if i in prob else -1.0 for i in range(len(evs))])
        ev = FrbSifterEvents(
            beam_ids=np.array([e.beam_id for e in evs], np.int32),
            fpga_timestamps=np.array([e.fpga_timestamp for e in evs], np.int64),
            dms=np.array([e.dm for e in evs]), snrs=np.array([e.snr for e in evs]), rfi_probs=rfi,
            widths_ms=np.array([e.width_ms for e in evs]),
            subband_freqs_lo_MHz=np.array([e.subband_freq_lo_MHz for e in evs]),
            subband_freqs_hi_MHz=np.array([e.subband_freq_hi_MHz for e in evs]),
            tree_index=np.array([e.tree_index for e in evs], np.int32),
            chunk_fpga_start=msg.chunk_fpga_start, chunk_fpga_end=msg.chunk_fpga_end)
        self.sifter.send_events(beam_set_id=msg.beam_set_id, events=ev, coarsegrain_snr=list(msg.coarsegrain_snr),
                                from_simulator=msg.from_simulator)
        t_tx = time.time()
        for i, e in enumerate(evs):
            m = reasons if isinstance(reasons, str) else reasons.get(i, "")
            self.w.writerow([msg.chunk_fpga_start, e.beam_id, e.fpga_timestamp, f"{e.dm:.2f}", f"{e.snr:.2f}",
                             f"{e.width_ms:.1f}", int(i in prob), f"{prob[i]:.5f}" if i in prob else "", m,
                             f"{t_rx:.3f}", f"{t_tx:.3f}", f"{times.get('ms_raw', 0):.0f}",
                             f"{times.get('ms_images', 0):.0f}", f"{times.get('ms_network', 0):.0f}"])
        self.log.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", default="127.0.0.1:7600", help="address where the grouper sends its events")
    ap.add_argument("--sifter", default="127.0.0.1:7500")
    ap.add_argument("--pirate", default="127.0.0.1:6000", help="RPC of the pirate server")
    ap.add_argument("--model", default="127.0.0.1:7650", help="fetch_model.py")
    ap.add_argument("--windows", type=Path, required=True, help="--out folder of grouper v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--snr-min", type=float, default=7.0, help="only events with S/N >= this are classified")
    ap.add_argument("--max-per-block", type=int, default=16, help="maximum events classified per block")
    ap.add_argument("--images", choices=("gpu", "cpu"), default="gpu",
                    help="where to build the frequency-time: gpu (cupy, tens of ms) or cpu (numpy, 1-4 s for wide pulses)")
    ap.add_argument("--timeout-raw", type=float, default=15.0)
    ap.add_argument("--timeout-windows", type=float, default=8.0)
    ap.add_argument("--sifter-timeout", type=float, default=10.0)
    a = ap.parse_args()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    frb_sifter_pb2_grpc.add_FrbSifterServicer_to_server(Stage(a), server)
    server.add_insecure_port(a.listen)
    server.start()
    print(f"fetch_stage: listening on {a.listen} → sifter {a.sifter}", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    sys.exit(main())
