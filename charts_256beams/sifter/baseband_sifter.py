#!/usr/bin/env python
"""CHARTS sifter with the baseband flag (pirate environment).

Receives the FrbEvents (from fetch_stage.py, with rfi_prob = 1 − p_frb of FETCH; −1 = not classified), logs all
events and raises the BASEBAND FLAG when:
    p_frb >= --cut  and  DM <= --dm-max-baseband  and  S/N >= --snr-min-baseband
The same burst seen in several beams or in consecutive blocks is flagged once (same arrival at the reference
frequency within ±0.2 s and DM within ±max(5 %, 2), or the same beam within --dup-window seconds).

For each event it computes:
  latency = reception time − arrival time of the pulse at the bottom edge of the band (where pirate timestamps it);
  margin  = --buffer-s − sweep(DM) − latency: what is left in the X-node baseband ring buffer.
The flag is only logged (baseband_flags.csv and a BASEBAND_FLAG line in the log): nothing is sent to the X-engine yet;
that request is the next step, once its interface is defined (the kotekan send plan proposes triggers in seq units).

Usage (pirate environment): python baseband_sifter.py --listen 127.0.0.1:7500 --out DIR
"""
import argparse
import csv
import sys
import threading
import time
from collections import deque
from concurrent import futures
from pathlib import Path

import grpc
import yaml

from pirate_frb.rpc.grpc import frb_sifter_pb2, frb_sifter_pb2_grpc

KDM = 4.148808e3                  # pirate's k_dm: the event DMs are in its convention


def f_ref_mhz(edges, nfreq):
    """Time reference: the highest channel of the band (501.6 MHz with the old grid, edge 501.75 MHz)."""
    if abs(edges[-1] - 501.7502235469449) < 1e-3:
        return 501.6
    return edges[-1] - (edges[-1] - edges[0]) / nfreq / 2


class Sifter(frb_sifter_pb2_grpc.FrbSifterServicer):
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.xmd = None
        self.recent = deque()                                  # (beam, t_ref_unix, dm, t_mark) of recent flags
        a.out.mkdir(parents=True, exist_ok=True)
        self.f_ev = open(a.out / "sifter_events.csv", "w", newline="")
        self.f_bb = open(a.out / "baseband_flags.csv", "w", newline="")
        self.w_ev, self.w_bb = csv.writer(self.f_ev), csv.writer(self.f_bb)
        head = ["t_received_unix", "chunk_fpga_start", "beam", "fpga", "t_edge_unix", "dm", "snr", "width_ms",
                "p_frb", "classified", "latency_s", "sweep_s", "margin_s", "flag"]
        self.w_ev.writerow(head)
        self.w_bb.writerow(head)
        self.n_msg = self.n_ev = self.n_bb = 0

    def CheckConfiguration(self, request, context):
        if request.protocol_version != frb_sifter_pb2.PROTOCOL_VERSION_CURRENT:
            msg = f"protocol_version {request.protocol_version} != {frb_sifter_pb2.PROTOCOL_VERSION_CURRENT}"
            print(f"baseband_sifter: configuration REJECTED ({msg})", flush=True)
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, msg)
        x = yaml.safe_load(request.xengine_yaml)
        edges = [float(v) for v in x["zone_freq_edges"]]
        self.xmd = dict(unix0=int(x["unix_ns_at_seq_0"]) * 1e-9, dt_ns=int(x["dt_ns_per_seq"]),
                        f_lo=edges[0], f_hi=edges[-1], beams=len(x.get("beam_ids", [])),
                        f_ref=f_ref_mhz(edges, sum(int(v) for v in x["zone_nfreq"])))
        (self.a.out / "xengine_metadata.yml").write_text(request.xengine_yaml)
        (self.a.out / "pirate_config.yml").write_text(request.pirate_yaml)
        print(f"baseband_sifter: configuration OK: {self.xmd['beams']} beams, band {edges[0]:.3f}–{edges[-1]:.3f} MHz",
              flush=True)
        return frb_sifter_pb2.ConfigReply(ok=True)

    def _duplicate(self, beam, t_ref, dm, now):
        """Same burst: another beam with the same arrival and DM, or the same beam within --dup-window seconds (a bright
        FRB leaves events at neighbouring DMs during its whole sweep: in the local validation, ~25 events from one)."""
        while self.recent and now - self.recent[0][3] > max(120, self.a.dup_window):
            self.recent.popleft()
        return any((b == beam and abs(t_ref - t) <= self.a.dup_window)
                   or (abs(t_ref - t) <= 0.2 and abs(dm - d) <= max(0.05 * d, 2.0))
                   for b, t, d, _ in self.recent)

    def FrbEvents(self, request, context):
        now = time.time()
        if self.xmd is None:
            return frb_sifter_pb2.FrbEventsReply(ok=False, message="no configuration")
        a, x = self.a, self.xmd
        with self.lock:
            self.n_msg += 1
            for e in request.events:
                self.n_ev += 1
                t_edge = x["unix0"] + e.fpga_timestamp * x["dt_ns"] * 1e-9
                sweep = KDM * e.dm * (x["f_lo"] ** -2 - x["f_hi"] ** -2)
                t_ref = t_edge - KDM * e.dm * (x["f_lo"] ** -2 - x["f_ref"] ** -2)
                lat = now - t_edge
                margin = a.buffer_s - sweep - lat
                classified = e.rfi_prob >= 0
                p = 1.0 - e.rfi_prob if classified else float("nan")
                flag = ""
                if classified and p >= a.cut and e.dm <= a.dm_max_baseband and e.snr >= a.snr_min_baseband:
                    if self._duplicate(e.beam_id, t_ref, e.dm, now):
                        flag = "duplicate"
                    else:
                        flag = "BASEBAND" if margin > 0 else "BASEBAND_LATE"
                        self.recent.append((e.beam_id, t_ref, e.dm, now))
                row = [f"{now:.3f}", request.chunk_fpga_start, e.beam_id, e.fpga_timestamp, f"{t_edge:.3f}",
                       f"{e.dm:.2f}", f"{e.snr:.2f}", f"{e.width_ms:.1f}", "" if not classified else f"{p:.5f}",
                       int(classified), f"{lat:.3f}", f"{sweep:.2f}", f"{margin:.2f}", flag]
                self.w_ev.writerow(row)
                if flag.startswith("BASEBAND"):
                    self.n_bb += 1
                    self.w_bb.writerow(row)
                    print(f"BASEBAND_FLAG{'' if margin > 0 else ' (LATE)'} beam={e.beam_id} dm={e.dm:.1f} "
                          f"snr={e.snr:.1f} p_frb={p:.3f} latency={lat:.2f}s margin={margin:.2f}s", flush=True)
            self.f_ev.flush()
            self.f_bb.flush()
            if self.n_msg % 30 == 0:
                print(f"baseband_sifter: {self.n_msg} messages, {self.n_ev} events, {self.n_bb} flags", flush=True)
        return frb_sifter_pb2.FrbEventsReply(ok=True, message="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", default="127.0.0.1:7500")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cut", type=float, default=0.2171,
                    help="minimum p_frb (0.2171 = 95 %% recall cut of T11c; 0.00537 = 99 %% recall)")
    ap.add_argument("--dm-max-baseband", type=float, default=1000.0)
    ap.add_argument("--snr-min-baseband", type=float, default=7.0)
    ap.add_argument("--dup-window", type=float, default=40.0,
                    help="s: in the same beam, one flag per burst within this window (>= sweep at the maximum DM)")
    ap.add_argument("--buffer-s", type=float, default=39.7,
                    help="seconds kept by the X-node baseband ring buffer. Estimate for V1: 512 GB / (64 antennas × "
                         "1 pol × 672 B per 10/3 µs) = 39.7 s, if the whole RAM is used (to be confirmed)")
    a = ap.parse_args()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    frb_sifter_pb2_grpc.add_FrbSifterServicer_to_server(Sifter(a), server)
    server.add_insecure_port(a.listen)
    server.start()
    print(f"baseband_sifter: listening on {a.listen}; flag if p_frb ≥ {a.cut}, DM ≤ {a.dm_max_baseband}, "
          f"S/N ≥ {a.snr_min_baseband}; buffer {a.buffer_s} s", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    sys.exit(main())
