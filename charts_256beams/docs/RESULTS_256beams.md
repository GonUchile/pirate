# 256 beams on one RTX 4090: results (tests T18–T23, November 2026)

All tests on the search node (one RTX 4090 with 24 GB, 32 cores, 314 GB of RAM), 21 504 channels, DM ≤ 1105,
boxcar ≤ 32 samples, 4-bit input. **They were run on the old simulated grid (1.000 ms samples, centres 300.0–501.6
MHz) before the real CHARTS constants were adopted (2026-11-25)**; with 1.0667 ms samples a chunk lasts 2.18 s
instead of 2.048 s and the PCIe traffic is ~7 % lower, so the time margins below are slightly conservative.

## T18 — Does the search keep up with 256 beams?

`pirate_frb time_dedisperser -b 256` (GPU alone):

| max_gpu_clag | pirate GPU memory | tree RAM | Real-time capacity (GPU at 100 %) |
|---|---|---|---|
| **1** | **13.4 GB** | **130 GB** | **398 beams** → 256 use ~64 % |
| 2 | 22.3 GB | 121 GB | 481, but leaves no GPU for the grouper |
| 3 | 33.0 GB | 110 GB | does not fit |

With clag 1 pirate moves 11.4 GB/s in each direction over PCIe (half of the measured ~22 GB/s): it is PCIe-bound.

Chain run (light emitter: 1 beam with .fil files, 255 with precomputed noise; 4 receivers; 7 min, 199 chunks; rate 0.96×
real time, limited by the emitter's CPU):

| Resource | pirate (server) | grouper v1 | Total search | Available |
|---|---|---|---|---|
| VRAM | 14.2 GiB | 1.4 GiB | **15.6 GiB** | 24 GiB |
| RAM | 182 GiB (tree ~121 + ring ~54) | 0.5 GiB | **~183 GiB** | 314 GiB |
| CPU | 6.3 cores (reception) | 0.5 core | **~7 cores** | 32 |
| Input | ~19–21.5 Gbit/s | — | — | — |

pirate takes 1.32 s per 2.048 s chunk and overlaps with the grouper: **pirate + grouper keep up with 256 beams**. The
grouper v1 took 1.11 s per chunk (regions 0.75 s) and was the next bottleneck.

## T19 — grouper v2: peak search in one CUDA kernel

One kernel per batch marks the local maxima of pirate's DM-time map and computes the v0 maximum per beam. Offline: 48×
faster than v1 with 256 beams (2.5 vs 119 ms per chunk), finds 100 % of the v1 region maxima plus ~8 % secondary
maxima (joined by the per-burst grouping). In the chain: 256 beams 1113 → 293 ms per chunk; with site RFI + mask m1 it
detects the same as v1. New options `--cap-per-beam` and `--sifter-timeout 10`.

## T20 — Coincidence between beams as an RFI filter (off by default)

Remove an event if events appear in N or more beams within ±W s (arrival at the top frequency):
- Site RFI without mask: N ≥ 16 within ±20 ms removes 98.8 % of the events offline, but in the full run it also removes
  the FRBs (Recall A 60.6 → 2.4 %): with ~46 events/s per beam, any FRB coincides by chance.
- With mask m1 it removes nothing (~0.8 events/s per beam: residual false positives do not coincide between beams).
- Conclusion: not useful with this simulated RFI (almost continuous and identical in all beams); it may help against
  sporadic strong RFI with a low background rate, with a threshold relative to the chance coincidence and real
  multibeam RFI. Options kept in grouper v2 (`--coincidence N,W[,dm_tol]`).

## T21 — Per-burst grouping in C

`grouper/group_bursts.c`: same rule as the Python loop, accepted events per beam kept sorted by t_top with binary
search. Identical to Python in 284 real chunks (with and without RFI). 256 beams: grouper 293 → **175 ms per chunk**
(max 206 ms); the grouping itself 107 → 1.7 ms. 64 beams with RFI + m1: ~0.10 s per chunk.

## T22 — FETCH next to 256 beams (see the thesis repository, 06_fetch)

FETCH network in FP16: 0.81–0.99 ms per candidate, same decisions as FP32 (0 of 956 change at the 99 % cut). With 256
beams and 358 candidates per chunk: pirate, the grouper and the FETCH network in FP16 run together on the GPU without
falling behind (network 1.16 s per chunk, max 1.43 s, 0 of 175 chunks late). The images could not be measured with the
test emitter on the same CPU (they compete with it); alone they take ~0.7 s per chunk with 8 threads.

## T23 — Full chain for the X-node test (2026-11-19)

pirate → grouper v2 → FETCH stage → baseband sifter (this folder; `run_chain.sh`). Local validation with 256 beams:
works end to end (metadata OK; the 3 FRBs of beam 0 classified with p_frb 0.95–0.99 and flagged). Problems found and
fixed: the test emitter ran out of RAM with a 20-chunk ring (ring 12 in local mode); frequency-time images in numpy took
1–4 s with 48 ms pulses (moved to the GPU with cupy: 2–50 ms, identical); the network recompiled with each batch size
(fixed batch size); a bright FRB left ~25 events at neighbouring DMs (one flag per beam every 40 s).

## Power and load

GPU power (limit 450 W, idle ~16 W), search with the emitter on the CPU: 256 beams ~109 W (24 %); + FETCH network in
FP16 ~138 W (31 %). nvidia-smi's "utilization" reads ~100 % with 256 beams even at a quarter of the power: it is not a
load measure. Diagnosis: compute is not the limit; GPU memory (it does not allow a larger clag), PCIe and RAM are.

## Open items

- Validate the chain on the real grid (1.0667 ms, regenerated group 3) and with the real X-engine (kotekan
  `pirateNetworkSend`, V1 = 128 beams in two half-band shards).
- Dynamic per-channel RFI mitigation before pirate; FETCH load test with the emitter on another node.
- FETCH reads the raw data through files (`WriteFiles` to /dev/shm, ~0.4 GB per beam and event): fine for a few events
  per chunk (S/N ≥ 7); hundreds per chunk would need reading pirate's ring without files.
- The baseband request to the X-engine is not implemented (the flag is only logged).
