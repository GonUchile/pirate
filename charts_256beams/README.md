# charts_256beams — 256-beam FRB search chain for CHARTS

Continuation of `../charts/` (64 beams) for the 256-beam work: grouper v2 with a CUDA peak kernel and C grouping, the
FETCH classification stage, the sifter with the baseband flag, and the launcher of the full chain for the test with
the real X-engine. It uses the CHARTS constants of `../charts/constants.py` (real system: 0.3 MHz channels centred
300.0–501.3 MHz, 21 504 fine channels, 1.0667 ms samples, pirate clock `dt_ns_per_seq` 3333 × 320) and the emitter,
grouper base and evaluation of `../charts/`.

```
X-engine(s) ─TCP, pirate protocol─▶ pirate server ─DM-time map─▶ grouper v2 ─events─▶ fetch_stage ─events + rfi_prob─▶ baseband_sifter
                                       │ raw ring                                │ map windows    │ raw data (WriteFiles)        │ baseband flag
                                       └─────────────────────────────────────────┴────────────────┘                              ▼
                                                                                         fetch_model (FETCH network, FP16)   baseband_flags.csv
```

## Contents

| Path | What | Environment |
|---|---|---|
| `run_chain.sh` | Launches everything, checks the metadata, runs and shuts down; writes `summary.md`. `MODE=xnode` (real X-engine) or `MODE=local` (test emitter) | — |
| `configs/dedispersion_256b.yml` | pirate: 256 beams, rank 15 (DM ≤ 1179), 1.06656 ms, clag 1 | — |
| `configs/server_256b.template.yml` | pirate server: receivers, RAM pool, raw ring, dumps to /dev/shm | — |
| `configs/emitter_256b_local.yml` | `../charts/07_emitter/emitter.py` for local mode (1 beam with data, 255 with noise) | — |
| `grouper/grouper_v2.py` | Grouper v2: local maxima of pirate's map in one CUDA kernel, per-burst grouping, k events per beam, map windows | pirate |
| `grouper/group_bursts.{c,py}` | Per-burst grouping in C (ctypes, compiled on first use) and the Python reference | pirate |
| `grouper/compare_events.py` | Compares the events of two runs (sifter.log) | — |
| `fetch/fetch_stage.py` | Between grouper and sifter: asks pirate for the raw data, builds the FETCH images as in training, fills `rfi_prob = 1 − p_frb` | pirate |
| `fetch/fetch_model.py` | FETCH network (T11c weights) in FP16, served over a local socket | s-engine (TensorFlow + FETCH fork) |
| `sifter/baseband_sifter.py` | Logs events, latency and buffer margin; raises the baseband flag | pirate |
| `tools/verify_metadata.py` | Compares the X-engine metadata with the dedispersion config | pirate |
| `tools/summary.py` | Summary of a run | pirate |
| `docs/RESULTS_256beams.md` | Results of tests T18–T23 | — |
| `REBUILD.md` | From a freshly formatted PC to a running chain | — |

## Run

```bash
cd charts_256beams
conda activate /path/to/pirate/environment
export CHARTS_FETCH_ENV=/path/to/fetch/environment FETCH_MODEL_DIR=/path/to/t11c/weights
# validation on this machine (needs the group 3 simulated on the real grid)
CHARTS_SET_DIR=/path/to/group3 MODE=local ./run_chain.sh /path/to/out
# with the real X-engine: one receiver per shard, on the search-node IPs of each link
MODE=xnode RX="IP_A:5000,IP_B:5001" DURATION=1800 ./run_chain.sh /path/to/out
```

During the run: `tail -f OUT/sifter.log` shows the `BASEBAND_FLAG` lines; `OUT/fetch_stage.log` warns if FETCH falls
behind. At the end: `OUT/summary.md`. Environment variables of the launcher are listed at the top of `run_chain.sh`.

## Rules and parameters

- **Grouper:** sends events with S/N ≥ `GROUPER_T` (7.5; with 256 beams, 7 gives about 1900 noise events per hour), up to 4 per beam and 1024 per chunk.
- **FETCH:** classifies events with S/N ≥ `SNR_FETCH` (7.5), up to 16 per chunk, the highest S/N first. Frequency-time
  from pirate's raw ring (requested with `WriteFiles`), DM-time cut from the map window saved by the grouper (written
  when the next chunk finishes, so FETCH waits ~1 chunk).
- **Baseband flag:** p_frb ≥ `CUT` (0.2171, 95 % recall of T11c), DM ≤ `DM_BB` (1000), S/N ≥ 7; one flag per burst.
  `BASEBAND` if the margin (`BUFFER_S` − sweep(DM) − latency) is positive, `BASEBAND_LATE` otherwise. Nothing is sent
  to the X-engine yet.
- **Raw ring:** 20 chunks (43.7 s) with the X-engine, enough for FETCH up to DM 1107; 12 in local mode.

## Real X-engine (kotekan)

kotekan's sender is the stage `pirateNetworkSend` (charts-experiment/kotekan, branch `feat/pirate-network-send`). V1
sends 128 beams in two half-band shards, each on its own link: pirate adapts `beams_per_gpu` to the metadata, and
`tools/verify_metadata.py --any-beams` accepts it. Before the test, the metadata must say `zone_freq_edges:
[299.85, 501.45]`, `dt_ns_per_seq: 3333`, `seq_per_frb_time_sample: 320` (see `../charts/docs/PROTOCOL_…md`).
