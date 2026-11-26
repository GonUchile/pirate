# Rebuilding everything on a freshly formatted machine

What is in git (this repository, branch `charts-256beams`) and what is not, and the steps to get from an empty Linux
machine with an NVIDIA GPU to a running 256-beam chain.

## 1. What is in git and what is not

| Item | In git | How to get it |
|---|---|---|
| pirate (CUDA/C++ core, Python package) | yes, repository root | build, step 3 |
| `charts/` (64 beams: simulator, emitter, grouper v1, sifter, evaluation, configs, docs) | yes | — |
| `charts_256beams/` (this folder) | yes | — |
| CHARTS constants (`charts/constants.py`) | yes | copied from charts-experiment/charts-constants c5a9667 |
| CHIME catalogues and group-2 draws for the simulator | yes (`charts/01_simulator/catalogs/`, `group2_drawn_parameters.csv`) | — |
| Channel masks m1/m2 | yes (`charts/05_site_rfi/`) | — |
| **Simulated group 3** (4000 `.fil`, ~4 TB) | no | regenerate, step 5 (~95 min with 24 cores) |
| **Site RFI model** (`charts/05_site_rfi/site_rfi_model.npz`, 177 MB) | no (> 100 MB) | copy it, or a Release asset; rebuilding needs the site baseband of 2026-09-02 |
| **FETCH weights** (T11c base fold 0: `final.h5` 115 MB + `metricas.json`) | no (> 100 MB) | copy them, or a Release asset; set `FETCH_MODEL_DIR` |
| FETCH code (tf_keras fork) and its environment | no (not ours) | the s-engine code of the CHARTS team, step 4 |

GitHub refuses files over 100 MB in commits; the two files above can go as assets of a GitHub *Release* of this
repository (up to 2 GB each): on github.com → Releases → Draft a new release → attach the files. Keep a copy anyway.

## 2. System

- Linux (tested: Ubuntu 24.04), NVIDIA driver and CUDA toolkit (tested: CUDA 13.1), `gcc`, `make`, git.
- RTX 4090 or similar (24 GB); RAM ≥ 256 GB for 256 beams (pirate pool ~190–235 GiB), ≥ 150 GB for 64 beams.
- Miniconda (or another conda) for the environments.

## 3. pirate and its environment

```bash
git clone git@github.com:GonUchile/pirate.git && cd pirate && git checkout charts-256beams
bash charts/install_pirate.sh ~/envs/pirate 89   # conda environment + build of pirate and ksgpu (89 = RTX 4090; charts/INSTALL.md)
conda activate ~/envs/pirate
pirate_frb show dedisperser charts_256beams/configs/dedispersion_256b.yml   # check: dm_max ≈ 1179
```

## 4. FETCH environment (for the classification stage)

Get the s-engine code from the CHARTS team (it contains the `fetch` fork with `tf_keras` in `fetch/`), create a Python environment with TensorFlow 2.21, tf_keras and
that fork (`pip install -r fetch/requirements.txt && pip install -e fetch`), and point the launcher to it with
`CHARTS_FETCH_ENV=/path/to/env`. Put the T11c weights in a folder and set
`FETCH_MODEL_DIR=/path/to/base_p0` (needs `final.h5` and `metricas.json`).

## 5. Simulated data (group 3 on the real grid)

```bash
cd charts/01_simulator
python -m venv ~/sim && ~/sim/bin/pip install -r requirements.txt
~/sim/bin/python 12_generate_comparison_set_21504.py --workers 24 --out /data/group3_real    # ~95 min, ~4 TB
export CHARTS_SET_DIR=/data/group3_real
```

Same draws and seeds as before: the files are reproducible. `--grid legacy` rebuilds the old grid (1 ms) byte by byte.

## 6. Run

```bash
cd charts_256beams
conda activate ~/envs/pirate
export CHARTS_FETCH_ENV=~/envs/fetch FETCH_MODEL_DIR=~/models/t11c_base_p0 CHARTS_SET_DIR=/data/group3_real
MODE=local ./run_chain.sh /data/runs/local_test         # ~15 min; OUT/summary.md
```

For the 64-beam chain and its evaluation, see `charts/README.md` (`06_configs/test_128b.yml` is the real system).
