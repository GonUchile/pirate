#!/usr/bin/env python
"""FETCH model server for the chain (runs in the s-engine environment, with TensorFlow and the tf_keras FETCH fork).

Loads FETCH model "a" with the weights fine-tuned in test T11c (base, fold 0: final.h5 + metrics.json/metricas.json,
not in git: see REBUILD.md), converts it to FP16 as in T22, and serves requests from fetch_stage.py over a local
socket (multiprocessing.connection, with a key). It does not use pickle: the two environments have different numpy
versions.

Protocol per request:
  → bytes: JSON {"n": n}
  → bytes: ft float32 (n, 256, 256)  frequency-time (t, f), channels from high to low frequency, not normalized
  → bytes: dt float32 (n, 256, 256)  DM-time (dm, t), cut of pirate's map, not normalized
  ← bytes: JSON {"p_frb": [...], "ms": network time}
The normalization is the training one (T11c).

Usage: environments/s-engine/bin/python fetch_model.py --address 127.0.0.1:7650 [--precision fp16] [--model-dir DIR]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing.connection import Listener
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("FETCH_MEM_LIMIT", "4000")
import numpy as np
from scipy import signal

DEFAULT_MODEL_DIR = os.environ.get("FETCH_MODEL_DIR")
KEY = b"charts-fetch"


def normalize(ft, dt):
    """As in training (T11c): ft (n, t, f) → (n, f, t); dt (n, dm, t)."""
    ft = np.nan_to_num(np.transpose(ft, (0, 2, 1)))
    ft = signal.detrend(ft, axis=2)
    ft /= ft.std(axis=(1, 2), keepdims=True) + 1e-9
    ft -= np.median(ft, axis=(1, 2), keepdims=True)
    dt = np.nan_to_num(dt).copy()
    dt /= dt.std(axis=(1, 2), keepdims=True) + 1e-9
    dt -= np.median(dt, axis=(1, 2), keepdims=True)
    return ft.astype(np.float32), dt.astype(np.float32)


def load_weights(model, path):
    """Loads an h5 save_weights() layer by layer, by weight name (tf_keras fails to convert it with load_weights)."""
    import h5py
    with h5py.File(path) as h:
        for layer in model.layers:
            if layer.name not in h or not layer.weights:
                continue
            g = h[layer.name]
            names = [n.decode() if isinstance(n, bytes) else n for n in g.attrs["weight_names"]]
            by_name = {n: np.asarray(g[n]) for n in names}
            for w in layer.weights:
                cand = [n for n in names if n == w.name] or [n for n in names if n.endswith("/" + w.name)]
                if len(cand) != 1 or by_name[cand[0]].shape != tuple(w.shape):
                    raise ValueError(f"{layer.name}: weight {w.name} not found ({len(cand)} candidates)")
                w.assign(by_name[cand[0]])


def build(precision, model_dir):
    import tf_keras
    from fetch.utils import get_model, ready_for_train
    m32 = ready_for_train(get_model("a"), nf=4, ndt=2, nft=2)
    load_weights(m32, model_dir / "final.h5")
    if precision == "fp32":
        return m32
    tf_keras.mixed_precision.set_global_policy("mixed_float16")
    output = m32.layers[-1].name

    def to_fp16(node):
        if isinstance(node, dict):
            cfg = node.get("config")
            if isinstance(cfg, dict) and "dtype" in cfg and node.get("class_name") != "InputLayer":
                cfg["dtype"] = "float32" if cfg.get("name") == output else "mixed_float16"
            for v in node.values():
                to_fp16(v)
        elif isinstance(node, list):
            for v in node:
                to_fp16(v)
    arch = json.loads(m32.to_json())
    to_fp16(arch)
    m16 = tf_keras.models.model_from_json(json.dumps(arch))
    load_weights(m16, model_dir / "final.h5")
    return m16


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--address", default="127.0.0.1:7650")
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR) if DEFAULT_MODEL_DIR else None,
                    help="folder with final.h5 and metrics.json (or metricas.json); env FETCH_MODEL_DIR")
    a = ap.parse_args()
    if a.model_dir is None:
        sys.exit("fetch_model: give --model-dir or export FETCH_MODEL_DIR (T11c weights, see REBUILD.md)")
    model = build(a.precision, a.model_dir)
    x0 = {"data_freq_time": np.zeros((a.batch, 256, 256, 1), np.float32),
          "data_dm_time": np.zeros((a.batch, 256, 256, 1), np.float32)}
    for _ in range(3):
        model.predict_on_batch(x0)                         # warm up: the first call compiles
    mfile = a.model_dir / "metrics.json" if (a.model_dir / "metrics.json").exists() else a.model_dir / "metricas.json"
    m = json.loads(mfile.read_text())
    cuts = m.get("val_cuts", m.get("cortes_val"))
    ip, port = a.address.rsplit(":", 1)
    with Listener((ip, int(port)), authkey=KEY) as lst:
        print(f"fetch_model: ready on {a.address} ({a.precision}); T11c validation cuts: {cuts}", flush=True)
        while True:
            con = lst.accept()
            print("fetch_model: fetch_stage connected", flush=True)
            try:
                while True:
                    n = json.loads(con.recv_bytes())["n"]
                    ft = np.frombuffer(con.recv_bytes(), np.float32).reshape(n, 256, 256)
                    dt = np.frombuffer(con.recv_bytes(), np.float32).reshape(n, 256, 256)
                    t0 = time.perf_counter()
                    ftn, dtn = normalize(ft, dt)
                    p = []
                    for j in range(0, n, a.batch):
                        m_ = min(a.batch, n - j)
                        # always the same batch size (zero padded): with another size TensorFlow recompiles (5 s)
                        bf = np.zeros((a.batch, 256, 256, 1), np.float32)
                        bd = np.zeros((a.batch, 256, 256, 1), np.float32)
                        bf[:m_, ..., 0], bd[:m_, ..., 0] = ftn[j:j + m_], dtn[j:j + m_]
                        x = {"data_freq_time": bf, "data_dm_time": bd}
                        p.append(np.asarray(model.predict_on_batch(x))[:m_, 1])
                    p = np.concatenate(p) if p else np.zeros(0)
                    con.send_bytes(json.dumps({"p_frb": [float(v) for v in p],
                                               "ms": 1e3 * (time.perf_counter() - t0)}).encode())
            except (EOFError, ConnectionResetError):
                print("fetch_model: fetch_stage disconnected; waiting for another connection", flush=True)
                con.close()


if __name__ == "__main__":
    sys.exit(main())
