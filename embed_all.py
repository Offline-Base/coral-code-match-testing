"""Embed everything the EDA router needs, on the Coral NPU, once: the library (each script's
description and example requests), each dataset's columns, and every test request.

Two prompt pairs are embedded so the analysis can compare them:
  sym:  "Classification" for both sides (what the router/safety screens used, 2d)
  qd:   "query" for requests, "document" for library texts and columns (retrieval style)
Saves vectors and per-call timings to an npz; the routing itself is analysed off the board
(numpy only) by route_eval.py.
Run from EmbeddingGemma-2/ with the venv and torqfix on PYTHONPATH.
Usage: embed_all.py eda_dir out.npz
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from runner import EmbeddingGemma2  # noqa: E402

EDA, OUT = Path(sys.argv[1]), sys.argv[2]


def load_meta(p):
    spec = importlib.util.spec_from_file_location(p.stem, p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.META


metas = [load_meta(p) for p in sorted((EDA / "scripts").glob("*.py"))]
lib = [(m["id"], "desc", m["description"]) for m in metas] + [(m["id"], "ex", e) for m in metas for e in m["examples"]]


def col_docs(name, s):
    human = name.replace("_", " ")
    if s.dtype == object or str(s.dtype) in ("str", "string") or s.nunique() <= 12:
        vals = ", ".join(map(str, s.dropna().astype(str).value_counts().index[:4]))
    else:
        vals = ", ".join(f"{v:g}" for v in s.dropna().sample(3, random_state=0))
    return human, f"{human}: values like {vals}"


cols = []
for f in sorted((EDA / "data").glob("*.csv")):
    df = pd.read_csv(f)
    for c in df.columns:
        a, b = col_docs(c, df[c])
        cols.append((f.stem, c, a, b))

tests = []
for f in sorted((EDA / "tests").glob("*.json")):
    tests += json.load(open(f))

m = EmbeddingGemma2("/home/root/sl2610-examples/models/Synaptics/Google-EmbeddingGemma-2", modalities=("text",))
ms = []


def emb(texts, prompt):
    out = []
    for t in texts:
        s = time.perf_counter(); out.append(m.encode_text(t, prompt_name=prompt)); ms.append((time.perf_counter() - s) * 1e3)
    return np.stack(out).astype(np.float32)


res = {}
for tag, (q, d) in {"sym": ("Classification", "Classification"), "qd": ("query", "document")}.items():
    res[f"lib_{tag}"] = emb([t for _, _, t in lib], d)
    res[f"colname_{tag}"] = emb([a for *_, a, _ in cols], d)
    res[f"colvals_{tag}"] = emb([b for *_, b in cols], d)
    req_ms0 = len(ms)
    res[f"req_{tag}"] = emb([t["request"] for t in tests], q)
    res[f"req_ms_{tag}"] = np.array(ms[req_ms0:], np.float32)
    print(tag, "done", len(ms), "embeddings, median ms", round(float(np.median(ms)), 1), flush=True)
m.close()
np.savez(OUT, lib_id=[i for i, _, _ in lib], lib_kind=[k for _, k, _ in lib], lib_text=[t for *_, t in lib],
         col_ds=[c[0] for c in cols], col_name=[c[1] for c in cols],
         test_id=[t["id"] for t in tests], **res)
print("saved", OUT, len(lib), "library texts,", len(cols), "columns,", len(tests), "requests")
