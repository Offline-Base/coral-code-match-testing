"""End to end on coral-01: question in, answer out, timed per stage.

Loads EmbeddingGemma-2 (text only) and the 40 scripts, reuses the library and column vectors
embed_all.py saved (query/document prompts), then for 60 test requests: embed the request on
the NPU, rank scripts, fill params, run the script on the CPU with pandas (chart included).
Run from EmbeddingGemma-2/ with the venv and torqfix on PYTHONPATH.
Usage: board_e2e.py eda_dir vectors.npz > log.jsonl
"""
import json, os, sys, time, warnings
from pathlib import Path

t_start = time.perf_counter()
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
EDA = Path(sys.argv[1]); sys.path.insert(0, str(EDA)); sys.path.insert(0, "src")
from router import fill_params, load_library, rank_scripts, unit  # noqa: E402
from runner import EmbeddingGemma2  # noqa: E402

os.environ.setdefault("EDA_OUT", "/tmp/eda_out"); Path(os.environ["EDA_OUT"]).mkdir(exist_ok=True)
t = time.perf_counter(); mods = load_library(EDA / "scripts"); lib_s = time.perf_counter() - t
Z = np.load(sys.argv[2])
lv, lib_ids, desc = unit(Z["lib_qd"]), list(Z["lib_id"]), Z["lib_kind"] == "desc"
cv = unit(Z["colname_qd"]); col_key = list(zip(Z["col_ds"], Z["col_name"]))
t = time.perf_counter(); dfs = {p.stem: pd.read_csv(p) for p in (EDA / "data").glob("*.csv")}; csv_s = time.perf_counter() - t
t = time.perf_counter()
m = EmbeddingGemma2("/home/root/sl2610-examples/models/Synaptics/Google-EmbeddingGemma-2", modalities=("text",))
model_s = time.perf_counter() - t
rss = lambda: int([l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]) // 1024
print(json.dumps({"startup_s": round(time.perf_counter() - t_start, 1), "import_scripts_s": round(lib_s, 1),
                  "read_csvs_s": round(csv_s, 2), "load_model_s": round(model_s, 1), "rss_mb": rss()}), flush=True)

tests = [t for f in sorted((EDA / "tests").glob("*.json")) for t in json.load(open(f))]
pick = tests[::5][:64]
for it in pick:
    df = dfs[it["dataset"]]
    t0 = time.perf_counter()
    q = unit(m.encode_text(it["request"], prompt_name="query")); t1 = time.perf_counter()
    ranked = rank_scripts(q, lv, lib_ids, "top2", desc, 1.1); sid = ranked[0][0]
    vecs = {c: cv[i] for i, (d, c) in enumerate(col_key) if d == it["dataset"]}
    params, _ = fill_params(mods[sid].META, it["request"], q, df, vecs); t2 = time.perf_counter()
    try:
        out = mods[sid].run(df, **params); err = ""
    except Exception as e:  # noqa: BLE001
        out, err = {}, f"{type(e).__name__}: {e}"[:150]
    t3 = time.perf_counter()
    print(json.dumps({"id": it["id"], "lang": it.get("lang"), "script": sid, "script_ok": sid in it["scripts"],
                      "embed_ms": round((t1 - t0) * 1e3), "route_fill_ms": round((t2 - t1) * 1e3, 1),
                      "run_ms": round((t3 - t2) * 1e3), "total_ms": round((t3 - t0) * 1e3),
                      "chart": bool(out.get("figure")), "err": err, "rss_mb": rss()}, ensure_ascii=False), flush=True)
m.close()
