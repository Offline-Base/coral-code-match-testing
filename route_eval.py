"""Score the EDA router from the vectors embed_all.py made on the board (numpy only, no model).

1. Script choice: top-1 and top-3 accuracy for each prompt pair (sym, qd) and aggregation
   (max, top2, mean), plus a word-overlap baseline with no model, by language and by writer.
2. Columns: with the best setting, fill each item's params from its own top-1 script and compare
   the chosen column set with the labelled one (name-only vs name+values column texts).
3. End to end: run the chosen script with the filled params; count runs that finish, and items
   fully right (script accepted and columns exactly the labelled set).
Usage: route_eval.py vectors.npz > summary.json   (errors to eval_errors.jsonl)
"""
import json, math, os, sys, time, warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from router import fill_params, load_library, rank_scripts, unit, words  # noqa: E402

warnings.filterwarnings("ignore")
os.environ.setdefault("EDA_OUT", "/private/tmp/claude-501/s/805252646685/scratchpad/eda_out")
Path(os.environ["EDA_OUT"]).mkdir(parents=True, exist_ok=True)
Z = np.load(sys.argv[1])
tests = {t["id"]: t for f in sorted((HERE / "tests").glob("*.json")) for t in json.load(open(f))}
items = [tests[i] for i in Z["test_id"]]
lib_ids, lib_kind, lib_text = list(Z["lib_id"]), Z["lib_kind"], list(Z["lib_text"])
mods = load_library(HERE / "scripts")
dfs = {p.stem: pd.read_csv(p) for p in (HERE / "data").glob("*.csv")}
writer = lambda t: t["id"].rsplit("-", 1)[0]


def acc(ranks):
    r = defaultdict(lambda: [0, 0, 0])
    for t, rk in zip(items, ranks):
        ok1 = rk[0] in t["scripts"]; ok3 = any(s in t["scripts"] for s in rk[:3])
        for key in ("all", f"lang:{t.get('lang', 'en')}", f"writer:{writer(t)}"):
            r[key][0] += ok1; r[key][1] += ok3; r[key][2] += 1
    return {k: {"top1": round(a / n, 3), "top3": round(b / n, 3), "n": n} for k, (a, b, n) in sorted(r.items())}


# word-overlap baseline: tf-idf cosine, no model
docs = [Counter(words(t)) for t in lib_text]
df_ = Counter(w for d in docs for w in d)
idf = {w: math.log(len(docs) / c) + 1 for w, c in df_.items()}
vocab = {w: i for i, w in enumerate(idf)}


def tfidf(c):
    v = np.zeros(len(vocab), np.float32)
    for w, n in c.items():
        if w in vocab:
            v[vocab[w]] = n * idf[w]
    return v / (np.linalg.norm(v) or 1)


L = np.stack([tfidf(d) for d in docs])
out = {"n_items": len(items), "n_library_texts": len(lib_text), "scripts": len(mods)}
out["baseline_words"] = acc([[s for s, _ in rank_scripts(tfidf(Counter(words(t["request"]))), L, lib_ids)] for t in items])["all"]

best, results = None, {}
for tag in ("sym", "qd"):
    lv, rq = unit(Z[f"lib_{tag}"]), unit(Z[f"req_{tag}"])
    for agg in ("max", "top2", "mean"):
        for dw in (1.0, 1.1):
            ranks = [[s for s, _ in rank_scripts(q, lv, lib_ids, agg, lib_kind == "desc", dw)] for q in rq]
            a = acc(ranks); key = f"{tag}/{agg}/desc{dw}"
            results[key] = a["all"]
            if best is None or a["all"]["top1"] > results[best[0]]["top1"]:
                best = (key, ranks, a)
out["routing"] = results
out["best"] = best[0]
out["best_breakdown"] = best[2]
out["request_embed_ms_median"] = {t: float(np.median(Z[f"req_ms_{t}"])) for t in ("sym", "qd")}

# confusions of the best setting
conf = Counter((t["scripts"][0], rk[0]) for t, rk in zip(items, best[1]) if rk[0] not in t["scripts"])
out["top_confusions"] = [f"{a} -> {b}: {n}" for (a, b), n in conf.most_common(15)]

# columns and end to end
tag = best[0].split("/")[0]
rq = unit(Z[f"req_{tag}"])
col_key = list(zip(Z["col_ds"], Z["col_name"]))
errs = open(HERE / "eval_errors.jsonl", "w")
for colset in ("colname", "colvals"):
    cv = unit(Z[f"{colset}_{tag}"])
    stats = Counter(); run_ms = []
    for t, rk, q in zip(items, best[1], rq):
        ds = t["dataset"]; df = dfs[ds]
        vecs = {c: cv[i] for i, (d, c) in enumerate(col_key) if d == ds}
        sid = rk[0]; meta = mods[sid].META
        params, _ = fill_params(meta, t["request"], q, df, vecs)
        pred = set(v for v in params.values() if isinstance(v, str) and v in df.columns)
        pred |= set(c for v in params.values() if isinstance(v, list) for c in v)
        gold = set(t["columns"])
        script_ok = sid in t["scripts"]
        stats["script_ok"] += script_ok
        if script_ok:
            stats["cols_exact_given_script"] += pred == gold
            stats["cols_recall_given_script"] += len(pred & gold) / len(gold) if gold else (not pred)
        gp, _ = fill_params(mods[t["scripts"][0]].META, t["request"], q, df, vecs)
        gpred = set(v for v in gp.values() if isinstance(v, str) and v in df.columns) | set(c for v in gp.values() if isinstance(v, list) for c in v)
        stats["cols_exact_gold_script"] += gpred == gold
        s = time.perf_counter()
        try:
            mods[sid].run(df, **params); ran = True; err = ""
        except Exception as e:  # noqa: BLE001
            ran = False; err = f"{type(e).__name__}: {e}"[:200]
        run_ms.append((time.perf_counter() - s) * 1e3)
        stats["ran"] += ran
        full = script_ok and pred == gold and ran
        stats["fully_right"] += full
        if colset == "colvals" and not full:
            errs.write(json.dumps({"id": t["id"], "request": t["request"], "gold": t["scripts"], "got": sid,
                                   "gold_cols": sorted(gold), "got_cols": sorted(pred), "params": params, "err": err},
                                  ensure_ascii=False, default=str) + "\n")
    n = len(items); k = max(1, stats["script_ok"])
    out[f"columns_{colset}"] = {"script_top1": round(stats["script_ok"] / n, 3),
                                "cols_exact_when_script_right": round(stats["cols_exact_given_script"] / k, 3),
                                "cols_recall_when_script_right": round(stats["cols_recall_given_script"] / k, 3),
                                "cols_exact_if_script_given": round(stats["cols_exact_gold_script"] / n, 3),
                                "ran_without_error": round(stats["ran"] / n, 3),
                                "fully_right": round(stats["fully_right"] / n, 3),
                                "script_run_ms_median_mac": round(float(np.median(run_ms)), 1)}
print(json.dumps(out, indent=1, ensure_ascii=False))
