"""Can cheap tricks beat plain nearest-example routing? Tuned on a dev half, scored on a test half.

Uses the board's vectors (numpy only, no model). The 320 requests are split in two by item
number (even = dev, odd = test), so writers and languages fall in both halves.
  A  embedding only: prompt pair x aggregation x description weight, best on dev
  B  hybrid: A's score + alpha x word-overlap (tf-idf) score, alpha chosen on dev
  C  softmax regression trained on the library texts' vectors (description + 8 examples per
     script), L2 strength chosen on dev
  D  confidence: run the top script only when the margin over the second is above a cutoff,
     otherwise show the top three; accuracy and share auto-run at cutoffs chosen on dev
Usage: route_tune.py vectors.npz > tune.json
"""
import json, math, sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
from router import rank_scripts, unit, words  # noqa: E402

Z = np.load(sys.argv[1])
tests = {t["id"]: t for f in sorted((HERE / "tests").glob("*.json")) for t in json.load(open(f))}
items = [tests[i] for i in Z["test_id"]]
dev = np.array([int(t["id"].rsplit("-", 1)[1]) % 2 == 0 for t in items])
lib_ids, kind, text = list(Z["lib_id"]), Z["lib_kind"], list(Z["lib_text"])
sids = list(dict.fromkeys(lib_ids)); S = len(sids)


def score_matrix(q, lv, agg, dw):
    """[n_requests, n_scripts] aggregated cosine scores."""
    s = q @ lv.T
    s = np.where(kind == "desc", s * dw, s)
    out = np.zeros((len(q), S), np.float32)
    ids = np.array(lib_ids)
    for j, sid in enumerate(sids):
        v = np.sort(s[:, ids == sid], axis=1)[:, ::-1]
        out[:, j] = v[:, 0] if agg == "max" else v[:, :2].mean(1) if agg == "top2" else v.mean(1)
    return out


def acc(M, mask):
    order = np.argsort(-M, axis=1)
    ok1 = [sids[o[0]] in t["scripts"] for o, t in zip(order, items)]
    ok3 = [any(sids[x] in t["scripts"] for x in o[:3]) for o, t in zip(order, items)]
    m = np.array(mask)
    return round(float(np.mean(np.array(ok1)[m])), 3), round(float(np.mean(np.array(ok3)[m])), 3)


# tf-idf word overlap scores
docs = [Counter(words(t)) for t in text]
dfc = Counter(w for d in docs for w in d); idf = {w: math.log(len(docs) / c) + 1 for w, c in dfc.items()}
vocab = {w: i for i, w in enumerate(idf)}


def tfidf(c):
    v = np.zeros(len(vocab), np.float32)
    for w, n in c.items():
        if w in vocab:
            v[vocab[w]] = n * idf[w]
    return v / (np.linalg.norm(v) or 1)


Lw = np.stack([tfidf(d) for d in docs]); Qw = np.stack([tfidf(Counter(words(t["request"]))) for t in items])
W = score_matrix(Qw, Lw, "top2", 1.0)
out = {"n_dev": int(dev.sum()), "n_test": int((~dev).sum()), "words_only": {"dev": acc(W, dev), "test": acc(W, ~dev)}}

# A
best = None
for tag in ("sym", "qd"):
    for agg in ("max", "top2", "mean"):
        for dw in (1.0, 1.05, 1.1):
            M = score_matrix(unit(Z[f"req_{tag}"]), unit(Z[f"lib_{tag}"]), agg, dw)
            d = acc(M, dev)
            if best is None or d > best[0]:
                best = (d, (tag, agg, dw), M)
EA = best[2]
out["A_embedding"] = {"setting": best[1], "dev": best[0], "test": acc(EA, ~dev)}

# B
bestb = None
for a in (0, .05, .1, .15, .2, .3, .4, .5):
    M = EA + a * W; d = acc(M, dev)
    if bestb is None or d > bestb[0]:
        bestb = (d, a, M)
out["B_hybrid"] = {"alpha": bestb[1], "dev": bestb[0], "test": acc(bestb[2], ~dev)}

# C softmax regression on library vectors
tag = best[1][0]
X = unit(Z[f"lib_{tag}"]); y = np.array([sids.index(i) for i in lib_ids]); Q = unit(Z[f"req_{tag}"])


def train(X, y, lam, epochs=400, lr=2.0):
    Wt = np.zeros((X.shape[1], S), np.float32); b = np.zeros(S, np.float32); Y = np.eye(S)[y]
    for _ in range(epochs):
        P = X @ Wt + b; P = np.exp(P - P.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(X)
        Wt -= lr * (X.T @ G + lam * Wt); b -= lr * G.sum(0)
    return Wt, b


bestc = None
for lam in (1e-4, 1e-3, 3e-3, 1e-2):
    for temp in (10, 30):
        Wt, b = train(X * temp, y, lam)
        M = (Q * temp) @ Wt + b; d = acc(M, dev)
        if bestc is None or d > bestc[0]:
            bestc = (d, (lam, temp), M)
out["C_softmax"] = {"setting": bestc[1], "dev": bestc[0], "test": acc(bestc[2], ~dev)}

# combine best of A/B/C on dev for the confidence curve
final = max([("A", best[0], EA), ("B", bestb[0], bestb[2]), ("C", bestc[0], bestc[2])], key=lambda t: t[1])
M = final[2]
srt = np.sort(M, axis=1)[:, ::-1]
z = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
margin = np.sort(z, axis=1)[:, ::-1]; margin = margin[:, 0] - margin[:, 1]
order = np.argsort(-M, axis=1)
ok1 = np.array([sids[o[0]] in t["scripts"] for o, t in zip(order, items)])
ok3 = np.array([any(sids[x] in t["scripts"] for x in o[:3]) for o, t in zip(order, items)])
curve = []
for q_ in (0, .2, .3, .4, .5, .6):
    cut = float(np.quantile(margin[dev], q_))
    auto = margin >= cut
    te = ~dev
    curve.append({"cutoff_from_dev_quantile": q_, "auto_run_share_test": round(float(auto[te].mean()), 3),
                  "auto_run_correct_test": round(float(ok1[te & auto].mean()), 3),
                  "picker_has_right_one_test": round(float(ok3[te & ~auto].mean()), 3) if (te & ~auto).any() else None,
                  "overall_right_test": round(float(np.where(auto, ok1, ok3)[te].mean()), 3)})
out["final_method"] = final[0]
out["D_confidence_curve"] = curve
print(json.dumps(out, indent=1))
