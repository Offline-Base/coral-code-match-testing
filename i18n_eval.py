"""Do translated examples help non-English questions? Replays the live ask() path (classifier +
nearest examples + gated BM25 keywords, top-6 evidence rerank) with and without the translated
examples, numpy only, on the board's stored vectors.

Nothing is tuned here: every setting (L2 1e-3, scale 30, fusion zcov w=0.8, rerank weight 2.0)
is the one already chosen on the dev half. The confidence cutoff is refit the same way as before
(0.3 quantile of the dev half's margin). The translations were written without opening tests/.
Variants:
  live        what the board runs now
  +lib        translations added to the classifier's training rows and the nearest-example pool
  +lib+kw     the same, and also to the keyword index
  near+kw     classifier left as it is (English rows only); translations in nearest examples and keywords
Usage: i18n_eval.py vectors.npz i18n_vectors.npz > i18n.json
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import keywords as K  # noqa: E402
from router import load_library, unit  # noqa: E402

Z, X = np.load(sys.argv[1]), np.load(sys.argv[2])
C = np.load(HERE / "classifier.npz")
SIDS = list(C["sids"]); S = len(SIDS)
mods = load_library(HERE / "scripts")
tests = {t["id"]: t for f in sorted((HERE / "tests").glob("*.json")) for t in json.load(open(f))}
items = [tests[i] for i in Z["test_id"]]; N = len(items)
dev = np.array([int(t["id"].rsplit("-", 1)[1]) % 2 == 0 for t in items]); te = ~dev
lang = np.array([t["lang"] for t in items]); nonen = lang != "en"
gold = np.array([[s in t["scripts"] for s in SIDS] for t in items])
FIT = np.load(HERE / "fit_cache.npy")  # evidence fit from hybrid_tune.py; it does not depend on the library
Q = unit(Z["req_qd"])


def train(Xl, yl, lam=1e-3, scale=30.0, epochs=400, lr=2.0):
    """make_classifier.py's softmax regression."""
    Xs = unit(Xl) * scale; Y = np.eye(S)[yl]
    W = np.zeros((Xs.shape[1], S), np.float32); b = np.zeros(S, np.float32)
    for _ in range(epochs):
        P = Xs @ W + b; P = np.exp(P - P.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(Xs); W -= lr * (Xs.T @ G + lam * W); b -= lr * G.sum(0)
    return W, b


def variant(use_lib, use_kw, retrain=True):
    ids = list(Z["lib_id"]); kinds = list(Z["lib_kind"]); V = Z["lib_qd"]
    if use_lib:
        ids += list(X["lib_id"]); kinds += list(X["lib_kind"]); V = np.vstack([V, X["lib_qd"]])
    ids = np.array(ids); desc = np.array(kinds) == "desc"
    W, b = (C["W"], C["b"]) if not (use_lib and retrain) else train(V, np.array([SIDS.index(i) for i in ids]))
    logits = (Q * 30.0) @ W + b
    sim = Q @ unit(V).T; sim = np.where(desc, sim * 1.1, sim)
    near = np.stack([np.sort(sim[:, ids == s], axis=1)[:, ::-1][:, :2].mean(1) for s in SIDS], 1)
    docs = K._docs_from(mods, SIDS)
    if use_kw:
        for sid, q in zip(X["lib_id"], X["lib_text"]):
            docs[str(sid)].append(str(q))
    kx = K.KeywordIndex(docs, SIDS, **K.CONFIG)
    pre = np.zeros((N, S))
    for i, t in enumerate(items):
        kw, cov = kx.scores(t["request"], with_coverage=True)
        pre[i] = K.fuse(logits[i], near[i], kw, coverage=cov)
    res, ok1, cut = score(pre)
    return res, ok1, (W, b, cut), pre


def score(pre):
    order = np.argsort(-pre, axis=1, kind="stable")[:, :6]
    sc = np.take_along_axis(pre, order, 1) + K.FIT_WEIGHT * np.take_along_axis(FIT, order, 1)
    r = np.argsort(-sc, axis=1, kind="stable")
    ranked, sc = np.take_along_axis(order, r, 1), np.take_along_axis(sc, r, 1)
    ok1 = gold[np.arange(N), ranked[:, 0]]; ok3 = gold[np.arange(N)[:, None], ranked[:, :3]].any(1)
    margin = sc[:, 0] - sc[:, 1]; cut = float(np.quantile(margin[dev], .3)); auto = margin >= cut
    pct = lambda a, m: round(100 * float(a[m].mean()), 1)
    res = {"top1_all": pct(ok1, np.ones(N, bool)), "top3_all": pct(ok3, np.ones(N, bool)),
           "top1_test": pct(ok1, te), "top3_test": pct(ok3, te),
           "top1_non_english": pct(ok1, nonen), "top3_non_english": pct(ok3, nonen),
           "top1_by_lang_all": {L: f"{int(ok1[lang == L].sum())}/{int((lang == L).sum())}" for L in ("en", "es", "fr", "pt", "sw", "hi")},
           "top1_by_lang_test": {L: f"{int(ok1[te & (lang == L)].sum())}/{int((te & (lang == L)).sum())}" for L in ("en", "es", "fr", "pt", "sw", "hi")},
           "top1_dev": pct(ok1, dev), "top3_dev": pct(ok3, dev),
           "cutoff": round(cut, 3), "auto_share_test": pct(auto, te), "auto_right_test": pct(ok1, te & auto)}
    return res, ok1, cut


out, oks, models, pres = {}, {}, {}, {}
for name, (ul, uk, rt) in {"live": (False, False, True), "+lib": (True, False, True), "+lib+kw": (True, True, True),
                           "near+kw": (True, True, False)}.items():
    out[name], oks[name], models[name], pres[name] = variant(ul, uk, rt)

# gated: use the translated library only when the question shares few words with the English
# library (keyword coverage under t); otherwise the live scores. t is chosen on dev only.
kx_en = K.KeywordIndex(K._docs_from(mods, SIDS), SIDS, **K.CONFIG)
cov_en = np.array([kx_en.scores(t["request"], with_coverage=True)[1] for t in items])
gate = {}
for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    use = cov_en < t
    pre = np.where(use[:, None], pres["+lib+kw"], pres["live"])
    r, ok1, cut = score(pre)
    r["threshold"] = t; r["share_using_translations_en"] = round(float(use[lang == "en"].mean()), 3)
    r["share_using_translations_non_en"] = round(float(use[nonen].mean()), 3)
    gate[t] = (r, ok1, cut)
tbest = max(gate, key=lambda t: (gate[t][0]["top1_dev"], gate[t][0]["top3_dev"], -t))
out["gated"], oks["gated"], gcut = gate[tbest]
out["gated_curve"] = {str(t): {k: gate[t][0][k] for k in ("top1_dev", "top1_test", "top1_all", "top1_non_english", "share_using_translations_en", "share_using_translations_non_en")} for t in gate}
models["gated"] = (*models["+lib+kw"][:2], gcut)
for name in ("+lib", "+lib+kw", "near+kw", "gated"):
    a, b = oks["live"], oks[name]
    out[name]["vs_live_all"] = {"fixed": int((~a & b).sum()), "broken": int((a & ~b).sum()),
                                "fixed_non_english": int((~a & b & nonen).sum()), "broken_non_english": int((a & ~b & nonen).sum()),
                                "broken_english": int((a & ~b & ~nonen).sum())}
out["n_translations"] = int(len(X["lib_id"]))
# the variant with the best dev top-1 (then dev top-3); test numbers play no part in the choice
best = max(("+lib", "+lib+kw", "near+kw", "gated"), key=lambda n: (out[n]["top1_dev"], out[n]["top3_dev"]))
out["chosen_on_dev"] = best
print(json.dumps(out, indent=1, ensure_ascii=False))
W, b, cut = models[best]
np.savez(HERE / "classifier_i18n.npz", sids=SIDS, W=W, b=b, scale=np.float32(30), cutoff=np.float32(cut),
         fit_weight=np.float32(K.FIT_WEIGHT))
