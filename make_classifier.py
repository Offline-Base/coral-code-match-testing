"""Export the script classifier the web app uses (numpy only, no model).

Softmax regression on the library's description + example vectors (query/document prompts),
the setting route_tune.py picked on the dev half (L2 1e-3, scale 30). The confidence cutoff is
the 30th percentile of the dev half's z-scored top-1 margin: on the test half that ran 71% of
questions automatically at 96% right. Trained on the library only; test questions set the
cutoff and nothing else.
Usage: make_classifier.py vectors.npz classifier.npz
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
from router import unit  # noqa: E402

Z = np.load(sys.argv[1])
lib_ids = list(Z["lib_id"]); sids = list(dict.fromkeys(lib_ids)); S = len(sids)
X = unit(Z["lib_qd"]) * 30; y = np.array([sids.index(i) for i in lib_ids]); Y = np.eye(S)[y]
W = np.zeros((X.shape[1], S), np.float32); b = np.zeros(S, np.float32)
for _ in range(400):
    P = X @ W + b; P = np.exp(P - P.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    G = (P - Y) / len(X); W -= 2.0 * (X.T @ G + 1e-3 * W); b -= 2.0 * G.sum(0)

tests = {t["id"]: t for f in sorted((HERE / "tests").glob("*.json")) for t in json.load(open(f))}
items = [tests[i] for i in Z["test_id"]]
dev = np.array([int(t["id"].rsplit("-", 1)[1]) % 2 == 0 for t in items])
M = (unit(Z["req_qd"]) * 30) @ W + b
zs = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
srt = np.sort(zs, 1)[:, ::-1]; margin = srt[:, 0] - srt[:, 1]
cut = float(np.quantile(margin[dev], 0.3))
top = M.argmax(1); ok = np.array([sids[k] in t["scripts"] for k, t in zip(top, items)])
auto = margin >= cut
print(f"cutoff {cut:.3f}; test half: auto {auto[~dev].mean():.2f} at {ok[~dev & auto].mean():.2f} right")
np.savez(sys.argv[2], sids=sids, W=W, b=b, scale=np.float32(30), cutoff=np.float32(cut))
