"""K-means segments (numpy only) on chosen number columns: size and average of each segment."""
import math
import os
import re
import sys

import numpy as np
import pandas as pd

META = {
    "id": "kmeans_segments",
    "title": "Find natural segments",
    "description": "Groups rows into k segments of similar records with k-means on chosen number columns, "
                   "then gives the size and the average of each segment, e.g. types of customers or farms.",
    "examples": [
        "split the customers into groups that behave alike",
        "cluster the farms into 3 types",
        "find natural segments of students",
        "group similar patients together",
        "k-means with 4 clusters on age and weight",
        "are there distinct kinds of orders in this data",
        "segment the plots by size, rainfall and harvest",
        "what types of pupils do we have based on their scores and attendance",
    ],
    "params": {
        "columns": {"kind": "numeric_list", "required": False, "default": [],
                    "help": "number columns to use (empty means all except ID columns)"},
        "k": {"kind": "int", "required": False, "default": 3, "help": "number of segments, 2 to 10"},
    },
}


def _settings(params):
    spec, out = META["params"], {}
    extra = sorted(set(params) - set(spec))
    if extra:
        raise ValueError(f"Unknown setting: {', '.join(extra)}.")
    for k, p in spec.items():
        v, kind = params.get(k), p["kind"]
        if v is None or (isinstance(v, str) and not v.strip()):
            if p.get("required"):
                raise ValueError(f"Please choose the {p['help']} ('{k}').")
            v = p.get("default")
        elif kind in ("int", "float"):
            f = pd.to_numeric(str(v).strip(), errors="coerce")
            if not math.isfinite(f) or (kind == "int" and f != int(f)):
                raise ValueError(f"'{k}' must be a {'whole ' if kind == 'int' else ''}number, not '{v}'.")
            v = int(f) if kind == "int" else float(f)
        elif kind == "numeric_list":
            v = [c.strip() for c in v.split(",") if c.strip()] if isinstance(v, str) else [str(c) for c in v]
        else:
            v = str(v).strip()
            if kind == "choice" and v.lower() not in p["choices"]:
                raise ValueError(f"'{k}' must be one of {', '.join(p['choices'])}.")
            v = v.lower() if kind == "choice" else v
        out[k] = v
    return out


def _numeric(df, col):
    if col not in df.columns:
        raise ValueError(f"There is no column called '{col}'.")
    s = df[col]
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        conv = pd.to_numeric(s, errors="coerce")
        if s.notna().sum() == 0 or conv.notna().sum() < 0.9 * s.notna().sum():
            raise ValueError(f"Column '{col}' does not hold numbers.")
        s = conv
    return s.astype(float)


def _g(v):
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"


def _kmeans(Z, k, rng, C=None, iters=100):
    """Lloyd's algorithm from C or a k-means++ start; returns labels, centres and within-segment sum of squares."""
    n = len(Z)
    if C is None:
        C = Z[[rng.integers(n)]]
        dmin = ((Z - C[0]) ** 2).sum(1)
    for _ in range(len(C), k):  # next centre drawn with probability proportional to squared distance
        c = Z[rng.choice(n, p=dmin / dmin.sum()) if dmin.sum() > 0 else rng.integers(n)]
        C, dmin = np.vstack([C, c]), np.minimum(dmin, ((Z - c) ** 2).sum(1))
    zz = (Z ** 2).sum(1)[:, None]
    for _ in range(iters):
        d2 = np.maximum(zz - 2 * Z @ C.T + (C ** 2).sum(1)[None], 0)
        lab = d2.argmin(1)
        new = np.array([Z[lab == j].mean(0) if (lab == j).any() else Z[d2.min(1).argmax()] for j in range(k)])
        if np.allclose(new, C):
            break
        C = new
    d2 = np.maximum(zz - 2 * Z @ C.T + (C ** 2).sum(1)[None], 0)
    lab = d2.argmin(1)
    return lab, C, float(d2[np.arange(n), lab].sum())


def run(df, **params):
    p = _settings(params)
    k, cols = p["k"], p["columns"]
    if not 2 <= k <= 10:
        raise ValueError("The number of segments k must be between 2 and 10.")
    note = ""
    if not cols:
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        cols = [c for c in num if not re.search(r"(^|[^A-Za-z0-9])[iI][dD]$|[a-z](Id|ID)$", str(c))]  # id, customer_id, userId
        if len(cols) < len(num):
            note = f" (ID columns left out: {', '.join(c for c in num if c not in cols)})"
    data = pd.DataFrame({c: _numeric(df, c) for c in dict.fromkeys(cols)})
    flat = [c for c in data.columns if data[c].nunique() < 2]
    data = data.drop(columns=flat)
    note += f" (skipped, only one value: {', '.join(flat)})" if flat else ""
    if data.shape[1] == 0:
        raise ValueError("No usable number columns: segments need at least one column whose values vary.")
    rows = data.dropna()
    dropped = len(data) - len(rows)
    if len(rows) < 5 * k:
        worst = data.isna().sum().idxmax()
        raise ValueError(f"Only {len(rows)} complete rows; at least {5 * k} are needed for {k} segments"
                         + (f" ('{worst}' is blank in {int(data[worst].isna().sum()):,} rows)." if dropped else "."))
    distinct = len(rows.drop_duplicates())
    if distinct < k:
        raise ValueError(f"The chosen columns have only {distinct} different combinations of values, "
                         f"so they cannot be split into {k} segments; pick a smaller k.")
    X = rows.to_numpy(dtype=float)
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / np.where(sd > 0, sd, 1.0)  # equal weight for every column
    rng = np.random.default_rng(0)
    S = Z[rng.choice(len(Z), 20000, replace=False)] if len(Z) > 20000 else Z  # restarts on a sample when big
    lab, C, wss = min((_kmeans(S, k, rng) for _ in range(5)), key=lambda r: r[2])
    if S is not Z:
        lab, C, wss = _kmeans(Z, k, rng, C=C)
    order = np.argsort(-np.bincount(lab, minlength=k), kind="stable")  # segment 1 is the largest
    lab, C = np.argsort(order)[lab] + 1, C[order]
    explained = 1 - wss / (Z ** 2).sum()

    sizes = np.bincount(lab, minlength=k + 1)[1:]
    table = rows.groupby(lab).mean().reindex(range(1, k + 1)).round(3)  # an empty segment stays as a blank row
    table.index.name = "segment"
    table.insert(0, "share_%", (sizes / len(rows) * 100).round(1))
    table.insert(0, "rows", sizes)
    sents = [f"Split {len(rows):,} rows into {k} segments using {', '.join(rows.columns)}{note}, "
             f"each column put on the same scale first."]
    shown = k if k <= 4 else 3
    for j in range(shown):
        top = [t for t in np.argsort(-np.abs(C[j]))[:2] if abs(C[j][t]) >= 0.25]
        traits = " and ".join(f"{'high' if C[j][t] > 0 else 'low'} {rows.columns[t]} (average "
                              f"{_g(table.iloc[j][rows.columns[t]])})" for t in top) or "close to average on everything"
        share = sizes[j] / len(rows) * 100
        sents.append(f"Segment {j + 1} ({sizes[j]:,} row{'s' if sizes[j] > 1 else ''}, "
                     f"{f'{share:.0f}%' if share >= 1 else 'under 1%'}): {traits}"
                     + (", probably a few unusual values." if share < 1 else "."))
    if k > shown:
        sents.append(f"Segments {shown + 1} {'and' if k == shown + 2 else 'to'} {k} are in the table.")
    sents.append(f"The segments capture {explained * 100:.0f}% of the variation"
                 + (f"; {dropped:,} rows with a blank were left out." if dropped else "."))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if Z.shape[1] >= 3:  # first two principal components of the scaled data
        w, V = np.linalg.eigh(Z.T @ Z)  # Z is centred, so these are the principal components
        w, V = w[::-1] / w.sum() * 100, V[:, ::-1]
        P, axes = Z @ V[:, :2], (f"pattern 1 ({w[0]:.0f}% of spread)", f"pattern 2 ({w[1]:.0f}% of spread)")
    elif Z.shape[1] == 2:
        P, axes = X, tuple(rows.columns)
    else:
        P, axes = np.column_stack([X[:, 0], np.random.default_rng(1).uniform(-1, 1, len(X))]), (rows.columns[0], "")
    pick = np.random.default_rng(2).permutation(len(P))[:3000]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for j in range(1, k + 1):
        m = pick[lab[pick] == j]
        ax.scatter(P[m, 0], P[m, 1], s=8, alpha=0.5, label=f"segment {j}", color=plt.cm.tab10(j - 1))
    ax.set(xlabel=axes[0], ylabel=axes[1], title=f"{k} segments")
    ax.legend(fontsize=8, markerscale=2)
    return {"text": " ".join(sents), "table": table, "figure": _save(fig)}


def _save(fig):
    import matplotlib.pyplot as plt
    path = os.path.join(os.environ.get("EDA_OUT", "/tmp"), META["id"] + ".png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def _cli(args):
    if not args or args[0] in ("-h", "--help") or any("=" not in a for a in args[1:]):
        sys.exit(f"usage: python {META['id']}.py data.csv " + " ".join(f"{k}=..." for k in META["params"]))
    try:
        res = run(pd.read_csv(args[0]), **dict(a.split("=", 1) for a in args[1:]))
    except (ValueError, OSError) as e:
        sys.exit(f"Error: {e}")
    print(res["text"])
    if res["table"] is not None:
        print("\n" + res["table"].to_string())
    if res["figure"]:
        print(f"\nChart: {res['figure']}")


if __name__ == "__main__":
    _cli(sys.argv[1:])
