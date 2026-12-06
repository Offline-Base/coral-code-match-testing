"""Correlations between all number columns, with the strongest pairs named in plain words."""
import math
import os
import re
import sys

import numpy as np
import pandas as pd

META = {
    "id": "correlation_matrix",
    "title": "Correlations between all numbers",
    "description": "Computes the correlation between every pair of number columns, shows them as a colour "
                   "grid and names the pairs that move together most strongly.",
    "examples": [
        "which numbers are related to each other",
        "correlation matrix of all the columns",
        "what goes up together in this data",
        "show me a heatmap of correlations",
        "which factors are most connected to the harvest",
        "find the strongest relationships between the measurements",
        "are any of the scores linked",
        "how do all the number columns relate to one another",
    ],
    "params": {
        "columns": {"kind": "numeric_list", "required": False, "default": [],
                    "help": "number columns to include (empty means all except ID columns)"},
        "method": {"kind": "choice", "choices": ["pearson", "spearman"], "required": False, "default": "pearson",
                   "help": "pearson for straight-line links, spearman for any steady rise or fall"},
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


def _strength(r):
    a = abs(r)
    return "no real" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.5 else "strong" if a < 0.7 else "very strong"


def run(df, **params):
    p = _settings(params)
    cols, method = p["columns"], p["method"]
    note = ""
    if not cols:
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        cols = [c for c in num if not re.search(r"(^|[^A-Za-z0-9])[iI][dD]$|[a-z](Id|ID)$", str(c))]  # id, customer_id, userId
        if len(cols) < len(num):
            note = f" (ID columns left out: {', '.join(c for c in num if c not in cols)})"
    data = pd.DataFrame({c: _numeric(df, c) for c in dict.fromkeys(cols)})
    flat = [c for c in data.columns if data[c].nunique() < 2]
    data = data.drop(columns=flat)
    if data.shape[1] < 2:
        raise ValueError("At least two number columns whose values vary are needed to compare.")
    if data.shape[1] > 30:
        raise ValueError(f"{data.shape[1]} columns is too many for one grid; pick at most 30.")
    names = list(data.columns)
    m = len(names)
    R = np.eye(m)
    N = np.zeros((m, m), int)
    for i in range(m):  # pairwise: each pair uses every row where both cells are filled
        for j in range(i + 1, m):
            pair = data[[names[i], names[j]]].dropna()
            if method == "spearman":
                pair = pair.rank()
            ok = len(pair) >= 10 and pair.iloc[:, 0].nunique() > 1 and pair.iloc[:, 1].nunique() > 1
            R[i, j] = R[j, i] = np.corrcoef(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1] if ok else np.nan
            N[i, j] = N[j, i] = len(pair)  # pairs with fewer than 10 shared rows stay blank
    table = pd.DataFrame(R, index=names, columns=names).round(2)
    pairs = sorted(((R[i, j], names[i], names[j], N[i, j]) for i in range(m) for j in range(i + 1, m)
                    if not np.isnan(R[i, j])), key=lambda t: -abs(t[0]))

    if not pairs:
        raise ValueError("No two of these columns have at least 10 rows filled in together, so nothing can be compared.")
    kind = "straight-line (Pearson)" if method == "pearson" else "rank (Spearman)"
    sents = [f"Compared {m} number columns{note} pairwise with {kind} correlation, from -1 to 1."]
    gaps = int(data.isna().any(axis=1).sum())
    strong = [t for t in pairs if abs(t[0]) >= 0.3][:2 if gaps and flat else 3]  # at most 6 sentences
    for r, a, b, n in strong:
        sents.append(f"'{a}' and '{b}': r = {r:.2f}, a {_strength(r)} {'positive' if r > 0 else 'negative'} link "
                     f"({'they rise together' if r > 0 else 'one rises as the other falls'}, {n:,} rows).")
    if not strong:
        sents.append(f"No pair is even moderately linked (all r between -0.3 and 0.3); "
                     f"the largest is '{pairs[0][1]}' and '{pairs[0][2]}' at r = {pairs[0][0]:.2f}.")
    sents.append(f"Values near 0 mean no {'straight-line' if method == 'pearson' else 'steady'} link, "
                 "and a correlation does not show that one causes the other.")
    if gaps or flat:
        sents.append((f"{gaps:,} rows had a blank in some column and were left out only for the pairs that need it."
                      if gaps else "") + (f" Columns with one value were skipped: {', '.join(flat)}." if flat else ""))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(2 + 0.6 * m, 1.5 + 0.5 * m))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(m), names, rotation=45, ha="right")
    ax.set_yticks(range(m), names)
    if m <= 12:
        for (i, j), v in np.ndenumerate(R):
            ax.text(j, i, "" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(f"Correlations ({method})")
    return {"text": " ".join(s.strip() for s in sents), "table": table, "figure": _save(fig)}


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
