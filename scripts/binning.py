"""Cut a numeric column into ranges (equal width or quantiles) and count each range."""
import math
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "binning",
    "title": "Group numbers into ranges",
    "description": "Cuts a number column into ranges, either of equal width or holding equal counts "
                   "(quantiles), and counts how many rows fall in each range, e.g. age bands.",
    "examples": [
        "put ages into 5 groups and count each",
        "how many orders fall in each revenue band",
        "split rainfall into ranges",
        "count students in score bands of equal size",
        "divide farm size into quartiles",
        "age brackets of the patients",
        "how many plots are in each yield range",
        "group the waiting times into 4 bins",
    ],
    "params": {
        "column": {"kind": "numeric", "required": True, "help": "number column to cut into ranges"},
        "bins": {"kind": "int", "required": False, "default": 5, "help": "how many ranges"},
        "method": {"kind": "choice", "required": False, "default": "equal_width",
                   "choices": ["equal_width", "quantile"],
                   "help": "ranges of equal width, or ranges holding about the same number of rows"},
    },
}


def _settings(params):
    spec, out = META["params"], {}
    extra = sorted(set(params) - set(spec))
    if extra:
        raise ValueError(f"Unknown setting: {', '.join(extra)}.")
    for k, p in spec.items():
        v = params.get(k)
        if v is None or str(v) == "":
            if p.get("required"):
                raise ValueError(f"Please choose the {p['help']} ('{k}').")
            v = p.get("default")
        elif p["kind"] == "int":
            try:
                v = int(str(v))
            except ValueError:
                raise ValueError(f"'{k}' must be a whole number, not '{v}'.")
        elif p["kind"] == "choice":
            v = {"equal": "equal_width", "width": "equal_width", "quantiles": "quantile",
                 "quartile": "quantile", "quartiles": "quantile"}.get(str(v).strip().lower(), str(v).strip().lower())
            if v not in p["choices"]:
                raise ValueError(f"'{k}' must be one of {', '.join(p['choices'])}.")
        out[k] = v
    return out


def _as_numeric(df, name):
    if name not in df.columns:
        raise ValueError(f"There is no column called '{name}'.")
    s = df[name]
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    conv = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0 or conv.notna().sum() < 0.9 * s.notna().sum():
        raise ValueError(f"'{name}' does not hold numbers, so it cannot be cut into ranges.")
    return conv


def run(df, **params):
    p = _settings(params)
    if not 2 <= p["bins"] <= 50:
        raise ValueError("'bins' must be between 2 and 50.")
    s = _as_numeric(df, p["column"])
    missing = int(s.isna().sum())
    x = s.dropna().to_numpy()
    if len(x) == 0:
        raise ValueError(f"'{p['column']}' has no values.")
    lo, hi = x.min(), x.max()
    if lo == hi:
        raise ValueError(f"Every value of '{p['column']}' is {lo:g}, so there is nothing to cut.")
    if p["method"] == "quantile":
        edges = np.unique(np.quantile(x, np.linspace(0, 1, p["bins"] + 1)))
    else:
        edges = np.linspace(lo, hi, p["bins"] + 1)
    k = len(edges) - 1
    # Bin i holds edges[i] <= x < edges[i+1]; the last bin also holds the maximum. The small
    # tolerance keeps a value that sits on an edge (25.27 vs 25.270000000000003) in the upper bin.
    tol = 1e-9 * (hi - lo)
    idx = np.clip(np.searchsorted(edges, x + tol, side="right") - 1, 0, k - 1)
    counts = np.bincount(idx, minlength=k)
    step = min(np.diff(edges))
    dec = max(0, min(6, 2 - math.floor(math.log10(step)))) if step > 0 else 2
    whole = bool(np.all(np.mod(x, 1) == 0))
    if whole and np.all(np.mod(edges, 1) == 0):
        dec = 0
    f = lambda v: f"{v:,.{dec}f}"
    labels = [f"{f(edges[i])} to under {f(edges[i + 1])}" for i in range(k - 1)]
    labels.append(f"{f(edges[-2])} to {f(edges[-1])}")
    table = pd.DataFrame({"from": edges[:-1].round(dec + 2), "to": edges[1:].round(dec + 2), "rows": counts,
                          "percent": (counts / len(x) * 100).round(1)}, index=labels)
    table["cumulative percent"] = (counts.cumsum() / len(x) * 100).round(1)
    table.index.name = f"{p['column']} range"

    top = int(counts.argmax())
    how = "ranges of equal width" if p["method"] == "equal_width" else \
        "ranges that each hold about the same number of rows"
    fv = (lambda v: f"{v:,.0f}") if whole else f
    sents = [f"The {len(x)} values of {p['column']} run from {fv(lo)} to {fv(hi)}"
             + (f" ({missing} blank cells left out)." if missing else ".")]
    sents.append(f"They were cut into {k} {how}.")
    if p["method"] == "quantile" and k < p["bins"]:
        sents.append(f"Only {k} ranges were possible because many values repeat.")
    sents.append(f"The fullest range is {labels[top]} with {counts[top]} rows ({counts[top] / len(x) * 100:.1f}%).")
    if p["method"] == "equal_width" and (counts == 0).any():
        sents.append(f"{int((counts == 0).sum())} range(s) are empty.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(k), counts, color="#3c66bf")
    ax.set_xticks(range(k), labels, rotation=40 if k > 4 else 0, ha="right" if k > 4 else "center",
                  fontsize=8)
    ax.set(xlabel=f"{p['column']} range", ylabel="rows", title=f"{p['column']} in {k} ranges")
    path = os.path.join(os.environ.get("EDA_OUT", "/tmp"), META["id"] + ".png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return {"text": " ".join(sents), "table": table, "figure": path}


def _cli():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help") or not all("=" in a for a in args[1:]):
        sys.exit(f"usage: python {META['id']}.py data.csv " + " ".join(f"{k}=..." for k in META["params"]))
    try:
        res = run(pd.read_csv(args[0]), **dict(a.split("=", 1) for a in args[1:]))
    except (ValueError, OSError) as e:
        sys.exit(f"Error: {e}")
    print(res["text"] + ("\n\n" + res["table"].to_string() if res["table"] is not None else "")
          + (f"\n\nChart: {res['figure']}" if res["figure"] else ""))


if __name__ == "__main__":
    _cli()
