"""Counts of two categorical columns against each other, optionally as percents."""
import os
import sys

import pandas as pd

META = {
    "id": "crosstab",
    "title": "Cross-table of two categories",
    "description": "Counts how often each pair of categories from two columns occurs together, "
                   "e.g. sales channel by region, optionally as row or column percents.",
    "examples": [
        "how many orders came through each channel in each region",
        "cross tab of gender and school",
        "count patients by district and diagnosis",
        "which crops do coop members grow compared to non members",
        "break down outcome by sex as percentages",
        "table of category against payment method",
        "how many boys and girls are in each grade",
        "share of each crop within every village",
    ],
    "params": {
        "rows": {"kind": "categorical", "required": True, "help": "categories shown down the side"},
        "columns": {"kind": "categorical", "required": True, "help": "categories shown across the top"},
        "percent": {"kind": "choice", "required": False, "default": "none",
                    "choices": ["none", "row", "column", "total"],
                    "help": "show counts, or percents of each row, column or the grand total"},
    },
}

MAX_CATS = 50


def _settings(params):
    spec, out = META["params"], {}
    extra = sorted(set(params) - set(spec))
    if extra:
        raise ValueError(f"Unknown setting: {', '.join(extra)}.")
    for k, p in spec.items():
        v = params.get(k)
        if v is None or v == "":
            if p.get("required"):
                raise ValueError(f"Please choose the {p['help']} ('{k}').")
            v = p.get("default")
        elif p["kind"] == "choice":
            v = str(v).strip().lower()
            if v not in p["choices"]:
                raise ValueError(f"'{k}' must be one of {', '.join(p['choices'])}.")
        out[k] = v
    return out


def _as_category(df, name):
    if name not in df.columns:
        raise ValueError(f"There is no column called '{name}'.")
    s = df[name]
    if pd.api.types.is_float_dtype(s):
        nn = s.dropna()
        if len(nn) and (nn == nn.round()).all():
            s = s.astype("Int64")
    n = s.nunique()
    if n > MAX_CATS:
        raise ValueError(f"'{name}' has {n} different values, too many to use as categories.")
    return s


def run(df, **params):
    p = _settings(params)
    if p["rows"] == p["columns"]:
        raise ValueError("Please pick two different columns.")
    a, b = _as_category(df, p["rows"]), _as_category(df, p["columns"])
    keep = a.notna() & b.notna()
    skipped = int((~keep).sum())
    if keep.sum() == 0:
        raise ValueError("No row has a value in both columns.")
    counts = pd.crosstab(a[keep], b[keep])
    n = int(counts.values.sum())

    def order(totals, k, numeric):  # biggest k categories; number codes (grade 1..8) stay in order
        kept = totals.sort_values(ascending=False).index[:k]
        return sorted(kept) if numeric else list(kept)
    rows_kept = order(counts.sum(axis=1), 29, pd.api.types.is_numeric_dtype(a))
    cols_kept = order(counts.sum(axis=0), 15, pd.api.types.is_numeric_dtype(b))
    trimmed = len(rows_kept) < counts.shape[0] or len(cols_kept) < counts.shape[1]
    mode = p["percent"]
    if mode == "row":
        table = counts.div(counts.sum(axis=1), axis=0).mul(100).loc[rows_kept, cols_kept].round(1)
        table["rows"] = counts.sum(axis=1).loc[rows_kept]
    elif mode == "column":
        table = counts.div(counts.sum(axis=0), axis=1).mul(100).loc[rows_kept, cols_kept].round(1)
    elif mode == "total":
        table = (counts / n * 100).loc[rows_kept, cols_kept].round(1)
    else:
        table = counts.loc[rows_kept, cols_kept].copy()
        table["Total"] = counts.sum(axis=1).loc[rows_kept]
        table.loc["Total"] = list(counts.sum(axis=0).loc[cols_kept]) + [n]

    stacked = counts.stack()
    (r_top, c_top), top = stacked.idxmax(), int(stacked.max())
    sents = [f"{n} rows counted" + (f" ({skipped} skipped because one of the two columns was blank)."
                                     if skipped else ".")]
    sents.append(f"The most common pair is {p['rows']} '{r_top}' with {p['columns']} '{c_top}': "
                 f"{top} rows ({top / n * 100:.1f}% of all).")
    big = counts[counts.sum(axis=1) >= 30]  # small groups give shaky shares
    if len(big) >= 2:
        share = big.div(big.sum(axis=1), axis=0) * 100
        col = (share.max() - share.min()).idxmax()
        hi, lo = share[col].idxmax(), share[col].idxmin()
        sents.append(f"The share of '{col}' varies most: from {share[col].max():.1f}% in '{hi}' "
                     f"to {share[col].min():.1f}% in '{lo}'.")
    if mode != "none":
        sents.append({"row": "Each row's percents add up to 100",
                      "column": "Each column's percents add up to 100",
                      "total": "All cells together add up to 100%"}[mode]
                     + (" when the categories left out of the table are counted too." if trimmed else "."))
    if trimmed:
        sents.append("Only the largest categories are shown in the table.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = counts.loc[rows_kept[:12], cols_kept[:12]]
    fig, ax = plt.subplots(figsize=(1.2 + 0.8 * grid.shape[1], 1.2 + 0.45 * grid.shape[0]))
    im = ax.imshow(grid.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(grid.shape[1]), [str(c) for c in grid.columns], rotation=45, ha="right")
    ax.set_yticks(range(grid.shape[0]), [str(r) for r in grid.index])
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if im.norm(v) > 0.6 else "black")  # colours run from min to max
    ax.set(xlabel=p["columns"], ylabel=p["rows"])
    ax.set_title(f"Counts: {p['rows']} by {p['columns']}")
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
