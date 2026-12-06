"""A number column summed or averaged over two categorical columns."""
import os
import sys

import pandas as pd

META = {
    "id": "pivot_table",
    "title": "Pivot table",
    "description": "Sums or averages a number column for every pair of categories from two columns, "
                   "e.g. revenue by region and product, as a grid.",
    "examples": [
        "total revenue by region and product",
        "average maths score for each school and grade",
        "pivot yield by village and crop",
        "mean waiting time per district and diagnosis",
        "how much did each channel sell in each category",
        "average attendance of boys and girls in every school",
        "grid of harvest per season for each crop",
        "sum of units for every region split by sales channel",
    ],
    "params": {
        "rows": {"kind": "categorical", "required": True, "help": "categories shown down the side"},
        "columns": {"kind": "categorical", "required": True, "help": "categories shown across the top"},
        "value": {"kind": "numeric", "required": True, "help": "number column to summarise"},
        "agg": {"kind": "choice", "required": False, "default": "sum", "choices": ["sum", "mean"],
                "help": "add the values up or average them"},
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
            v = {"average": "mean", "total": "sum"}.get(str(v).strip().lower(), str(v).strip().lower())
            if v not in p["choices"]:
                raise ValueError(f"'{k}' must be one of {', '.join(p['choices'])}.")
        out[k] = v
    return out


def _column(df, name):
    if name not in df.columns:
        raise ValueError(f"There is no column called '{name}'.")
    return df[name]

def _as_category(df, name):
    s = _column(df, name)
    if pd.api.types.is_float_dtype(s):
        nn = s.dropna()
        if len(nn) and (nn == nn.round()).all():
            s = s.astype("Int64")
    n = s.nunique()
    if n > MAX_CATS:
        raise ValueError(f"'{name}' has {n} different values, too many to use as categories.")
    return s


def _as_numeric(df, name):
    s = _column(df, name)
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    conv = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0 or conv.notna().sum() < 0.9 * s.notna().sum():
        raise ValueError(f"'{name}' does not hold numbers, so it cannot be summed or averaged.")
    return conv


def _fmt(x):
    a = abs(x)
    return f"{x:,.0f}" if a >= 100 else f"{x:,.1f}" if a >= 10 else f"{x:,.2f}"


def run(df, **params):
    p = _settings(params)
    names = [p["rows"], p["columns"], p["value"]]
    if len(set(names)) < 3:
        raise ValueError("Please pick three different columns.")
    d = pd.DataFrame({"r": _as_category(df, p["rows"]), "c": _as_category(df, p["columns"]),
                      "v": _as_numeric(df, p["value"])})
    full = d.dropna()
    skipped = len(d) - len(full)
    if full.empty:
        raise ValueError("No row has values in all three columns.")
    agg = p["agg"]
    grid = full.pivot_table(index="r", columns="c", values="v", aggfunc=agg, observed=True)

    def order(key, k):  # biggest k categories; number codes (grade 1..8) stay in order
        kept = full.groupby(key, observed=True).size().sort_values(ascending=False).index[:k]
        return sorted(kept) if pd.api.types.is_numeric_dtype(full[key]) else list(kept)
    rows_kept, cols_kept = order("r", 29), order("c", 15)
    table = grid.loc[rows_kept, cols_kept].copy()
    table["All"] = full.groupby("r", observed=True)["v"].agg(agg).loc[rows_kept]
    table.loc["All"] = list(full.groupby("c", observed=True)["v"].agg(agg).loc[cols_kept]) + \
        [full["v"].agg(agg)]
    table = table.round(2)
    table.index.name, table.columns.name = p["rows"], p["columns"]

    word = "Total" if agg == "sum" else "Average"
    st = grid.stack()
    cnt = full.pivot_table(index="r", columns="c", values="v", aggfunc="size", observed=True).stack()
    small = 0
    if agg == "mean" and (cnt >= 10).any():  # an average of a handful of rows is not a finding
        ok = cnt.reindex(st.index) >= 10
        small = int((~ok & st.notna()).sum())
        st = st[ok]
    (r1, c1), (r0, c0) = st.idxmax(), st.idxmin()
    sents = [f"{word} {p['value']} for each {p['rows']} and {p['columns']}, from {len(full)} rows"
             + (f" ({skipped} skipped because a cell was blank)." if skipped else ".")]
    sents.append(f"The highest is {_fmt(st.max())} for '{r1}' with '{c1}', the lowest "
                 f"{_fmt(st.min())} for '{r0}' with '{c0}'.")
    if small:
        sents.append(f"{small} cell(s) with fewer than 10 rows were not ranked.")
    sents.append(f"Overall {word.lower()}: {_fmt(full['v'].agg(agg))}.")
    if grid.isna().values.any():
        sents.append("Empty cells mean no rows had that pair.")
    if len(rows_kept) < grid.shape[0] or len(cols_kept) < grid.shape[1]:
        sents.append("Only the largest categories are shown in the table.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = grid.loc[list(rows_kept)[:12], list(cols_kept)[:12]]
    fig, ax = plt.subplots(figsize=(1.6 + 0.9 * g.shape[1], 1.2 + 0.45 * g.shape[0]))
    im = ax.imshow(g.values.astype(float), cmap="Blues", aspect="auto")
    ax.set_xticks(range(g.shape[1]), [str(c) for c in g.columns], rotation=45, ha="right")
    ax.set_yticks(range(g.shape[0]), [str(r) for r in g.index])
    if g.size <= 80:
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                if pd.notna(g.values[i, j]):
                    ax.text(j, i, _fmt(g.values[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if im.norm(g.values[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax)
    ax.set(xlabel=p["columns"], ylabel=p["rows"], title=f"{word} {p['value']}")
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
