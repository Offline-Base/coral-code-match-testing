"""value_counts: how often each category appears in one column, with a bar chart."""
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "value_counts",
    "title": "Count of each category",
    "description": "Counts how many rows have each value of one category column, with percents and a bar chart.",
    "examples": [
        "how many of each type are there",
        "count the rows for every region",
        "which diagnosis comes up most often",
        "how many students are boys and how many are girls",
        "frequency of each crop",
        "break down the orders by payment channel",
        "what are the most common values in this column",
        "how many visits per district",
    ],
    "params": {
        "column": {"kind": "categorical", "required": True, "help": "column whose values are counted"},
        "top": {"kind": "int", "required": False, "default": 20, "help": "most common values to show"},
    },
}


def _rows(n):
    return f"{int(n):,} row" + ("" if int(n) == 1 else "s")

def _pct(p):
    p = float(p)
    return "under 0.1%" if 0 < p < 0.05 else f"{p:.1f}%"

def _n(k, word):
    return f"{k:,} {word} value" + ("" if k == 1 else "s")

def _col(df, name, label):
    key = "" if name is None else str(name).strip()
    if not key:
        raise ValueError(f"Please choose a column for {label}.")
    hits = [c for c in df.columns if c == name] or [c for c in df.columns if str(c).strip().lower() == key.lower()]
    if not hits:
        raise ValueError(f"There is no column called '{name}' in this table.")
    return hits[0]

def _cat(df, col):
    s = df[col]
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        v, low = s.dropna(), str(col).strip().lower()
        idlike = low in ("id", "code", "no", "number") or str(col).endswith("Id") or \
            low.endswith(("_id", " id", "-id", "_code", " code", "_no", "_number", " number"))
        if v.nunique() > 50 and not idlike:
            raise ValueError(f"'{col}' is a measurement with {v.nunique():,} different values, not a category; "
                             "please choose a column such as a name, place or type.")
        if len(v) and np.all(np.isclose(v, np.round(v))):
            s = s.round().astype("Int64")
    return s

def _lab(g, s):
    if pd.api.types.is_numeric_dtype(s):
        return lambda x: f"{g} {x}"
    low = set(s.dropna().astype(str).str.strip().str.lower())
    return (lambda x: f"{g} = {x}") if low and low <= {"yes", "no", "true", "false", "y", "n"} else str

def _int(v, name, lo, hi):
    try:
        n = int(float(v))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"'{name}' must be a whole number, not '{v}'.") from None
    if n < lo:
        raise ValueError(f"'{name}' must be at least {lo}.")
    return min(n, hi)

def _save(fig, plt):
    os.makedirs(out := os.environ.get("EDA_OUT", "/tmp"), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path := os.path.join(out, f"{META['id']}.png"), dpi=80)
    plt.close(fig)
    return path

def run(df, column=None, top=20):
    col = _col(df, column, "the values to count")
    top = _int(top, "top", 1, 29)
    s = _cat(df, col)
    missing = int(s.isna().sum())
    s = s.dropna()
    if s.empty:
        raise ValueError(f"'{col}' has no values to count.")
    counts = s.value_counts()
    n, k = int(counts.sum()), len(counts)
    pct = counts / n * 100
    table = pd.DataFrame({col: counts.index.astype(str), "count": counts.values,
                          "percent": pct.round(1).values})
    shown = table.head(top)
    if k > top:
        rest = table.iloc[top:]
        other = pd.DataFrame({col: [f"All others ({k - top} values)"], "count": [int(rest["count"].sum())],
                              "percent": [round(float(rest["count"].sum()) / n * 100, 1)]})
        shown = pd.concat([shown, other], ignore_index=True)
    lab = _lab(col, s)
    first = table.iloc[0]
    text = [f"'{col}' has {k:,} different value{'' if k == 1 else 's'} across {_rows(n)}."]
    text.append(f"The most common is {lab(counts.index[0])} with {_rows(first['count'])} ({_pct(counts.iloc[0] / n * 100)}).")
    if k > 1:
        last = table.iloc[-1]
        text.append(f"The least common is {lab(counts.index[-1])} with {_rows(last['count'])} ({_pct(counts.iloc[-1] / n * 100)}).")
    if k > top:
        text.append(f"The table shows the {top} most common; the rest are grouped as 'All others'.")
    if missing:
        text.append(f"Left out {_rows(missing)} with no value; percents are of the {_rows(n)} that have one.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.3 * len(shown) + 1)))
    ax.barh(shown[col][::-1], shown["count"][::-1], color="#3c66bf")
    ax.set_xlabel("rows")
    ax.set_title(f"Count of each {col}")
    path = _save(fig, plt)
    return {"text": " ".join(text), "table": shown, "figure": path}


def _cli():
    if len(sys.argv) < 2:
        sys.exit(f"usage: python {META['id']}.py data.csv [key=value ...]")
    bad = [a for a in sys.argv[2:] if a.partition("=")[0] not in META["params"] or "=" not in a]
    if bad:
        sys.exit(f"unknown argument: {bad[0]}")
    try:
        out = run(pd.read_csv(sys.argv[1]), **dict(a.split("=", 1) for a in sys.argv[2:]))
    except ValueError as e:
        sys.exit(f"error: {e}")
    print(out["text"])
    if out["table"] is not None:
        print(out["table"].to_string(index=False))
    if out["figure"]:
        print(f"figure: {out['figure']}")


if __name__ == "__main__":
    _cli()
