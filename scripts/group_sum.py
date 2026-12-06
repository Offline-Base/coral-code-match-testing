"""group_sum: total of a numeric column per category."""
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "group_sum",
    "title": "Total by group",
    "description": "Adds up a number column for each category, e.g. revenue per region or harvest per village.",
    "examples": [
        "total revenue by region",
        "how much did each product sell altogether",
        "sum of the harvest for every village",
        "total waiting time per district",
        "add up the units for each sales channel",
        "how many kilos of fertilizer did each crop get in total",
        "total amount per category",
        "what is the combined score for each school",
    ],
    "params": {
        "group": {"kind": "categorical", "required": True, "help": "column to group by"},
        "value": {"kind": "numeric", "required": True, "help": "column to add up"},
        "top": {"kind": "int", "required": False, "default": 20, "help": "rows to show"},
    },
}


def _fmt(x):
    x = float(x)
    if x != 0 and abs(x) < 1:
        return f"{x:.3g}"
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e6 else f"{x:,.0f}"

def _rows(n):
    return f"{int(n):,} row" + ("" if int(n) == 1 else "s")

def _whole(a):
    a = np.asarray(a, dtype=float).round(2)
    return a.astype("int64") if len(a) and np.all(a == np.round(a)) and np.all(np.abs(a) < 2**53) else a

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

def _num(df, col):
    s = df[col]
    if pd.api.types.is_bool_dtype(s):
        raise ValueError(f"'{col}' holds yes/no values, not numbers.")
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    conv = pd.to_numeric(s.astype("string").str.replace(",", "", regex=False).str.strip(), errors="coerce")
    if s.notna().sum() == 0 or conv.notna().sum() < 0.9 * s.notna().sum():
        raise ValueError(f"'{col}' holds text, not numbers; please choose a number column.")
    return conv.astype(float)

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

def run(df, group=None, value=None, top=20):
    g = _col(df, group, "the groups")
    v = _col(df, value, "the number to add up")
    if g == v:
        raise ValueError("The group column and the number column must be different.")
    top = _int(top, "top", 1, 30)
    d = pd.DataFrame({"g": _cat(df, g), "v": _num(df, v)})
    dropped = int(d.isna().any(axis=1).sum())
    d = d.dropna()
    if d.empty:
        raise ValueError(f"No row has both a {g} and a {v} value.")
    agg = d.groupby("g")["v"].agg(["sum", "count"])
    k = len(agg)
    ordered = pd.api.types.is_numeric_dtype(d["g"]) and k <= top
    agg = agg.sort_index() if ordered else agg.sort_values("sum", ascending=False)
    total = float(d["v"].sum())
    table = pd.DataFrame({g: agg.index.astype(str), f"total {v}": _whole(agg["sum"].values),
                          "rows": agg["count"].values.astype(int)})
    shown = table.head(top)
    hi, lo = agg["sum"].idxmax(), agg["sum"].idxmin()
    lab = _lab(g, d["g"])
    text = [f"The total {v} is {_fmt(total)} across {_n(k, g)}."]
    share = f" ({agg.loc[hi, 'sum'] / total * 100:.1f}% of the total)" if total > 0 else ""
    text.append(f"{lab(hi)} has the largest total, {_fmt(agg.loc[hi, 'sum'])}{share}.")
    if k > 1:
        text.append(f"{lab(lo)} has the smallest, {_fmt(agg.loc[lo, 'sum'])}.")
    if k > top:
        rest = float(agg["sum"].iloc[top:].sum())
        text.append(f"The table shows the {top} largest; the other {k - top} add up to {_fmt(rest)}.")
    if dropped:
        text.append(f"Left out {_rows(dropped)} with a missing {g} or {v}.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.3 * len(shown) + 1)))
    ax.barh(shown[g][::-1], shown[f"total {v}"][::-1], color="#3c66bf")
    ax.set_xlabel(f"total {v}")
    ax.set_ylabel(g)
    ax.set_title(f"Total {v} by {g}")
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
