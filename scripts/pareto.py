"""pareto: categories sorted by a numeric total with cumulative percent, the 80/20 view."""
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "pareto",
    "title": "Pareto 80/20 view",
    "description": "Sorts categories from biggest to smallest total with a running percent, to see if a few of them make up most of the total.",
    "examples": [
        "do a few customers bring most of the revenue",
        "pareto chart of sales by product",
        "which villages make up 80 percent of the harvest",
        "is the 80/20 rule true for our products",
        "the few diagnoses that take up most of the waiting time",
        "rank the groups by total with a running percentage",
        "how many items account for most of the units sold",
        "cumulative share of the total, biggest first",
    ],
    "params": {
        "group": {"kind": "categorical", "required": True, "help": "column with the categories"},
        "value": {"kind": "numeric", "required": True, "help": "number column to add up per category"},
        "top": {"kind": "int", "required": False, "default": 20, "help": "categories to show in the table"},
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
    g = _col(df, group, "the categories")
    v = _col(df, value, "the number to add up")
    if g == v:
        raise ValueError("The category column and the number column must be different.")
    top = _int(top, "top", 1, 30)
    d = pd.DataFrame({"g": _cat(df, g), "v": _num(df, v)})
    dropped = int(d.isna().any(axis=1).sum())
    d = d.dropna()
    if d.empty:
        raise ValueError(f"No row has both a {g} and a {v} value.")
    sums = d.groupby("g", sort=False)["v"].sum().sort_values(ascending=False)
    total = float(sums.sum())
    if total <= 0:
        raise ValueError(f"The total of '{v}' is zero or negative, so a Pareto view does not apply.")
    k = len(sums)
    pct = sums.values / total * 100
    cum = np.cumsum(pct)
    table = pd.DataFrame({g: sums.index.astype(str), f"total {v}": _whole(sums.values),
                          "percent": pct.round(1), "cumulative %": cum.round(1)})
    n80 = int(np.argmax(cum >= 80 - 1e-9) + 1)
    text = [f"{_n(k, g)} {'shares' if k == 1 else 'share'} a total {v} of {_fmt(total)}; the biggest is {_lab(g, d['g'])(sums.index[0])} "
            f"with {pct[0]:.1f}%."]
    if k == 1:
        text.append("With only one value there is no 80/20 view to draw.")
    elif n80 == 1:
        text.append(f"That one alone makes {pct[0]:.1f}% of the total, more than 80%.")
    else:
        text.append(f"It takes the top {n80} of {k} ({n80 / k * 100:.0f}% of them) to reach 80% of the total; "
                    f"together they make {cum[n80 - 1]:.1f}%.")
    if k >= 5:
        if n80 / k <= 0.3:
            text.append("So a small group brings most of the total, close to the 80/20 pattern.")
        elif n80 / k >= 0.6:
            text.append("The total is spread fairly evenly, so there is no strong 80/20 pattern.")
    if (sums < 0).any():
        text.append(f"{int((sums < 0).sum())} values have a negative total, which pulls the running percent above 100 before it ends at 100.")
    if k > top:
        text.append(f"The table shows the top {top}.")
    if dropped:
        text.append(f"Left out {_rows(dropped)} with a missing {g} or {v}.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = table.head(min(top, 30))
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(show))
    ax.bar(x, show[f"total {v}"], color="#3c66bf")
    ax.set_xticks(x, show[g], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"total {v}")
    ax2 = ax.twinx()
    ax2.plot(x, show["cumulative %"], color="#10a37f", marker="o")
    ax2.axhline(80, color="#5d5d5d", linestyle="--", linewidth=1)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("cumulative %")
    ax.set_title(f"Pareto view of {v} by {g}")
    path = _save(fig, plt)
    return {"text": " ".join(text), "table": show, "figure": path}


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
