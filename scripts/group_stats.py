"""group_stats: count, mean, median, min and max of a numeric column per category."""
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "group_stats",
    "title": "Statistics by group",
    "description": "For each category gives the count, average, middle value (median), smallest and largest of a number column.",
    "examples": [
        "summary of revenue for each region",
        "min, max and average waiting time per district",
        "describe the scores school by school",
        "how does yield vary within each crop",
        "median and average order value by channel",
        "smallest and biggest field size in every village",
        "statistics of weight by sex",
        "break down this number by group with the median and range",
    ],
    "params": {
        "group": {"kind": "categorical", "required": True, "help": "column to group by"},
        "value": {"kind": "numeric", "required": True, "help": "column to describe"},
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
    v = _col(df, value, "the number to describe")
    if g == v:
        raise ValueError("The group column and the number column must be different.")
    top = _int(top, "top", 1, 30)
    d = pd.DataFrame({"g": _cat(df, g), "v": _num(df, v)})
    dropped = int(d.isna().any(axis=1).sum())
    d = d.dropna()
    if d.empty:
        raise ValueError(f"No row has both a {g} and a {v} value.")
    agg = d.groupby("g")["v"].agg(["count", "mean", "median", "min", "max"])
    k = len(agg)
    if not (pd.api.types.is_numeric_dtype(d["g"]) and k <= top):
        keep = agg.sort_values("count", ascending=False, kind="stable").index[:top]
        agg = pd.concat([agg.loc[keep].sort_values("median", ascending=False), agg.drop(keep)])
    lab = _lab(g, d["g"])
    table = agg.round(2).reset_index().rename(columns={"g": g, "count": "rows", "mean": "average"})
    table = table.astype({g: str, "rows": int})
    shown = table.head(top)
    hi, lo = agg["median"].idxmax(), agg["median"].idxmin()
    text = [f"{v} was described for {_n(k, g)} using {_rows(len(d))}; "
            f"overall the median is {_fmt(d['v'].median())} and the average {_fmt(d['v'].mean())}."]
    if k > 1 and agg.loc[hi, "median"] == agg.loc[lo, "median"]:
        text.append(f"Every group has the same median, {_fmt(agg.loc[hi, 'median'])}.")
    elif k > 1:
        def who(x, col):
            ties = int((agg[col] == agg.loc[x, col]).sum()) - 1
            return lab(x) + (f" (tied with {ties} other{'' if ties == 1 else 's'})" if ties else "")
        text.append(f"{who(hi, 'median')} has the highest middle value (median {_fmt(agg.loc[hi, 'median'])}) and "
                    f"{who(lo, 'median')} the lowest (median {_fmt(agg.loc[lo, 'median'])}).")
    wide = (agg["max"] - agg["min"]).idxmax()
    where = f"The widest range is in {lab(wide)}," if k > 1 else f"In {lab(wide)} it goes"
    text.append(f"{where} from {_fmt(agg.loc[wide, 'min'])} to {_fmt(agg.loc[wide, 'max'])}.")
    gap = agg["mean"] - agg["median"]
    pulled = (gap.abs() > 0.2 * agg["median"].abs()) & (agg["median"] != 0) & (agg["count"] >= 5)
    if pulled.any():
        x = gap[pulled].abs().idxmax()
        word = "its largest values pull it up" if gap[x] > 0 else "its smallest values pull it down"
        text.append(f"In {lab(x)} the average ({_fmt(agg.loc[x, 'mean'])}) is far from the median, "
                    f"so {word}; the median is the safer guide there.")
    if k > top:
        text.append(f"The table shows the {top} groups with the most rows, out of {k}.")
    if dropped:
        text.append(f"Left out {_rows(dropped)} with a missing {g} or {v}.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = agg.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.35 * len(s) + 1)))
    y = np.arange(len(s))
    q = d.groupby("g")["v"].quantile([0.25, 0.75]).unstack().reindex(s.index)
    ax.hlines(y, s["min"], s["max"], color="#b6c8ee", linewidth=1, label="min to max")
    ax.hlines(y, q[0.25], q[0.75], color="#b6c8ee", linewidth=7, label="middle half")
    ax.plot(s["median"], y, "o", color="#3c66bf", label="median")
    ax.plot(s["mean"], y, "x", color="#10a37f", label="average")
    ax.set_yticks(y, [str(i) for i in s.index], fontsize=8)
    log = (d["v"] > 0).all() and d["v"].max() > 20 * d["v"].median()
    ax.set_xscale("log" if log else "linear")
    ax.set_xlabel(v + (" (log scale)" if log else ""))
    ax.set_ylabel(g)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title(f"{v} by {g}")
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
