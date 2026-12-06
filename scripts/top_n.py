"""top_n: the N rows with the highest (or lowest) value of a numeric column."""
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "top_n",
    "title": "Top or bottom rows",
    "description": "Lists the rows with the highest or lowest values of one number column, e.g. the 10 biggest orders.",
    "examples": [
        "show me the 10 biggest orders",
        "which patients waited the longest",
        "the five farms with the lowest harvest",
        "top 20 students by math score",
        "what are the largest sales in the file",
        "bottom 10 by attendance",
        "list the highest values of this column",
        "which plots got the most rain",
    ],
    "params": {
        "column": {"kind": "numeric", "required": True, "help": "number column to rank by"},
        "n": {"kind": "int", "required": False, "default": 10, "help": "how many rows to show (at most 30)"},
        "order": {"kind": "choice", "required": False, "default": "highest", "choices": ["highest", "lowest"],
                  "help": "highest or lowest values first"},
    },
}


def _fmt(x):
    x = float(x)
    if x != 0 and abs(x) < 1:
        return f"{x:.3g}"
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e6 else f"{x:,.0f}"

def _rows(n):
    return f"{int(n):,} row" + ("" if int(n) == 1 else "s")

def _col(df, name, label):
    key = "" if name is None else str(name).strip()
    if not key:
        raise ValueError(f"Please choose a column for {label}.")
    hits = [c for c in df.columns if c == name] or [c for c in df.columns if str(c).strip().lower() == key.lower()]
    if not hits:
        raise ValueError(f"There is no column called '{name}' in this table.")
    return hits[0]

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

def run(df, column=None, n=10, order="highest"):
    c = _col(df, column, "the number to rank by")
    asked = _int(n, "n", 1, 10**9)
    n = min(asked, 30)
    order = str(order).strip().lower()
    order = {"top": "highest", "largest": "highest", "biggest": "highest", "most": "highest", "high": "highest",
             "bottom": "lowest", "smallest": "lowest", "least": "lowest", "low": "lowest"}.get(order, order)
    if order not in ("highest", "lowest"):
        raise ValueError(f"'order' must be highest or lowest, not '{order}'.")
    vals = _num(df, c).reset_index(drop=True)
    missing = int(vals.isna().sum())
    ok = vals.dropna()
    if ok.empty:
        raise ValueError(f"'{c}' has no numbers to rank.")
    ranked = ok.sort_values(ascending=(order == "lowest"), kind="stable")
    pick = ranked.head(n)
    pos = pick.index.to_numpy()
    table = df.iloc[pos].copy()
    table.insert(0, "row", pos + 1)
    if not pd.api.types.is_numeric_dtype(df[c]):
        table[c] = pick.values
    n = len(pick)
    word = "highest" if order == "highest" else "lowest"
    if pick.iloc[0] == pick.iloc[-1]:
        text = [f"The {n} {word} values of {c} are all {_fmt(pick.iloc[0])}."]
    else:
        text = [f"The {n} {word} values of {c} go from {_fmt(pick.iloc[0])} to {_fmt(pick.iloc[-1])}."]
    if asked > n and len(ok) > n:
        text.append(f"At most 30 rows are shown, so {n} rather than {asked}.")
    text.append(f"For comparison, the middle (median) value of {c} is {_fmt(ok.median())} over {_rows(len(ok))}.")
    cut = pick.iloc[-1]
    tied = int((ok == cut).sum() - (pick == cut).sum())
    if tied > 0:
        more = "1 more row has" if tied == 1 else f"{tied:,} more rows have"
        text.append(f"{more} the same value as the last one shown ({_fmt(cut)}) but did not fit.")
    if missing:
        text.append(f"Left out {_rows(missing)} with no {c} value.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.3 * n + 1)))
    labels = [f"row {r}" for r in table["row"]]
    ax.barh(labels[::-1], pick.values[::-1], color="#3c66bf")
    ax.set_xlabel(c)
    ax.set_title(f"{n} {word} values of {c}")
    path = _save(fig, plt)
    return {"text": " ".join(text), "table": table.reset_index(drop=True), "figure": path}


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
