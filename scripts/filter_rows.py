"""filter_rows: rows where a column meets a condition, and how many there are."""
import re
import sys
import warnings

import numpy as np
import pandas as pd

META = {
    "id": "filter_rows",
    "title": "Rows that match",
    "description": "Finds the rows where one column meets a condition, such as revenue above 1000 or district equal to Kibera, and counts them.",
    "examples": [
        "show the orders over 1000",
        "which patients had a fever above 38",
        "list the students who scored below 40 in math",
        "how many visits were from Kibera",
        "find the farms that were not irrigated",
        "rows where the price is zero",
        "show everything after March 2024",
        "how many records have more than 50 units",
    ],
    "params": {
        "column": {"kind": "any", "required": True, "help": "column to test"},
        "op": {"kind": "choice", "required": True, "choices": [">", ">=", "<", "<=", "==", "!="],
               "help": "how to compare"},
        "value": {"kind": "str", "required": True, "help": "number, date or text to compare with"},
        "show": {"kind": "int", "required": False, "default": 20, "help": "matching rows to show (at most 30)"},
    },
}

OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal,
       "==": np.equal, "!=": np.not_equal}
ALIASES = {"=": "==", "<>": "!=", "=>": ">=", "=<": "<="}
DATE_RE = re.compile(r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})")


def _fmt(x):
    x = float(x)
    if x != 0 and abs(x) < 1:
        return f"{x:.3g}"
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e6 else f"{x:,.0f}"

def _rows(n):
    return f"{int(n):,} row" + ("" if int(n) == 1 else "s")

def _pct(p):
    p = float(p)
    return "under 0.1%" if 0 < p < 0.05 else f"{p:.1f}%"

def _col(df, name, label):
    key = "" if name is None else str(name).strip()
    if not key:
        raise ValueError(f"Please choose a column for {label}.")
    hits = [c for c in df.columns if c == name] or [c for c in df.columns if str(c).strip().lower() == key.lower()]
    if not hits:
        raise ValueError(f"There is no column called '{name}' in this table.")
    return hits[0]

def _int(v, name, lo, hi):
    try:
        n = int(float(v))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"'{name}' must be a whole number, not '{v}'.") from None
    if n < lo:
        raise ValueError(f"'{name}' must be at least {lo}.")
    return min(n, hi)

def _dates(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce")


def run(df, column=None, op=None, value=None, show=20):
    c = _col(df, column, "the condition")
    op = ALIASES.get(str(op).strip(), str(op).strip())
    if op not in OPS:
        raise ValueError(f"'op' must be one of > >= < <= == !=, not '{op}'.")
    if value is None or str(value).strip() == "":
        raise ValueError("Please give a value to compare with.")
    val = str(value).strip()
    show = _int(show, "show", 1, 30)
    s = df[c].reset_index(drop=True)
    missing = int(s.isna().sum())
    if missing == len(s):
        raise ValueError(f"'{c}' has no values to compare.")
    nn = s.dropna().astype(str).str.strip()
    as_num = pd.to_numeric(val.replace(",", ""), errors="coerce")
    how = "text"
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        if pd.isna(as_num):
            raise ValueError(f"'{c}' holds numbers, so the value must be a number, not '{val}'.")
        left, right, how = s.astype(float), float(as_num), "number"
    elif len(nn) and nn.str.match(DATE_RE).mean() >= 0.8 and _dates(nn).notna().mean() >= 0.8:
        right = _dates(pd.Series([val])).iloc[0]
        if pd.isna(right):
            raise ValueError(f"'{c}' holds dates, so the value must be a date such as {nn.iloc[0]}, not '{val}'.")
        left, how = _dates(s.astype("string")), "date"
        missing = int(left.isna().sum())
    elif len(nn) and pd.notna(as_num) and pd.to_numeric(nn.str.replace(",", ""), errors="coerce").notna().mean() >= 0.9:
        left = pd.to_numeric(s.astype("string").str.replace(",", "").str.strip(), errors="coerce")
        right, how = float(as_num), "number"
        missing = int(left.isna().sum())
    else:
        if op not in ("==", "!="):
            raise ValueError(f"'{op}' needs a column of numbers or dates, but '{c}' holds text; use == or != instead.")
        left, right = s.astype("string").str.strip(), val
    mask = pd.Series(OPS[op](left, right), index=s.index).fillna(False).astype(bool) & left.notna()
    m, n = int(mask.sum()), len(s)
    text = [f"{m:,} of {_rows(n)} ({_pct(m / n * 100) if m else '0%'}) {'has' if m == 1 else 'have'} {c} {op} {val}."]
    if how == "date":
        if str(right.date()) != val:
            text.append(f"{c} was read as dates, so {val} means {right.date()}.")
    if missing:
        text.append(f"Rows with no readable {c} value ({missing:,}) never count as a match.")
    if m == 0:
        if how == "text":
            common = ", ".join(nn.value_counts().index[:5])
            text.append(f"The most common values of {c} are: {common}. Text must match exactly, including capitals.")
        else:
            lo, hi = left.min(), left.max()
            if how == "date":
                lo, hi = lo.date(), hi.date()
            else:
                lo, hi = _fmt(lo), _fmt(hi)
            text.append(f"{c} goes from {lo} to {hi}.")
    pos = np.flatnonzero(mask.to_numpy())[:show]
    table = df.iloc[pos].copy()
    table.insert(0, "row", pos + 1)
    if m > show:
        text.append(f"The table shows the first {show} of them.")
    return {"text": " ".join(text), "table": table.reset_index(drop=True), "figure": None}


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
