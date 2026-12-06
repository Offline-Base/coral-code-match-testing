"""summary_stats: count, mean, std, min, quartiles, max of numeric columns."""
import sys

import pandas as pd

META = {
    "id": "summary_stats",
    "title": "Summary statistics",
    "description": "Count, average, spread, smallest, quartiles and largest value of number columns.",
    "examples": [
        "give me the basic statistics for the numbers",
        "what are the average, minimum and maximum values",
        "summarize the numeric columns",
        "describe the numbers in this data",
        "what is the typical value and the range of each measurement",
        "show mean and standard deviation for everything",
        "how spread out are the amounts",
        "min max and average of price and quantity",
    ],
    "params": {
        "columns": {"kind": "numeric_list", "required": False, "default": [],
                    "help": "number columns to summarise; empty means all"},
    },
}


def _fmt(x):
    if pd.isna(x):
        return "n/a"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:,.2f}".rstrip("0").rstrip(".")


def _is_id(name):
    n = str(name).lower()
    return n == "id" or n.endswith("_id") or n.endswith(" id")


def as_number(df, col):
    """The column as numbers (NaN where empty or not a number), or ValueError if it is not a
    number column. Text columns count as numbers when 80% of filled cells read as one."""
    if col not in df.columns:
        raise ValueError(f"There is no column called '{col}'.")
    s = df[col]
    if pd.api.types.is_bool_dtype(s):
        raise ValueError(f"'{col}' holds yes/no values, not numbers.")
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    if pd.api.types.is_datetime64_any_dtype(s):
        raise ValueError(f"'{col}' holds dates, not numbers.")
    txt = s.astype("string").str.strip()
    conv = pd.to_numeric(txt.str.replace(",", "", regex=False), errors="coerce")
    filled = int((txt.notna() & txt.ne("")).sum())
    if filled and txt.str.match(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$").sum() >= 0.8 * filled:
        raise ValueError(f"'{col}' holds dates, not numbers.")
    if filled == 0 or conv.notna().sum() < 0.8 * filled:
        raise ValueError(f"'{col}' holds text, not numbers.")
    return conv.astype(float)


def run(df, columns=None, **extra):
    if extra:
        raise ValueError(f"Unknown setting: {', '.join(extra)}.")
    if len(df) == 0:
        raise ValueError("The table has no rows.")
    if isinstance(columns, str):
        columns = [c.strip() for c in columns.split(",") if c.strip()]
    skipped, empty = [], []
    if not columns:
        num = [c for c in df.columns
               if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        skipped = [c for c in num if _is_id(c)]
        empty = [c for c in num if c not in skipped and df[c].isna().all()]
        columns = [c for c in num if c not in skipped and c not in empty]
        if not columns:
            raise ValueError("The table has no number columns to summarise.")
    columns = list(dict.fromkeys(columns))
    data = {c: as_number(df, c) for c in columns}
    for c, s in data.items():
        if s.notna().sum() == 0:
            raise ValueError(f"'{c}' has no numbers in it.")
    rows = []
    for c, s in data.items():
        nn = s.dropna()
        q = nn.quantile([0.25, 0.5, 0.75])
        rows.append({"column": c, "count": len(nn), "missing": int(s.isna().sum()),
                     "mean": nn.mean(), "std": nn.std(ddof=1), "min": nn.min(),
                     "25%": q[0.25], "median": q[0.5], "75%": q[0.75], "max": nn.max()})
    table = pd.DataFrame(rows)
    for c in ["mean", "std", "min", "25%", "median", "75%", "max"]:
        table[c] = table[c].round(3)
    text = [f"Summary of {len(table)} number column{'s' if len(table) != 1 else ''} "
            f"over {len(df):,} rows."]
    for r in rows[:2]:
        text.append(f"{r['column']} averages {_fmt(r['mean'])} (middle value {_fmt(r['median'])}), "
                    f"ranging from {_fmt(r['min'])} to {_fmt(r['max'])}.")
    if len(rows) > 2:
        k = len(rows) - 2
        text.append(f"The other {k} {'is' if k == 1 else 'are'} in the table.")
    miss = [(r["column"], r["missing"]) for r in rows if r["missing"]]
    if miss:
        more = f" and {len(miss) - 4} more columns" if len(miss) > 4 else ""
        text.append("Empty or non-number cells were left out: " +
                    ", ".join(f"{m:,} in {c}" for c, m in miss[:4]) + more + ".")
    left = []
    if skipped:
        left.append(f"ID columns ({', '.join(map(str, skipped))})")
    if empty:
        left.append(f"empty columns ({', '.join(map(str, empty))})")
    if left:
        joined = " and ".join(left)
        text.append(f"{joined[0].upper()}{joined[1:]} were left out.")
    return {"text": " ".join(text[:6]), "table": table.head(30), "figure": None}


def _cli():
    if len(sys.argv) < 2:
        sys.exit(f"usage: python {META['id']}.py data.csv [key=value ...]")
    df = pd.read_csv(sys.argv[1])
    params = {}
    for arg in sys.argv[2:]:
        k, eq, v = arg.partition("=")
        spec = META["params"].get(k)
        if not eq or spec is None:
            sys.exit(f"unknown argument: {arg}")
        kind = spec["kind"]
        try:
            params[k] = (int(v) if kind == "int" else float(v) if kind == "float"
                         else [c.strip() for c in v.split(",") if c.strip()] if kind == "numeric_list" else v)
        except ValueError:
            sys.exit(f"error: {k} must be a{'n' if kind == 'int' else ''} {kind} value, not '{v}'.")
    try:
        out = run(df, **params)
    except ValueError as e:
        sys.exit(f"error: {e}")
    print(out["text"])
    if out["table"] is not None:
        print(out["table"].to_string(index=False))
    if out["figure"]:
        print(f"figure: {out['figure']}")


if __name__ == "__main__":
    _cli()
