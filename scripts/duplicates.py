"""duplicates: count of fully duplicated rows, show a few."""
import sys

import pandas as pd

META = {
    "id": "duplicates",
    "title": "Duplicate rows",
    "description": "Counts rows that are exact copies of another row and shows a few of them; "
                   "can also check one column for repeated values.",
    "examples": [
        "are there any duplicate rows",
        "find repeated entries in the data",
        "did anything get entered twice",
        "how many rows are exact copies",
        "check for double counting",
        "show me the duplicated records",
        "are any IDs repeated",
        "remove duplicates how many would go",
    ],
    "params": {
        "column": {"kind": "any", "required": False, "default": None,
                   "help": "check only this column for repeated values; empty means whole rows"},
        "show": {"kind": "int", "required": False, "default": 10, "help": "how many to list, at most 30"},
    },
}


def _whole_rows(df, show):
    n = len(df)
    extra = int(df.duplicated(keep="first").sum())
    if extra == 0:
        return f"No row is an exact copy of another; all {n:,} rows are different.", None
    groups = (df[df.duplicated(keep=False)].astype(object)
              .value_counts(dropna=False).reset_index(name="copies"))
    table = groups.head(show)
    text = (f"{extra:,} of {n:,} rows ({extra / n * 100:.1f}%) are exact copies of an earlier row. "
            f"They come from {len(groups):,} distinct row{'s' if len(groups) != 1 else ''} that "
            f"appear{'s' if len(groups) == 1 else ''} more than once. "
            f"Removing the extra copies would leave {n - extra:,} rows.")
    if len(groups) > show:
        text += f" The table shows the first {show}."
    return text, table


def _one_column(df, col, show):
    s = df[col]
    nn = s.dropna()
    counts = nn.value_counts()
    rep = counts[counts > 1]
    miss = int(s.isna().sum())
    note = f" {miss:,} empty cells were left out." if miss else ""
    if rep.empty:
        return f"Every value in {col} appears only once ({len(nn):,} values).{note}", None
    rows_in = int(rep.sum())
    table = rep.head(show).rename("times").reset_index()
    table.columns = [col, "times"]
    top = rep.index[0]
    if isinstance(top, float) and top.is_integer():
        top = int(top)
    text = (f"{len(rep):,} values in {col} appear more than once, covering {rows_in:,} of "
            f"{len(nn):,} rows. The most repeated is {top!s}, seen {int(rep.iloc[0]):,} times.{note}")
    if len(counts) <= 50 and rows_in == len(nn):
        text += f" Every value of {col} repeats, so it looks like a category rather than an ID."
    if len(rep) > show:
        text += f" The table shows the top {show}."
    return text, table


def run(df, column=None, show=10, **extra):
    if extra:
        raise ValueError(f"Unknown setting: {', '.join(extra)}.")
    try:
        show = int(show)
    except (TypeError, ValueError):
        raise ValueError("'show' must be a whole number.") from None
    if show < 1:
        raise ValueError("'show' must be 1 or more.")
    show = min(show, 30)
    if len(df) == 0:
        raise ValueError("The table has no rows.")
    if column in (None, ""):
        text, table = _whole_rows(df, show)
    else:
        if column not in df.columns:
            raise ValueError(f"There is no column called '{column}'.")
        text, table = _one_column(df, column, show)
    return {"text": text, "table": table, "figure": None}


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
