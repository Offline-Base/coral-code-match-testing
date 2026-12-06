"""unique_counts: number of distinct values in every column."""
import re
import sys

import pandas as pd

META = {
    "id": "unique_counts",
    "title": "Distinct values per column",
    "description": "Counts how many different values each column has, to spot IDs, categories and constant columns.",
    "examples": [
        "how many different values does each column have",
        "count the unique values in every column",
        "which columns are categories and which are IDs",
        "how many distinct entries are there per field",
        "does any column have the same value everywhere",
        "how many different kinds of each thing are there",
        "number of unique items in each column",
        "which columns have only a few options",
    ],
    "params": {},
}


DATE_RE = re.compile(r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})")


def _is_id(name):
    n = str(name).lower()
    return n == "id" or n.endswith("_id") or n.endswith(" id")


def _note(s, nn):
    """Plain-words guess at what a column is, from its distinct values."""
    n, k = len(nn), int(nn.nunique())
    num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if n == 0:
        return "empty"
    if k == 1:
        return "same value everywhere"
    if pd.api.types.is_datetime64_any_dtype(s) or (
            not num and nn.astype(str).str.match(DATE_RE).mean() >= 0.8):
        return "dates"
    whole = num and bool((nn == nn.round()).all())
    if _is_id(s.name) and k > 20:
        return "ID column" if k == n else "ID column, some IDs repeat"
    if k == 2:
        return "two values"
    if k <= 20:
        return "few numbers (may be a category)" if num else "few values (a category)"
    if k >= 0.98 * n and (whole or not num):
        return "every value different (an ID?)" if k == n else "almost every value different (an ID?)"
    if num:
        return "many values (a measurement)"
    return "mostly different (free text?)" if k > 0.5 * n else "many values"


def run(df, **params):
    if params:
        raise ValueError(f"This check takes no settings, but got: {', '.join(params)}.")
    if df.shape[1] == 0:
        raise ValueError("The table has no columns.")
    n = len(df)
    rows = []
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        k = int(nn.nunique())
        rows.append({"column": c, "distinct": k,
                     "percent_distinct": round(k / len(nn) * 100, 2) if len(nn) else 0.0,
                     "missing": int(s.isna().sum()), "note": _note(s, nn)})
    table = pd.DataFrame(rows)
    cols = f"{df.shape[1]} column{'s' if df.shape[1] != 1 else ''}"
    text = [f"The {cols} over {n:,} rows {'has' if df.shape[1] == 1 else 'have'} between "
            f"{table['distinct'].min():,} and {table['distinct'].max():,} different values "
            "(empty cells not counted)."]
    ids = table.loc[table["note"].str.contains("ID"), "column"].tolist()
    const = table.loc[table["note"].str.startswith("same"), "column"].tolist()
    cats = table.loc[table["note"].str.startswith(("few", "two")), "column"].tolist()
    if ids:
        text.append(f"{', '.join(map(str, ids[:5]))} {'looks like an ID column' if len(ids) == 1 else 'look like ID columns'}.")
    if const:
        text.append(f"{', '.join(map(str, const[:5]))} {'has' if len(const) == 1 else 'have'} "
                    "the same value in every row, so "
                    f"{'it tells' if len(const) == 1 else 'they tell'} nothing apart.")
    if cats:
        text.append(f"{len(cats)} column{'s' if len(cats) != 1 else ''} with 20 or fewer values "
                    f"could be categories: {', '.join(map(str, cats[:8]))}.")
    if len(table) > 30:
        text.append(f"Only the first 30 of {len(table)} columns are listed.")
    return {"text": " ".join(text), "table": table.head(30), "figure": None}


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
