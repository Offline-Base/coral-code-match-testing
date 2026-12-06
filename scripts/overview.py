"""overview: rows, columns, each column's type and an example value."""
import re
import sys
import warnings

import pandas as pd

META = {
    "id": "overview",
    "title": "Overview of the table",
    "description": "Says how many rows and columns the file has, what kind of data each column holds, and shows an example value.",
    "examples": [
        "what is in this file",
        "give me a quick overview of the data",
        "how many rows and columns are there",
        "what columns does this spreadsheet have",
        "describe the dataset to me",
        "what kind of information is in each column",
        "how big is this table",
        "show me the structure of the data",
    ],
    "params": {},
}

DATE_RE = re.compile(r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})")


def _fmt(x):
    return f"{int(x):,}"


def _plural(k, word):
    return f"{k:,} {word}{'' if k == 1 else 's'}"


def _example(v):
    if isinstance(v, pd.Timestamp) and v == v.normalize():
        return f"{v:%Y-%m-%d}"
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)[:40]


def _is_id(name):
    n = str(name).lower()
    return n == "id" or n.endswith("_id") or n.endswith(" id")


def blank(s):
    """Missing cells, counting text cells that hold only spaces as missing too."""
    m = s.isna()
    if not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)):
        m = m | s.astype("string").str.strip().eq("").fillna(False).astype(bool)
    return m


def text_numbers(txt):
    """Text cells read as numbers (thousands commas and spaces removed); NaN where not a number."""
    return pd.to_numeric(txt.str.strip().str.replace(",", "", regex=False), errors="coerce")


def column_kind(s):
    """Plain-words type of one column."""
    nn = s[~blank(s)]
    if len(nn) == 0:
        return "empty"
    if pd.api.types.is_bool_dtype(s):
        return "yes/no"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    if pd.api.types.is_numeric_dtype(s):
        k = nn.nunique()
        whole = bool((nn == nn.round()).all())
        if whole and 1 < k <= 12:
            return f"whole number, {k} levels (may be a category)"
        if _is_id(s.name):
            return "ID number"
        return "whole number" if whole else "number"
    txt = nn.astype(str)
    if txt.str.match(DATE_RE).mean() >= 0.8:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(txt, errors="coerce")
        if parsed.notna().mean() >= 0.8:
            return "date (stored as text)"
    if text_numbers(txt).notna().mean() >= 0.8:
        return "number stored as text"
    low = set(txt.str.strip().str.lower().unique())
    if low <= {"yes", "no", "true", "false", "y", "n"} and len(low) <= 2:
        return "yes/no"
    k = nn.nunique()
    if k <= 50 or k <= 0.05 * len(nn):
        return "category"
    return "text"


def run(df, **params):
    if params:
        raise ValueError(f"The overview takes no settings, but got: {', '.join(params)}.")
    if df.shape[1] == 0:
        raise ValueError("The table has no columns.")
    rows = []
    for col in df.columns:
        s = df[col]
        nn = s[~blank(s)]
        rows.append({
            "column": col,
            "type": column_kind(s),
            "missing": len(s) - len(nn),
            "distinct": int(nn.nunique()),
            "example": _example(nn.iloc[0]) if len(nn) else "",
        })
    table = pd.DataFrame(rows)
    kinds = table["type"]
    groups = [("numbers", kinds.str.startswith(("number", "whole number")).sum()
               - (kinds == "number stored as text").sum()),
              ("IDs", (kinds == "ID number").sum()),
              ("categories or text", kinds.isin(["category", "text", "yes/no"]).sum()),
              ("dates", kinds.str.startswith("date").sum()),
              ("numbers stored as text", (kinds == "number stored as text").sum()),
              ("nothing", (kinds == "empty").sum())]
    parts = [f"{int(k)} hold{'s' if k == 1 else ''} {w}" for w, k in groups if k]
    listed = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    text = [f"The table has {_plural(len(df), 'row')} and {_plural(df.shape[1], 'column')}: {listed}."]
    miss = table[table["missing"] > 0].sort_values("missing", ascending=False)
    if len(miss):
        top = miss.iloc[0]
        text.append(f"{_plural(len(miss), 'column')} {'has' if len(miss) == 1 else 'have'} "
                    f"missing cells; the most is {top['column']} with {_fmt(top['missing'])}.")
    else:
        text.append("No column has missing cells.")
    as_text = table.loc[kinds == "date (stored as text)", "column"].tolist()
    if as_text:
        text.append(f"Dates in {', '.join(as_text)} are stored as text but can be read as dates.")
    if len(table) > 30:
        text.append(f"Only the first 30 of {len(table)} columns are listed.")
        table = table.head(30)
    return {"text": " ".join(text), "table": table, "figure": None}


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
