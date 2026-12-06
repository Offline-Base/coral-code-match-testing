"""data_quality_report: missing, duplicates, constant columns, impossible negatives,
mixed-case categories, numbers stored as text, unreadable dates."""
import re
import sys
import warnings

import pandas as pd

META = {
    "id": "data_quality_report",
    "title": "Data quality report",
    "description": "One report on problems in the data: missing cells, duplicate rows, constant columns, "
                   "negative values that look impossible, categories spelled two ways, numbers stored as text.",
    "examples": [
        "check the data for problems",
        "is this data clean",
        "find errors in the spreadsheet",
        "what needs fixing before I analyse this",
        "run a quality check on the file",
        "are there any weird or wrong values",
        "is the data trustworthy",
        "look for typos and inconsistencies",
    ],
    "params": {},
}

DATE_RE = re.compile(r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})")


def _is_text(s):
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)
                or pd.api.types.is_bool_dtype(s))


def blank(s):
    """Missing cells, counting text cells that hold only spaces as missing too."""
    m = s.isna()
    if _is_text(s):
        m = m | s.astype("string").str.strip().eq("").fillna(False).astype(bool)
    return m


def _checks(df):
    n = len(df)
    out = []
    dup = int(df.duplicated().sum())
    if dup:
        out.append(("duplicate rows", "(all)", f"{dup} row{'s are' if dup != 1 else ' is an'} exact cop{'ies' if dup != 1 else 'y'} of an earlier row", dup))
    for c in df.columns:
        s = df[c]
        nn = s[~blank(s)]
        miss = n - len(nn)
        if miss:
            out.append(("missing cells", c, f"{miss / n * 100:.1f}% of rows are empty", miss))
        if len(nn) and nn.nunique() == 1:
            out.append(("constant column", c, f"every filled row says {nn.iloc[0]!s}", len(nn)))
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and len(nn):
            neg = nn[nn < 0]
            if 0 < len(neg) <= 0.05 * len(nn):
                vals = ", ".join(str(v) for v in sorted(neg.unique())[:3])
                out.append(("negative values", c,
                            f"{len(neg)} negative values ({vals}) in a column that is otherwise "
                            "zero or more", len(neg)))
        if not _is_text(s) or not len(nn):
            continue
        txt = nn.astype(str)
        if txt.str.match(DATE_RE).mean() >= 0.8:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bad = int(pd.to_datetime(txt, errors="coerce").isna().sum())
            if bad:
                out.append(("unreadable dates", c, f"{bad} cell{'s' if bad != 1 else ''} cannot be read as dates", bad))
            continue
        num = pd.to_numeric(txt.str.strip().str.replace(",", "", regex=False), errors="coerce")
        if num.notna().mean() >= 0.8:
            bad = txt[num.isna()]
            ex = f", e.g. '{bad.iloc[0]}'" if len(bad) else ""
            detail = (f"all {len(txt)} filled cells are numbers kept as text" if bad.empty else
                      f"{num.notna().sum()} of {len(txt)} cells are numbers, "
                      f"{len(bad)} {'is' if len(bad) == 1 else 'are'} not{ex}")
            out.append(("numbers stored as text", c, detail, len(bad) or len(txt)))
            continue
        counts = txt.value_counts()
        if len(counts) > 200:
            continue
        key = counts.index.str.strip().str.lower()
        for _, grp in counts.groupby(key):
            if len(grp) > 1:
                desc = " and ".join(f"'{v}' ({k})" for v, k in grp.items())
                out.append(("same category written differently", c, desc,
                            int(grp.sum() - grp.max())))
    return out


def run(df, **params):
    if params:
        raise ValueError(f"This report takes no settings, but got: {', '.join(params)}.")
    if df.shape[1] == 0 or len(df) == 0:
        raise ValueError("The table is empty.")
    found = _checks(df)
    table = pd.DataFrame(found, columns=["check", "column", "detail", "rows"])
    if table.empty:
        text = (f"No problems found in {len(df):,} rows and {df.shape[1]} columns: no missing cells, "
                "duplicates, constant columns, odd negatives, or inconsistent categories.")
        return {"text": text, "table": table, "figure": None}
    kinds = table["check"].value_counts()
    text = [f"Found {len(table)} possible problems of {len(kinds)} kinds in {len(df):,} rows."]
    if "duplicate rows" in kinds:
        d = int(table.loc[table["check"] == "duplicate rows", "rows"].iloc[0])
        text.append(f"{d} row{'s are exact duplicates' if d != 1 else ' is an exact duplicate'}.")
    if "missing cells" in kinds:
        m = table[table["check"] == "missing cells"].sort_values("rows", ascending=False)
        text.append(f"{len(m)} column{'s have' if len(m) != 1 else ' has'} empty cells, "
                    f"most in {m['column'].iloc[0]} ({m['rows'].iloc[0]:,}).")
    if "negative values" in kinds:
        cols = table.loc[table["check"] == "negative values", "column"].tolist()
        text.append(f"Negative values that look impossible appear in {', '.join(map(str, cols))}.")
    if "same category written differently" in kinds:
        cols = table.loc[table["check"] == "same category written differently", "column"].unique()
        text.append(f"Some categories are spelled two ways (upper or lower case, spaces) in "
                    f"{', '.join(map(str, cols))}; they count as different groups until fixed.")
    other = [k for k in kinds.index if k not in ("duplicate rows", "missing cells", "negative values",
                                                 "same category written differently")]
    if other:
        text.append("Also check: " + ", ".join(other) + ".")
    if len(table) > 30:
        text.append(f"The table shows the first 30 of {len(table)} problems.")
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
