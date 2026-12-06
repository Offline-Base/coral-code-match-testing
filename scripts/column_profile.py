"""column_profile: everything about one column: type, missing, distinct, top values or stats, a chart."""
import os
import re
import sys
import warnings

import pandas as pd

META = {
    "id": "column_profile",
    "title": "Profile one column",
    "description": "Everything about a single column: its type, how many cells are empty, how many different "
                   "values, the most common values or the average and range, with a small chart.",
    "examples": [
        "tell me everything about the age column",
        "describe this one field",
        "what values does the status column take",
        "profile the price column",
        "give me details on one column",
        "what is in the district field and how is it spread",
        "summarize the date column",
        "how does this single measurement look",
    ],
    "params": {
        "column": {"kind": "any", "required": True, "help": "the column to describe"},
        "top": {"kind": "int", "required": False, "default": 10, "help": "how many top values to list, at most 30"},
    },
}

DATE_RE = re.compile(r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})")


def _fmt(x):
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:,.2f}".rstrip("0").rstrip(".")


def _rows(k):
    return f"{k:,} row{'' if k == 1 else 's'}"


def _is_id(name):
    n = str(name).lower()
    return n == "id" or n.endswith("_id") or n.endswith(" id")


def _counts(s, top, sort_by_value=False):
    vc = s.value_counts()
    t = vc.head(top)
    if sort_by_value:
        t = t.sort_index()
    t = t.rename("count").reset_index()
    t.columns = ["value", "count"]
    if pd.api.types.is_float_dtype(t["value"]) and (t["value"] == t["value"].round()).all():
        t["value"] = t["value"].astype("int64")
    t["percent"] = (t["count"] / len(s) * 100).round(1)
    return t, vc


def _numeric(x):
    n = len(x)
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    out = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
    skew = x.skew() if n > 2 else float("nan")
    stats = [("count", n), ("mean", x.mean()), ("std", x.std(ddof=1)), ("min", x.min()),
             ("25%", q1), ("median", med), ("75%", q3), ("max", x.max()), ("skew", skew),
             ("outliers (1.5 IQR)", out)]
    table = pd.DataFrame(stats, columns=["statistic", "value"])
    table["value"] = table["value"].astype(float).round(3)
    text = (f"It averages {_fmt(x.mean())} with a middle value of {_fmt(med)}; half the values lie "
            f"between {_fmt(q1)} and {_fmt(q3)}, and the full range is {_fmt(x.min())} to {_fmt(x.max())}.")
    if n > 2 and abs(skew) >= 1:
        text += f" The values are lopsided, with a long tail of {'high' if skew > 0 else 'low'} values."
    if out:
        text += f" {out} value{'s are' if out != 1 else ' is'} far from the rest (outside 1.5 IQR)."
    return table, text


def run(df, column=None, top=10, **extra):
    if extra:
        raise ValueError(f"Unknown setting: {', '.join(extra)}.")
    if column in (None, ""):
        raise ValueError("Please name the column to describe.")
    if column not in df.columns:
        raise ValueError(f"There is no column called '{column}'.")
    try:
        top = int(top)
    except (TypeError, ValueError):
        raise ValueError("'top' must be a whole number.") from None
    if top < 1:
        raise ValueError("'top' must be 1 or more.")
    top = min(top, 30)
    s = df[column]
    is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    is_date = pd.api.types.is_datetime64_any_dtype(s)
    txt = None if is_num or is_date else s.dropna().astype(str)
    nn = s.dropna() if txt is None else txt[txt.str.strip() != ""]
    n, miss = len(s), len(s) - len(nn)
    if len(nn) == 0:
        raise ValueError(f"'{column}' has no filled cells to describe.")
    k = int(nn.nunique())
    empty = f"{miss:,} empty ({miss / n * 100:.1f}%)" if miss else "none empty"
    head = f"{column} has {len(nn):,} filled cell{'s' if len(nn) != 1 else ''}, {empty}, with {k:,} different value{'s' if k != 1 else ''}."
    d = conv = None
    if is_date or (txt is not None and nn.str.match(DATE_RE).mean() >= 0.8):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = pd.to_datetime(nn, errors="coerce")
    if txt is not None:
        conv = pd.to_numeric(nn.str.strip().str.replace(",", "", regex=False), errors="coerce")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    try:
        if d is not None and d.notna().any():
            bad, d = int(d.isna().sum()), d.dropna()
            kind = "dates" if is_date else "dates stored as text"
            per = d.dt.to_period("M")
            per = per if per.nunique() <= 30 else d.dt.to_period("Y")
            table = per.value_counts().sort_index().rename("count").reset_index().tail(30)
            table.columns = ["period", "count"]
            table["period"] = table["period"].astype(str)
            ax.bar(table["period"], table["count"], color="#3c66bf")
            ax.tick_params(axis="x", rotation=60, labelsize=7)
            body = (f"Dates run from {d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}, on "
                    f"{d.dt.normalize().nunique():,} different days.")
            if bad:
                body += f" {bad} cell{'s' if bad != 1 else ''} could not be read as a date."
        elif is_num and (nn == nn.round()).all() and k <= 12:
            kind = "whole numbers with few levels (may be a category)"
            table, vc = _counts(nn, top, sort_by_value=True)
            ax.bar(vc.sort_index().index.astype("int64").astype(str), vc.sort_index().values, color="#3c66bf")
            body = (f"The values go from {_fmt(nn.min())} to {_fmt(nn.max())}; the most common is "
                    f"{_fmt(vc.index[0])} ({_rows(int(vc.iloc[0]))}), and the average is {_fmt(nn.mean())}.")
            if k > top:
                body += f" The table lists the {top} most common of {k} values."
        elif is_num and _is_id(column) and k > 12:
            kind = "ID numbers"
            table, vc = _counts(nn, top)
            rep = vc[vc > 1]
            ax.hist(vc.values, bins=range(1, int(vc.max()) + 2), color="#3c66bf")
            ax.set_xlabel("rows per ID")
            body = (f"{len(rep):,} of the {k:,} IDs appear more than once, the most often "
                    f"{int(vc.index[0])} ({_rows(int(vc.iloc[0]))})." if len(rep) else
                    "Every ID appears only once.")
        elif is_num or conv.notna().mean() >= 0.8:
            kind = "numbers" if is_num else "numbers stored as text"
            x = nn.astype(float) if is_num else conv.dropna().astype(float)
            table, body = _numeric(x)
            b = len(nn) - len(x)
            if b:
                body += f" {b} cell{'s are' if b != 1 else ' is'} not a number and {'were' if b != 1 else 'was'} left out."
            ax.hist(x, bins=min(30, max(5, int(len(x) ** 0.5))), color="#3c66bf")
        else:
            yn = pd.api.types.is_bool_dtype(s)
            kind = "yes/no values" if yn else "categories" if k <= 50 or k <= 0.05 * len(nn) else "text"
            table, vc = _counts(nn.astype(str), top)
            shown = vc.head(15).iloc[::-1]
            ax.barh(shown.index.astype(str), shown.values, color="#3c66bf")
            lead = table.iloc[0]
            body = (f"The most common value is '{lead['value']}' ({_rows(int(lead['count']))}, "
                    f"{lead['percent']}% of filled cells).")
            if k > top:
                body += f" The table lists the top {top} of {k:,} values."
        ax.set_title(f"{column} ({kind})")
        fig.tight_layout()
        out = os.environ.get("EDA_OUT", "/tmp")
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f"{META['id']}.png")
        fig.savefig(path, dpi=80)
    finally:
        plt.close(fig)
    text = f"{head} It holds {kind}. {body}"
    return {"text": text, "table": table.head(30).reset_index(drop=True), "figure": path}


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
