"""date_range: earliest and latest date, distinct days, and the longest gap in a date column."""
import os
import sys
import warnings
from datetime import date as _today

import numpy as np
import pandas as pd

META = {
    "id": "date_range",
    "title": "Date range and gaps",
    "description": "Finds the first and last date in a date column, how many different days appear, "
                   "and the longest stretch with no rows.",
    "examples": [
        "what dates does this data cover", "when does the data start and end",
        "what is the earliest and latest visit", "how many days of records do we have",
        "are there any gaps in the dates", "what period is this file from",
        "first and last order date", "which days are missing from the records",
    ],
    "params": {
        "date": {"kind": "date", "required": True, "help": "column with the dates"},
    },
}


FREQS = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}


def _fmt(x):
    x = float(x)
    if 0 < abs(x) < 1:  # three significant digits, never 7.9e-05
        return f"{x:.{min(8, 2 - int(np.floor(np.log10(abs(x)))))}f}".rstrip("0").rstrip(".")
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1000 else f"{x:,.0f}"

def _col(df, name, label):
    if name is None or str(name).strip() == "":
        raise ValueError(f"Please choose a column for {label}.")
    low = {str(c).strip().lower(): c for c in df.columns}
    if name not in df.columns and str(name).strip().lower() not in low:
        raise ValueError(f"There is no column called '{name}' in this table.")
    return name if name in df.columns else low[str(name).strip().lower()]

def _dates(df, col):
    s = df[col]
    if pd.api.types.is_bool_dtype(s):
        raise ValueError(f"'{col}' holds yes/no values, not dates.")
    if pd.api.types.is_datetime64_any_dtype(s):
        d = s
    elif pd.api.types.is_numeric_dtype(s):  # a column of years (2023, 2024) is the one numeric date
        v = s.dropna()
        if not (len(v) and np.all(v == np.round(v)) and v.between(1800, 2200).all()):
            raise ValueError(f"'{col}' holds numbers, not dates.")
        d = pd.to_datetime(s.astype("Int64").astype("string"), format="%Y", errors="coerce")
    else:  # try each layout and keep the one that reads the most cells: a guess from the first cell
        d = None  # would read 13/01/2024 as nothing and 05/01/2024 as May, and swap day and month
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for fmt in DATE_FORMATS:
                try:
                    c = pd.to_datetime(s, errors="coerce", format=fmt)
                    if getattr(c.dt, "tz", None) is not None:
                        c = c.dt.tz_convert(None)
                    c = c.where(c.dt.year.between(1800, 2200))  # "May" alone parses as year 1
                except (ValueError, TypeError, AttributeError):
                    continue
                if d is None or c.notna().sum() > d.notna().sum():
                    d = c
                if d.notna().sum() >= 0.98 * s.notna().sum():
                    break
        if d is None:
            raise ValueError(f"'{col}' does not look like a column of dates.")
    if getattr(d.dt, "tz", None) is not None:  # keep the clock time shown, drop the zone
        d = d.dt.tz_localize(None)
    if d.notna().sum() == 0 or d.notna().sum() < 0.5 * s.notna().sum():
        raise ValueError(f"'{col}' does not look like a column of dates.")
    return d

DATE_FORMATS = ("ISO8601", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y", "%Y/%m/%d", None, "mixed")
ORDER = ["day", "week", "month", "quarter", "year"]

def _grain(d):
    """'year' or 'month' when every date is the 1st of a year or month (period labels), else None."""
    d = d.dropna()
    if d.nunique() < 2 or (d != d.dt.normalize()).any() or (d.dt.day != 1).any():
        return None
    return "year" if (d.dt.month == 1).all() else "month"

def _choice(v, name, choices, default=None):
    if v is None or str(v).strip() == "":
        if default is None:
            raise ValueError(f"Please choose '{name}': one of {', '.join(choices)}.")
        return default
    v = str(v).strip().lower()
    if v not in choices:
        raise ValueError(f"'{name}' must be one of {', '.join(choices)}, not '{v}'.")
    return v


def run(df, date=None):
    col = _col(df, date, "the dates")
    raw = df[col]
    d = _dates(df, col)
    empty, unread = int(raw.isna().sum()), int((raw.notna() & d.isna()).sum())
    d = d.dropna()
    unit = _grain(d) or "day"  # a column of years (or of 1st-of-month labels) is counted in years (months)
    per = d.dt.to_period({"day": "D", "month": "M", "year": "Y"}[unit])
    seen = pd.PeriodIndex(per.unique()).sort_values()
    first, last = seen[0], seen[-1]
    span = int(last.ordinal - first.ordinal) + 1
    pl = lambda n, w=unit: f"{n:,} {w}{'s' * (n != 1)}"
    if unit == "day":
        text = [f"'{col}' runs from {first} to {last}, {pl(span)} counting both ends"
                + (f" (about {span / 365.25:.1f} years)." if span > 400 else ".")]
    else:
        text = [f"'{col}' holds whole {unit}s, not exact days: it runs from {first} to {last}, "
                f"{pl(span)} counting both ends."]
    text.append(f"{pl(len(d), 'row')} fall{'s' * (len(d) == 1)} {'on' if unit == 'day' else 'in'} {len(seen):,} different {pl(len(seen))[len(f"{len(seen):,} "):]}, so "
                + (f"{pl(span - len(seen))} in that range have no rows." if span > len(seen) else
                   f"every {unit} in that range has at least one row."))
    rows = [("earliest", str(first)), ("latest", str(last)), (f"{unit}s from first to last", span),
            (f"different {unit}s with rows", len(seen)), (f"{unit}s with no rows", span - len(seen))]
    if len(seen) > 1:
        gaps = np.diff(seen.asi8)
        i = int(np.argmax(gaps))
        if gaps[i] > 1:
            n, same = int(gaps[i] - 1), int((gaps == gaps[i]).sum())
            text.append(f"The longest gap is {pl(n, 'empty ' + unit)} in a row, between {seen[i]} and {seen[i + 1]}"
                        + (f"; {same} gaps are that long." if same > 1 else "."))
        rows += [(f"longest gap (empty {unit}s)", int(gaps[i] - 1)),
                 ("gap starts after", str(seen[i])), ("gap ends before", str(seen[i + 1]))]
    future = int((d.dt.normalize() > pd.Timestamp(_today.today())).sum())
    if future:
        text.append(f"{pl(future, 'row')} {'has a date' if future == 1 else 'have dates'} in the future, "
                    "which may be a typing mistake.")
    if empty or unread:
        text.append(f"{pl(empty, 'row')} {'has' if empty == 1 else 'have'} no date and {unread:,} could not be read "
                    "as a date; they were left out.")
    rows += [("rows with a date", len(d)), ("rows with no date", empty), ("rows not readable as a date", unread)]
    table = pd.DataFrame(rows, columns=["measure", "value"]).astype({"value": "string"})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if unit == "day":
        freq = "D" if span <= 120 else "W" if span <= 900 else "M"
    else:
        freq = {"month": "M", "year": "Y"}[unit]
    per = d.dt.to_period(freq)
    full = pd.period_range(per.min(), per.max(), freq=freq)
    counts = per.value_counts().reindex(full, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.bar(full.start_time, counts.to_numpy(), width={"D": 0.9, "W": 6, "M": 27, "Y": 330}[freq], color="#3c66bf")
    ax.set_title(f"Rows per {dict(D='day', W='week', M='month', Y='year')[freq]} in '{col}'")
    return {"text": " ".join(text), "table": table, "figure": _save(fig)}

def _save(fig):
    import matplotlib.pyplot as plt
    path = os.path.join(os.environ.get("EDA_OUT", "/tmp"), f"{META['id']}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path

def _cli():
    args = sys.argv[2:]
    if len(sys.argv) < 2 or any("=" not in a or a.split("=", 1)[0] not in META["params"] for a in args):
        sys.exit(f"usage: python {META['id']}.py data.csv [key=value ...]; keys: {', '.join(META['params'])}")
    try:
        out = run(pd.read_csv(sys.argv[1]), **dict(a.split("=", 1) for a in args))
    except ValueError as e:
        sys.exit(f"error: {e}")
    print(out["text"])
    if out["table"] is not None:
        print(out["table"].to_string(index=False))
    if out["figure"]:
        print(f"figure: {out['figure']}")


if __name__ == "__main__":
    _cli()
