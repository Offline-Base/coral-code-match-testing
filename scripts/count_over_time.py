"""count_over_time: number of rows per day, week, month, quarter or year, with a line chart."""
import os
import sys
import warnings

import numpy as np
import pandas as pd

META = {
    "id": "count_over_time",
    "title": "Count over time",
    "description": "Counts how many rows fall in each day, week, month, quarter or year, such as orders "
                   "per month or visits per week, with a line chart.",
    "examples": [
        "how many orders did we get each month", "number of visits per week",
        "are we seeing more patients than before", "count of records per year",
        "how many students enrolled each year", "daily number of sales",
        "which month was the busiest", "plot how many entries there are over time",
    ],
    "params": {
        "date": {"kind": "date", "required": True, "help": "column with the dates"},
        "freq": {"kind": "choice", "required": False, "default": "month",
                 "choices": ["day", "week", "month", "quarter", "year"], "help": "length of each period"},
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

def _fit_freq(freq, d, col, allowed):
    """A column of years cannot be split by month: move up to its own grain, or refuse."""
    g = _grain(d)
    if g is None or ORDER.index(freq) >= ORDER.index(g):
        return freq, ""
    if g not in allowed:
        raise ValueError(f"'{col}' holds only whole {g}s, not exact days, so it cannot be split by {freq}.")
    return g, f"'{col}' holds only whole {g}s, so it is shown per {g}."

def _label(p, freq):
    return f"the week of {p.start_time:%Y-%m-%d}" if freq == "week" else str(p)

def _tab(periods, freq):
    """Column name and labels for a table of periods."""
    if freq == "week":
        return "week starting", [f"{p.start_time:%Y-%m-%d}" for p in periods]
    return freq, [str(p) for p in periods]

def _partial(periods, d):
    """Edge periods the data covers less than 90% of: their totals look too low."""
    if (d.dt.to_period(periods.freq).dt.start_time == d.dt.normalize()).all():
        return []  # the dates are period labels (a year, or the 1st of each month), not events
    out = []
    for p in sorted({periods[0], periods[-1]}):
        lo, hi = p.start_time.normalize(), p.end_time.normalize()
        seen = (min(hi, d.max().normalize()) - max(lo, d.min().normalize())).days + 1
        if seen / ((hi - lo).days + 1) < 0.9:
            out.append(p)
    return out


def run(df, date=None, freq="month"):
    col = _col(df, date, "the dates")
    freq = _choice(freq, "freq", list(FREQS), "month")
    d = _dates(df, col).dropna()
    freq, note = _fit_freq(freq, d, col, ORDER)
    per = d.dt.to_period(FREQS[freq])
    full = pd.period_range(per.min(), per.max(), freq=FREQS[freq])
    s = per.value_counts().reindex(full, fill_value=0)
    partial = _partial(full, d)
    whole = s.drop(partial)
    if whole.empty:
        whole, partial = s, []
    hi, lo = whole.idxmax(), whole.idxmin()
    text = [note, f"{len(d):,} rows with a date, spread over {len(full):,} {freq}{'s' * (len(full) > 1)} from "
            f"{_label(full[0], freq)} to {_label(full[-1], freq)}."]
    if len(whole) > 1:
        text.append(f"On average {_fmt(whole.mean())} rows per {freq}; the busiest was {_label(hi, freq)} with "
                    f"{int(s[hi]):,} rows and the quietest {_label(lo, freq)} with {int(s[lo]):,}.")
    if len(whole) >= 4:
        h = len(whole) // 2
        a, b = whole.iloc[:h].mean(), whole.iloc[-h:].mean()
        pct = (b - a) / a * 100 if a else np.nan
        how = "about the same" if abs(pct) < 5 else f"{abs(pct):.0f}% {'more' if pct > 0 else 'fewer'}"
        text.append(f"The later half averages {_fmt(b)} rows per {freq} against {_fmt(a)} in the earlier half, "
                    f"{how}." if a else "")
    zero = int((whole == 0).sum())
    if zero:
        text.append(f"{zero} {freq}{'s' * (zero > 1)} had no rows at all.")
    if partial:
        one = len(partial) == 1
        text.append(f"The data covers only part of {' and '.join(_label(p, freq) for p in partial)}, so "
                    f"{'its count looks' if one else 'their counts look'} low; {'it is' if one else 'they are'} "
                    "left out of the busiest, quietest and average figures.")
    missing = len(df) - len(d)
    if missing:
        text.append(f"{missing:,} rows with no readable date were left out.")
    name, labels = _tab(full, freq)
    table = pd.DataFrame({name: labels, "rows": s.to_numpy()})
    if len(table) > 30:
        table = table.tail(30)
        text[1] = text[1][:-1] + " (the table shows the last 30)."
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(full.start_time, s.to_numpy(), marker="o" if len(full) <= 60 else None, color="#3c66bf")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("rows")
    ax.set_title(f"Rows per {freq} by '{col}'")
    return {"text": " ".join(t for t in text if t), "table": table, "figure": _save(fig)}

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
