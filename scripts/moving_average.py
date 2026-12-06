"""moving_average: rolling mean of a number column over time, smoothing out day-to-day noise."""
import os
import sys
import warnings

import numpy as np
import pandas as pd

META = {
    "id": "moving_average",
    "title": "Moving average",
    "description": "Adds up or averages a number column per day, week or month, then smooths it with a "
                   "rolling average over the last few periods, e.g. a 7-day average of sales.",
    "examples": [
        "7 day moving average of revenue", "smooth out the daily numbers",
        "rolling average of patient visits per week", "show the running average of yield",
        "what is the underlying trend without the noise", "3 month rolling mean of sales",
        "average of the last 4 weeks for wait time", "smoothed line of daily units sold",
    ],
    "params": {
        "date": {"kind": "date", "required": True, "help": "column with the dates"},
        "value": {"kind": "numeric", "required": False, "help": "number column to smooth; empty counts rows"},
        "freq": {"kind": "choice", "required": False, "default": "day",
                 "choices": ["day", "week", "month", "quarter"], "help": "length of each period"},
        "window": {"kind": "int", "required": False, "default": 7, "help": "number of periods in each average"},
        "agg": {"kind": "choice", "required": False, "default": "sum", "choices": ["sum", "mean"],
                "help": "add up (sum) or average (mean) the values in each period before smoothing"},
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

def _nums(df, col):
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    n = pd.to_numeric(s.astype("string").str.replace(",", "").str.strip(), errors="coerce")
    if s.notna().sum() == 0 or n.notna().sum() < 0.9 * s.notna().sum():
        raise ValueError(f"'{col}' holds text, not numbers, so it cannot be added up or averaged.")
    return n.astype(float)

def _num(v, name, lo, hi, cast=int, default=None):
    if (v is None or str(v).strip() == "") and default is not None:
        v = default
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a number, not '{v}'.") from None
    if not np.isfinite(f) or (cast is int and f != round(f)):
        raise ValueError(f"'{name}' must be a {'whole ' if cast is int else ''}number, not '{v}'.")
    n = cast(f)
    if not lo <= n <= hi:
        raise ValueError(f"'{name}' must be between {lo} and {hi}.")
    return n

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


def run(df, date=None, value=None, freq="day", window=7, agg="sum"):
    dcol = _col(df, date, "the dates")
    freq, agg = _choice(freq, "freq", list(FREQS)[:4], "day"), _choice(agg, "agg", ["sum", "mean"], "sum")
    window = _num(window, "window", 2, 365, default=7)
    d = _dates(df, dcol)
    freq, note = _fit_freq(freq, d, dcol, list(FREQS)[:4])
    vcol = None if value is None or str(value).strip() == "" else _col(df, value, "the value to smooth")
    if vcol == dcol:
        raise ValueError("The value column must be different from the date column.")
    v = _nums(df, vcol) if vcol else pd.Series(1.0, index=df.index)
    agg = agg if vcol else "sum"
    what = f"{'total' if agg == 'sum' else 'average'} {vcol}" if vcol else "number of rows"
    ok = d.notna() & v.notna()
    if not ok.any():
        raise ValueError("There are no rows with both a date and a value.")
    per = d[ok].dt.to_period(FREQS[freq])
    full = pd.period_range(per.min(), per.max(), freq=FREQS[freq])
    s = v[ok].groupby(per).agg(agg).reindex(full, fill_value=0 if agg == "sum" else np.nan)
    partial = _partial(full, d[ok]) if agg == "sum" else []
    s = s.drop(partial)  # a half-covered first or last period would drag the average down
    if len(s) < window + 2:
        raise ValueError(f"The data covers only {len(s)} full {freq}{'s' * (len(s) != 1)}, too few for a {window}-{freq} average; "
                         "choose a smaller window or a shorter period.")
    # sums fill empty periods with 0, so a full window is needed; averages skip empty periods
    ma = s.rolling(window, min_periods=window if agg == "sum" else (window + 1) // 2).mean()
    last, hi, lo = ma.last_valid_index(), ma.idxmax(), ma.idxmin()
    adj = {"day": "daily", "week": "weekly", "month": "monthly", "quarter": "quarterly"}[freq]
    text = [note, f"Each point is the mean of the last {window} {adj} values of {what}, "
            f"from {_label(s.index[0], freq)} to {_label(s.index[-1], freq)}."]
    text.append(f"The latest {window}-{freq} average ({_label(last, freq)}) is {_fmt(ma[last])}.")
    i = s.index.get_loc(last)
    if i >= window and pd.notna(ma.iloc[i - window]) and ma.iloc[i - window]:
        prev = ma.iloc[i - window]
        pct = (ma[last] - prev) / abs(prev) * 100
        text[-1] = text[-1][:-1] + f", {abs(pct):.1f}% {'higher' if pct > 0 else 'lower'} than {window} {freq}s " \
                                   f"earlier ({_fmt(prev)})."
    text.append(f"The smoothed line peaked at {_fmt(ma[hi])} ({_label(hi, freq)}) and was lowest at "
                f"{_fmt(ma[lo])} ({_label(lo, freq)}).")
    if partial:
        text.append(f"The data covers only part of {' and '.join(_label(p, freq) for p in partial)}, so "
                    f"{'it was' if len(partial) == 1 else 'they were'} left out.")
    if (~ok).sum():
        text.append(f"{int((~ok).sum()):,} rows with no date{' or no ' + vcol if vcol else ''} were left out.")
    name, labels = _tab(s.index, freq)
    table = pd.DataFrame({name: labels, what: s.round(2).to_numpy(), f"{window}-{freq} average": ma.round(2).to_numpy()})
    if len(table) > 30:
        table = table.tail(30)
        text[1] = text[1][:-1] + " (the table shows the last 30)."
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(s.index.start_time, s.to_numpy(), color="#b6c8ee", lw=1, label=f"{what} per {freq}")
    ax.plot(s.index.start_time, ma.to_numpy(), color="#d93025", lw=2.2, label=f"{window}-{freq} average")
    ax.set_title(f"{what} per {freq}, {window}-{freq} moving average")
    ax.legend()
    return {"text": " ".join(x for x in text if x), "table": table, "figure": _save(fig)}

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
