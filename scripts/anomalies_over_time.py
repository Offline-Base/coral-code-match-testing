"""anomalies_over_time: periods whose total is unusually high or low (z score beyond 2.5)."""
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

META = {
    "id": "anomalies_over_time",
    "title": "Unusual periods",
    "description": "Adds up a number column (or counts rows) per day, week or month and flags the periods "
                   "that are far above or below normal, more than 2.5 standard deviations from the average.",
    "examples": [
        "were there any unusual days for sales", "find spikes in the number of visits",
        "which weeks had strange totals", "any months where harvest was abnormally low",
        "detect sudden jumps in revenue", "days with unexpectedly many patients",
        "flag odd periods in the data", "when did something unusual happen to wait times",
    ],
    "params": {
        "date": {"kind": "date", "required": True, "help": "column with the dates"},
        "value": {"kind": "numeric", "required": False, "help": "number column; empty counts rows"},
        "freq": {"kind": "choice", "required": False, "default": "day",
                 "choices": ["day", "week", "month", "quarter"], "help": "length of each period"},
        "agg": {"kind": "choice", "required": False, "default": "sum", "choices": ["sum", "mean"],
                "help": "add up (sum) or average (mean) the values in each period"},
        "threshold": {"kind": "float", "required": False, "default": 2.5,
                      "help": "how many standard deviations from the average counts as unusual"},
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


def run(df, date=None, value=None, freq="day", agg="sum", threshold=2.5):
    dcol = _col(df, date, "the dates")
    freq, agg = _choice(freq, "freq", list(FREQS)[:4], "day"), _choice(agg, "agg", ["sum", "mean"], "sum")
    thr = _num(threshold, "threshold", 0.5, 10, float, default=2.5)
    d = _dates(df, dcol)
    freq, note = _fit_freq(freq, d, dcol, list(FREQS)[:4])
    vcol = None if value is None or str(value).strip() == "" else _col(df, value, "the value")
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
    s = s.drop(partial).dropna()  # a half-covered first or last period would look falsely low
    if len(s) < 8:
        raise ValueError(f"Only {len(s)} full {freq}{'s' * (len(s) != 1)} {'has' if len(s) == 1 else 'have'} data; at least 8 are needed to tell what is "
                         "unusual, so choose a shorter period.")
    mean, sd = s.mean(), s.std(ddof=1)
    z = (s - mean) / sd if sd > 0 else s * 0.0
    flag = z[z.abs() > thr].sort_values(key=abs, ascending=False)
    text = [note, f"Checked {len(s)} {freq}s of {what} per {freq}: on average {_fmt(mean)}, with a typical spread "
            f"(standard deviation) of {_fmt(sd)}."]
    if flag.empty:
        text.append(f"No {freq} is more than {thr:g} standard deviations from the average, so none stands out.")
    else:
        hi, lo = int((flag > 0).sum()), int((flag < 0).sum())
        top = flag.index[0]
        text.append(f"{len(flag)} {freq}{'s' * (len(flag) > 1)} stand{'s' * (len(flag) == 1)} out "
                    f"({hi} unusually high, {lo} unusually low), using a cut-off of {thr:g} standard deviations.")
        text.append(f"The most unusual is {_label(top, freq)} with {_fmt(s[top])}, {abs(z[top]):.1f} standard "
                    f"deviations {'above' if z[top] > 0 else 'below'} the average.")
        chance = len(s) * math.erfc(thr / math.sqrt(2))  # expected count past the cut-off for bell-shaped noise
        if chance >= 1 and len(flag) <= 1.5 * chance and flag.abs().max() < max(4, thr + 0.5):
            text.append(f"With {len(s)} {freq}s, about {chance:.0f} would cross this line by chance alone, so these "
                        "may be ordinary ups and downs.")
    if partial:
        text.append(f"The data covers only part of {' and '.join(_label(p, freq) for p in partial)}, so "
                    f"{'it was' if len(partial) == 1 else 'they were'} left out.")
    if (~ok).sum():
        text.append(f"{int((~ok).sum()):,} rows with no date{' or no ' + vcol if vcol else ''} were left out.")
    shown = flag if not flag.empty else z.reindex(z.abs().sort_values(ascending=False).index[:5])
    name, labels = _tab(shown.index, freq)
    table = pd.DataFrame({name: labels, what: s[shown.index].round(2).to_numpy(), "z score": shown.round(2).to_numpy(),
                          "unusual": np.where(shown.abs() > thr, np.where(shown > 0, "high", "low"), "no")}).head(30)
    if flag.empty:
        text[-1] += " The table lists the 5 periods furthest from the average."
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.8))
    t = s.index.start_time
    ax.plot(t, s.to_numpy(), color="#3c66bf", lw=1)
    ax.axhspan(mean - thr * sd, mean + thr * sd, color="#dddddd", alpha=0.6, label=f"within {thr:g} SD")
    ax.scatter(flag.index.start_time, s[flag.index].to_numpy(), color="#d93025", zorder=3, label="unusual")
    ax.set_title(f"{what.capitalize()} per {freq}, unusual {freq}s in red")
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
