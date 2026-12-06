"""trend_over_time: a number column summed or averaged per period, line chart, direction in words."""
import os
import sys
import warnings

import numpy as np
import pandas as pd

META = {
    "id": "trend_over_time",
    "title": "Trend over time",
    "description": "Adds up or averages a number column for each day, week, month, quarter or year, "
                   "draws a line chart and says whether it is going up, down or staying flat.",
    "examples": [
        "is revenue going up or down", "monthly sales over the last two years",
        "how has the average wait time changed over time", "show the trend of harvest per season",
        "total units sold each week", "are test scores improving over the years",
        "plot the amount by month", "is the average temperature rising",
    ],
    "params": {
        "date": {"kind": "date", "required": True, "help": "column with the dates"},
        "value": {"kind": "numeric", "required": True, "help": "number column to follow over time"},
        "freq": {"kind": "choice", "required": False, "default": "month",
                 "choices": ["day", "week", "month", "quarter", "year"], "help": "length of each period"},
        "agg": {"kind": "choice", "required": False, "default": "sum", "choices": ["sum", "mean"],
                "help": "add up (sum) or average (mean) the values in each period"},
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


def run(df, date=None, value=None, freq="month", agg="sum"):
    dcol, vcol = _col(df, date, "the dates"), _col(df, value, "the value to follow")
    if dcol == vcol:
        raise ValueError("The value column must be different from the date column.")
    freq, agg = _choice(freq, "freq", list(FREQS), "month"), _choice(agg, "agg", ["sum", "mean"], "sum")
    d, v = _dates(df, dcol), _nums(df, vcol)
    ok = d.notna() & v.notna()
    if ok.sum() < 2:
        raise ValueError(f"There are not enough rows with both a date and a value in '{vcol}'.")
    d, v = d[ok], v[ok]
    freq, note = _fit_freq(freq, d, dcol, ORDER)
    per = d.dt.to_period(FREQS[freq])
    full = pd.period_range(per.min(), per.max(), freq=FREQS[freq])
    s = v.groupby(per).agg(agg).reindex(full, fill_value=0 if agg == "sum" else np.nan)
    if s.notna().sum() < 3:
        raise ValueError(f"The data covers only {len(full)} {freq}{'s' * (len(full) != 1)}, too few to see a trend; "
                         "choose a shorter period.")
    word = "total" if agg == "sum" else "average"
    partial = _partial(full, d) if agg == "sum" else []
    fit = s.dropna().drop(partial)
    if len(fit) < 3:
        fit, partial = s.dropna(), []
    x, y = np.array([full.get_loc(p) for p in fit.index], dtype=float), fit.to_numpy(float)
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(((y - yhat) ** 2).sum()) / sst if sst > 0 else 0.0  # share of the ups and downs the line explains
    start, end = yhat[0], yhat[-1]
    base = abs(start) if abs(start) > 0.05 * abs(y.mean()) else abs(y.mean())
    pct = (end - start) / base * 100 if base else 0.0
    hi, lo = fit.idxmax(), fit.idxmin()  # a part-covered edge period is not the real lowest
    text = [note, f"{word.capitalize()} {vcol} per {freq} from {_label(full[0], freq)} to {_label(full[-1], freq)}, "
            f"{len(full)} {freq}s in all, from {int(ok.sum()):,} rows."]
    sign = "+" if b > 0 else ""
    line = f"a straight line through it goes from about {_fmt(start)} to {_fmt(end)} ({pct:+.1f}%, {sign}{_fmt(b)} per {freq})"
    if abs(pct) < 5:
        text.append(f"Overall it is roughly flat: {line}.")
    elif r2 < 0.2:
        text.append(f"There is no clear direction: {line}, but the ups and downs are much larger than that "
                    f"trend (R squared {r2:.2f}).")
    else:
        how = "steadily" if r2 >= 0.6 else "with ups and downs along the way"
        text.append(f"Overall it is {'rising' if pct > 0 else 'falling'} {how}: {line}; R squared {r2:.2f}.")
    text.append(f"Highest: {_label(hi, freq)} ({_fmt(s[hi])}); lowest: {_label(lo, freq)} ({_fmt(s[lo])})"
                + (", not counting the part-covered ones." if partial else "."))
    if partial:
        one = len(partial) == 1
        text.append(f"The data covers only part of {' and '.join(_label(p, freq) for p in partial)}, so "
                    f"{'its total looks' if one else 'their totals look'} low; {'it was' if one else 'they were'} "
                    "left out of the trend line.")
    if len(df) > ok.sum():
        text.append(f"{len(df) - int(ok.sum()):,} rows with no date or no {vcol} were left out.")
    trend = a + b * np.arange(len(full))
    name, labels = _tab(full, freq)
    table = pd.DataFrame({name: labels, f"{word} {vcol}": s.round(2).to_numpy(), "trend line": trend.round(2)})
    if len(table) > 30:
        table = table.tail(30)
        text[1] = text[1][:-1] + " (the table shows the last 30)."
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(full.start_time, s.to_numpy(), marker="o" if len(full) <= 60 else None, label=f"{word} {vcol}")
    ax.plot(full.start_time, trend, "--", color="#10a37f", label="trend line")
    ax.set_title(f"{word.capitalize()} {vcol} per {freq}")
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
