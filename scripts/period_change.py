"""period_change: change from one period to the next, or to the same period a year before, as a % table."""
import os
import sys
import warnings

import numpy as np
import pandas as pd

META = {
    "id": "period_change",
    "title": "Change from period to period",
    "description": "Compares each month (or week, quarter, year) with the one before it, or with the same "
                   "period a year earlier, and shows the change and the percent change.",
    "examples": [
        "month over month change in revenue", "how much did sales grow compared to last year",
        "percent change in visits from one month to the next", "year over year growth",
        "did we do better this quarter than last quarter", "growth rate of harvest each year",
        "how much did enrollment go up or down each year", "compare each month with the same month last year",
    ],
    "params": {
        "date": {"kind": "date", "required": True, "help": "column with the dates"},
        "value": {"kind": "numeric", "required": False, "help": "number column to compare; empty counts rows"},
        "freq": {"kind": "choice", "required": False, "default": "month",
                 "choices": ["week", "month", "quarter", "year"], "help": "length of each period"},
        "compare": {"kind": "choice", "required": False, "default": "previous", "choices": ["previous", "year_ago"],
                    "help": "compare with the period just before, or the same period one year earlier"},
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


def run(df, date=None, value=None, freq="month", compare="previous", agg="sum"):
    dcol = _col(df, date, "the dates")
    freq = _choice(freq, "freq", ["week", "month", "quarter", "year"], "month")
    compare = _choice(compare, "compare", ["previous", "year_ago"], "previous")
    agg = _choice(agg, "agg", ["sum", "mean"], "sum")
    d = _dates(df, dcol)
    freq, note = _fit_freq(freq, d, dcol, ORDER)
    vcol = None if value is None or str(value).strip() == "" else _col(df, value, "the value to compare")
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
    s = s.drop(partial)  # a half-covered first or last period would show a fake drop
    lag = {"week": 52, "month": 12, "quarter": 4, "year": 1}[freq] if compare == "year_ago" else 1
    if len(s) <= lag:
        raise ValueError(f"The data covers only {len(s)} full {freq}{'s' * (len(s) != 1)}, not enough to compare "
                         f"{'with a year earlier' if lag > 1 else 'one with the next'}.")
    prev = s.shift(lag)  # s has one row per period with no holes, so shifting by lag rows is lag periods back
    chg = s - prev
    pct = chg / prev.abs().where(prev != 0) * 100
    than = "the same " + freq + " a year earlier" if lag > 1 else "the " + freq + " before"
    p = pct.dropna()
    if p.empty:
        raise ValueError("No period has a non-zero value to compare with.")
    last = p.index[-1]
    span = f"{len(p)} {freq}s from {_label(p.index[0], freq)} to {_label(last, freq)}" if len(p) > 1 else _label(last, freq)
    text = [note, f"{what.capitalize()} per {freq} compared with {than}, for {span}."]
    move = f"{'up' if chg[last] > 0 else 'down'} {abs(pct[last]):.1f}% from" if chg[last] else "the same as"
    text.append(f"Latest: {_label(last, freq)} had {_fmt(s[last])}, {move} {_fmt(prev[last])}.")
    if len(p) > 1:
        up, dn = p.idxmax(), p.idxmin()
        text.append(f"Biggest rise: {_label(up, freq)} ({p[up]:+.1f}%); biggest fall: {_label(dn, freq)} ({p[dn]:+.1f}%).")
        text.append(f"It went up in {int((p > 0).sum())} of {len(p)} {freq}s; the typical (median) change was "
                    f"{p.median():+.1f}%.")
    if partial:
        text.append(f"The data covers only part of {' and '.join(_label(q, freq) for q in partial)}, so "
                    f"{'it was' if len(partial) == 1 else 'they were'} left out.")
    if (~ok).sum():
        text.append(f"{int((~ok).sum()):,} rows with no date{' or no ' + vcol if vcol else ''} were left out.")
    name, labels = _tab(s.index, freq)
    table = pd.DataFrame({name: labels, what: s.round(2).to_numpy(), "compared with": prev.round(2).to_numpy(),
                          "change": chg.round(2).to_numpy(), "% change": pct.round(1).to_numpy()}).iloc[lag:]
    if len(table) > 30:
        table = table.tail(30)
        text[1] = text[1][:-1] + " (the table shows the last 30)."
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(len(p)), p.to_numpy(), color=np.where(p.to_numpy() >= 0, "#55a868", "#d93025"))
    step = max(1, len(p) // 12)
    ax.set_xticks(range(0, len(p), step), _tab(p.index, freq)[1][::step], rotation=45, ha="right")
    ax.axhline(0, color="#0d0d0d", lw=0.8)
    ax.set_ylabel("% change")
    ax.set_title(f"% change in {what} vs {than}")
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
