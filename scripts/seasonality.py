"""seasonality: average of a number column by month of the year or by day of the week."""
import os
import sys
import warnings

import numpy as np
import pandas as pd

META = {
    "id": "seasonality",
    "title": "Seasonal pattern",
    "description": "Shows the average of a number column (or the number of rows) for each month of the year "
                   "or each day of the week, to find busy and quiet seasons or days.",
    "examples": [
        "which month has the highest sales", "are some days of the week busier than others",
        "is there a seasonal pattern in visits", "average rainfall by month of the year",
        "which weekday do we sell the most", "do patients wait longer on mondays",
        "what time of year is harvest biggest", "compare january to december on average",
    ],
    "params": {
        "date": {"kind": "date", "required": True, "help": "column with the dates"},
        "value": {"kind": "numeric", "required": False, "help": "number column; empty counts rows"},
        "by": {"kind": "choice", "required": False, "default": "month", "choices": ["month", "weekday"],
               "help": "group by month of the year or by day of the week"},
        "agg": {"kind": "choice", "required": False, "default": "mean", "choices": ["mean", "sum"],
                "help": "mean: average value per row; sum: average total per month or per day"},
    },
}
NAMES = {"month": ["January", "February", "March", "April", "May", "June", "July", "August", "September",
                   "October", "November", "December"],
         "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]}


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


def run(df, date=None, value=None, by="month", agg="mean"):
    dcol = _col(df, date, "the dates")
    by, agg = _choice(by, "by", ["month", "weekday"], "month"), _choice(agg, "agg", ["mean", "sum"], "mean")
    d = _dates(df, dcol)
    g = _grain(d)
    if g == "year" or (g == "month" and by == "weekday"):
        raise ValueError(f"'{dcol}' holds only whole {g}s, not exact days, so there is no "
                         f"{'month' if by == 'month' else 'day of the week'} to compare.")
    vcol = None if value is None or str(value).strip() == "" else _col(df, value, "the value")
    if vcol == dcol:
        raise ValueError("The value column must be different from the date column.")
    v = _nums(df, vcol) if vcol else pd.Series(1.0, index=df.index)
    ok = d.notna() & v.notna()
    if not ok.any():
        raise ValueError("There are no rows with both a date and a value.")
    d, v = d[ok], v[ok]
    unit = "day" if by == "weekday" else "month"
    if vcol and agg == "mean":  # average of the rows that fall in each month (or weekday)
        key = d.dt.month - 1 if by == "month" else d.dt.day_of_week
        g = v.groupby(key).agg(["mean", "size"])
        res, n, ncol = g["mean"], g["size"], "rows"
        what = f"average {vcol} per row"
    else:  # total (or count) per calendar month or day, then averaged over every one in the range
        per = d.dt.to_period("M" if by == "month" else "D")
        full = pd.period_range(per.min(), per.max(), freq=per.dt.freq)
        tot = v.groupby(per).sum().reindex(full, fill_value=0).drop(_partial(full, d))
        if tot.empty:
            raise ValueError("The dates cover less than one whole month; try by=weekday.")
        key = tot.index.month - 1 if by == "month" else tot.index.day_of_week
        g = tot.groupby(np.asarray(key)).agg(["mean", "size"])
        res, n, ncol = g["mean"], g["size"], f"{unit}s counted"
        what = f"average total {vcol} per {unit}" if vcol else f"average number of rows per {unit}"
    names = NAMES[by]
    res, n = res.reindex(range(len(names))), n.reindex(range(len(names)), fill_value=0)
    have = res.dropna()
    if len(have) < 2:
        raise ValueError(f"All the dates fall in one {'month' if by == 'month' else 'weekday'}, so there is "
                         "nothing to compare.")
    hi, lo, mid = have.idxmax(), have.idxmin(), have.mean()
    text = [f"{what.capitalize()}, by {'month of the year' if by == 'month' else 'day of the week'}, from "
            f"{int(ok.sum()):,} rows dated {d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}."]
    pc = lambda x: f"{x:.1f}%" if x < 10 else f"{x:.0f}%"
    rel = lambda x: f", {pc(abs(x - mid) / abs(mid) * 100)} {'above' if x >= mid else 'below'} the average {by}" if mid else ""
    text.append(f"Highest: {names[hi]} ({_fmt(have[hi])}{rel(have[hi])}); lowest: {names[lo]} "
                f"({_fmt(have[lo])}{rel(have[lo])}).")
    spread = (have.max() - have.min()) / abs(mid) * 100 if mid else 0
    text.append(f"The pattern is weak: every {by} is within {pc((have - mid).abs().max() / abs(mid) * 100)} of the "
                "average." if spread < 10 else f"The gap between the highest and lowest is {spread:.0f}% of the average.")
    absent = [names[i] for i in range(len(names)) if pd.isna(res[i])]
    if absent:
        text.append(f"No data for {', '.join(absent)}.")
    if by == "month" and 0 < n[n > 0].min() < 2 and ncol != "rows":
        text.append("Some months appear only once in the data, so a single unusual year can decide their value.")
    elif by == "month" and (d.max() - d.min()).days < 700:
        text.append("The data covers less than two years, so a month's figure mixes the season with any "
                    "overall rise or fall.")
    if len(df) > ok.sum():
        text.append(f"{len(df) - int(ok.sum()):,} rows with no date{' or no ' + vcol if vcol else ''} were left out.")
    table = pd.DataFrame({by: names, what: res.round(2).to_numpy(), ncol: n.to_numpy()})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar([x[:3] for x in names], res.fillna(0).to_numpy(), color="#3c66bf")
    ax.axhline(mid, color="#10a37f", ls="--", label="average")
    ax.set_title(what.capitalize() + (" by month" if by == "month" else " by weekday"))
    ax.legend()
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
