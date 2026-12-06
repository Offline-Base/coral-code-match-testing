"""top_categories_over_time: the top K categories by a number total, followed per period on a line chart."""
import os
import sys
import warnings

import numpy as np
import pandas as pd

META = {
    "id": "top_categories_over_time",
    "title": "Top categories over time",
    "description": "Finds the biggest few categories of a column by a number total (or by row count) and "
                   "shows how each one moved per month, week, quarter or year.",
    "examples": [
        "how did revenue for our top products change each month", "top 5 diagnoses over time",
        "which regions are growing fastest", "monthly sales of the best selling items",
        "compare the main crops season by season", "trend of the biggest districts by visits",
        "show the leading categories over the years", "which product led each quarter",
    ],
    "params": {
        "date": {"kind": "date", "required": True, "help": "column with the dates"},
        "group": {"kind": "categorical", "required": True, "help": "category column to rank and follow"},
        "value": {"kind": "numeric", "required": False, "help": "number column to add up; empty counts rows"},
        "k": {"kind": "int", "required": False, "default": 5, "help": "how many top categories to show"},
        "freq": {"kind": "choice", "required": False, "default": "month",
                 "choices": ["week", "month", "quarter", "year"], "help": "length of each period"},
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

def _isnum(c):
    try:
        float(c)
        return True
    except ValueError:
        return False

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


def run(df, date=None, group=None, value=None, k=5, freq="month"):
    dcol, gcol = _col(df, date, "the dates"), _col(df, group, "the categories")
    if gcol == dcol:
        raise ValueError("The category column must be different from the date column.")
    freq, k = _choice(freq, "freq", ["week", "month", "quarter", "year"], "month"), _num(k, "k", 1, 12, default=5)
    d, g = _dates(df, dcol), df[gcol]
    freq, note = _fit_freq(freq, d, dcol, ORDER)
    if pd.api.types.is_float_dtype(g):
        whole = bool(np.all(g.dropna() == np.round(g.dropna())))
        if not whole and g.nunique() > 20:
            raise ValueError(f"'{gcol}' is a measurement with many different values, not a category.")
        if whole:  # 3.0 is the category "3"; 0.5 stays 0.5, never rounded into a neighbour
            g = g.astype("Int64")
    vcol = None if value is None or str(value).strip() == "" else _col(df, value, "the value to add up")
    if vcol is not None and vcol in (dcol, gcol):
        raise ValueError("The value column must be different from the date and category columns.")
    v = _nums(df, vcol) if vcol else pd.Series(1.0, index=df.index)
    what = f"total {vcol}" if vcol else "number of rows"
    ok = d.notna() & g.notna() & v.notna()
    if not ok.any():
        raise ValueError("There are no rows with a date, a category and a value.")
    d, g, v = d[ok], g[ok].astype(str), v[ok]
    tot = v.groupby(g).sum().sort_values(ascending=False)
    top = list(tot.index[:k])
    per = d.dt.to_period(FREQS[freq])
    full = pd.period_range(per.min(), per.max(), freq=FREQS[freq])
    pv = v[g.isin(top)].groupby([per[g.isin(top)], g[g.isin(top)]]).sum().unstack(fill_value=0)
    pv = pv.reindex(index=full, columns=top, fill_value=0)
    partial = _partial(full, d)
    whole = pv.drop(partial)
    nm = {c: f"{gcol} {c}" if _isnum(c) else c for c in top}  # "grade 6", not a bare "6"
    share = tot[top] / tot.sum() * 100 if tot.sum() else tot[top] * np.nan
    pc = lambda x: "under 1%" if 0 < x < 1 else f"{x:.0f}%"
    text = [note, (f"All {len(tot)} values of '{gcol}'" if len(tot) <= k else f"The top {len(top)} of {len(tot)} "
             f"values of '{gcol}'") + f" by {what}, per {freq} from {_label(full[0], freq)} to {_label(full[-1], freq)}."]
    text.append("Overall: " + "; ".join(f"{nm[c]}: {_fmt(tot[c])} ({pc(share[c])})" for c in top) + ".")
    lead = whole[whole.sum(axis=1) > 0].idxmax(axis=1).value_counts()
    if len(top) > 1 and len(lead):
        text.append(f"{nm[lead.index[0]]} was the largest in {lead.iloc[0]} of {int(lead.sum())} {freq}s.")
    h = len(whole) // 2
    if len(top) > 1 and h >= 2:
        a, b = whole.iloc[:h].mean(), whole.iloc[-h:].mean()
        gr = ((b - a) / a.where(a > 0) * 100).dropna()
        if len(gr) > 1:
            up, dn = gr.idxmax(), gr.idxmin()
            best, worst = ("grew most", "grew least") if gr[dn] > 0 else ("fell least", "fell most") \
                if gr[up] < 0 else ("did best", "did worst")
            text.append(f"Comparing the later half of the {freq}s with the earlier half, {nm[up]} {best} "
                        f"({gr[up]:+.0f}%) and {nm[dn]} {worst} ({gr[dn]:+.0f}%).")
    if partial:
        text.append(f"The data covers only part of {' and '.join(_label(p, freq) for p in partial)}, so "
                    f"{'its totals look' if len(partial) == 1 else 'their totals look'} low.")
    if (~ok).sum():
        need = ["date", gcol] + ([vcol] if vcol else [])
        text.append(f"{int((~ok).sum()):,} rows with no {', no '.join(need[:-1])} or no {need[-1]} were left out.")
    name, labels = _tab(full, freq)
    table = (pv.round(2) if vcol else pv.astype(int)).reset_index(drop=True).rename(columns=nm)
    table.insert(0, name, labels)
    table.columns.name = None
    if len(table) > 30:
        table = table.tail(30)
        text[1] = text[1][:-1] + " (the table shows the last 30)."
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in top:
        ax.plot(full.start_time, pv[c].to_numpy(), marker="o" if len(full) <= 40 else None, ms=3, label=nm[c])
    ax.set_title(f"{what.capitalize()} per {freq} for the top {len(top)} '{gcol}'")
    ax.legend(fontsize=8, ncol=2 if len(top) > 6 else 1)
    return {"text": " ".join(x[0].upper() + x[1:] for x in text if x), "table": table, "figure": _save(fig)}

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
