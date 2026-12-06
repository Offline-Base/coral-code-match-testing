"""Spread of a numeric column across categories: box chart plus medians and IQRs."""
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "boxplot_by_group",
    "title": "Spread by group",
    "description": "Compares how a number column is spread within each category with a box chart: "
                   "the middle value, the middle half of values (IQR) and the range.",
    "examples": [
        "box plot of revenue by region",
        "compare the spread of maths scores across schools",
        "how do waiting times vary between districts",
        "range of yields for each crop",
        "which village has the most variable harvest",
        "distribution of patient age by diagnosis",
        "show attendance by grade as boxes",
        "is the price more spread out in some channels than others",
    ],
    "params": {
        "value": {"kind": "numeric", "required": True, "help": "number column to compare"},
        "group": {"kind": "categorical", "required": True, "help": "column whose categories to compare"},
        "top": {"kind": "int", "required": False, "default": 15, "help": "how many groups to show at most"},
    },
}

MAX_CATS = 50


def _settings(params):
    spec, out = META["params"], {}
    extra = sorted(set(params) - set(spec))
    if extra:
        raise ValueError(f"Unknown setting: {', '.join(extra)}.")
    for k, p in spec.items():
        v = params.get(k)
        if v is None or str(v) == "":
            if p.get("required"):
                raise ValueError(f"Please choose the {p['help']} ('{k}').")
            v = p.get("default")
        elif p["kind"] == "int":
            try:
                v = int(str(v))
            except ValueError:
                raise ValueError(f"'{k}' must be a whole number, not '{v}'.")
        out[k] = v
    return out


def _column(df, name):
    if name not in df.columns:
        raise ValueError(f"There is no column called '{name}'.")
    return df[name]


def _as_category(df, name):
    s = _column(df, name)
    if pd.api.types.is_float_dtype(s):
        nn = s.dropna()
        if len(nn) and (nn == nn.round()).all():
            s = s.astype("Int64")
    if s.nunique() > MAX_CATS:
        raise ValueError(f"'{name}' has {s.nunique()} different values, too many to use as categories.")
    return s


def _as_numeric(df, name):
    s = _column(df, name)
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    conv = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0 or conv.notna().sum() < 0.9 * s.notna().sum():
        raise ValueError(f"'{name}' does not hold numbers, so its spread cannot be compared.")
    return conv


def _fmt(x, scale, whole=False):
    if whole and float(x).is_integer():  # whole-number column (age, score): no decimals
        return f"{x:,.0f}"
    a = abs(scale)  # one number of decimals for the whole column
    return f"{x:,.0f}" if a >= 1000 else f"{x:,.1f}" if a >= 10 else f"{x:,.2f}"


def run(df, **params):
    p = _settings(params)
    if not 1 <= p["top"] <= 29:
        raise ValueError("'top' must be between 1 and 29.")
    if p["value"] == p["group"]:
        raise ValueError("Please pick a group column different from the number column.")
    d = pd.DataFrame({"g": _as_category(df, p["group"]), "v": _as_numeric(df, p["value"])}).dropna()
    skipped = len(df) - len(d)
    if d.empty:
        raise ValueError("No row has values in both columns.")
    q = d.groupby("g", observed=True)["v"]
    t = pd.DataFrame({"rows": q.size(), "median": q.median(), "Q1": q.quantile(0.25),
                      "Q3": q.quantile(0.75), "min": q.min(), "max": q.max()})
    t["IQR"] = t["Q3"] - t["Q1"]
    n_groups = len(t)
    t = t.sort_values("rows", ascending=False).head(p["top"])
    t = t.sort_index() if pd.api.types.is_numeric_dtype(d["g"]) else t.sort_values("median", ascending=False)
    t.index.name = p["group"]
    table = t[["rows", "median", "Q1", "Q3", "IQR", "min", "max"]].round(2)

    solid = t[t["rows"] >= 30] if (t["rows"] >= 30).sum() >= 2 else t
    v = p["value"]
    sc = float(d["v"].abs().max())
    wh = bool((d["v"] % 1 == 0).all())
    f = lambda x: _fmt(x, sc, wh)
    sents = [f"{v} across {n_groups} {p['group']} groups, from {len(d)} rows"
             + (f" ({skipped} with a blank were left out)" if skipped else "")
             + f"; the median over all rows is {f(d['v'].median())}."]
    among = f"Among the {len(t)} groups shown, the" if n_groups > len(t) else "The"
    if len(solid) >= 2:
        hi, lo = solid["median"].idxmax(), solid["median"].idxmin()
        wide, narrow = solid["IQR"].idxmax(), solid["IQR"].idxmin()
        if solid.loc[hi, "median"] == solid.loc[lo, "median"]:
            sents.append(f"{among} middle value (median) is {f(solid.loc[hi, 'median'])} in every group.")
        else:
            sents.append(f"{among} middle value (median) is highest in '{hi}' ({f(solid.loc[hi, 'median'])}) "
                         f"and lowest in '{lo}' ({f(solid.loc[lo, 'median'])}).")
        if solid.loc[wide, "IQR"] == solid.loc[narrow, "IQR"]:
            sents.append(f"The middle half of values (IQR) is {f(solid.loc[wide, 'IQR'])} wide in every group.")
        else:
            sents.append(f"The middle half of values (IQR) is widest in '{wide}' ({f(solid.loc[wide, 'IQR'])}) "
                         f"and narrowest in '{narrow}' ({f(solid.loc[narrow, 'IQR'])}).")
    if len(solid) < len(t):
        sents.append(f"{len(t) - len(solid)} group(s) with fewer than 30 rows are shown but not ranked.")
    if n_groups > len(t):
        sents.append(f"Only the {len(t)} largest of {n_groups} groups are shown.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = [d.loc[d["g"] == g, "v"].to_numpy() for g in t.index]
    fig, ax = plt.subplots(figsize=(max(5, 1.5 + 0.7 * len(t)), 4.5))
    ax.boxplot(data, tick_labels=[str(g) for g in t.index], flierprops={"markersize": 3})
    ax.tick_params(axis="x", rotation=40 if len(t) > 5 else 0)
    ax.set(xlabel=p["group"], ylabel=v, title=f"{v} by {p['group']}")
    q1, q3 = np.quantile(d["v"], [0.25, 0.75])
    if d["v"].max() > q3 + 10 * (q3 - q1) > 0:
        ax.set_yscale("symlog")
        sents.append("The chart uses a log scale because a few values are very large.")
    path = os.path.join(os.environ.get("EDA_OUT", "/tmp"), META["id"] + ".png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return {"text": " ".join(sents), "table": table, "figure": path}


def _cli():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help") or not all("=" in a for a in args[1:]):
        sys.exit(f"usage: python {META['id']}.py data.csv " + " ".join(f"{k}=..." for k in META["params"]))
    try:
        res = run(pd.read_csv(args[0]), **dict(a.split("=", 1) for a in args[1:]))
    except (ValueError, OSError) as e:
        sys.exit(f"Error: {e}")
    print(res["text"] + ("\n\n" + res["table"].to_string() if res["table"] is not None else "")
          + (f"\n\nChart: {res['figure']}" if res["figure"] else ""))


if __name__ == "__main__":
    _cli()
