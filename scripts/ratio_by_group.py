"""Ratio of two numeric totals for each category, e.g. yield per hectare per village."""
import os
import sys

import pandas as pd

META = {
    "id": "ratio_by_group",
    "title": "Ratio by group",
    "description": "Divides the total of one number column by the total of another for each "
                   "category, e.g. kilograms harvested per hectare in each village.",
    "examples": [
        "yield per hectare in each village",
        "revenue per unit sold by region",
        "average price per item for each product, total sales divided by units",
        "kilograms of fertilizer per hectare for every crop",
        "how much money per order unit does each channel bring",
        "harvest per hectare, irrigated versus not",
        "ratio of total yield to total land by season",
        "divide revenue by units for each category",
    ],
    "params": {
        "group": {"kind": "categorical", "required": True, "help": "column whose categories to compare"},
        "numerator": {"kind": "numeric", "required": True, "help": "number column on top of the ratio"},
        "denominator": {"kind": "numeric", "required": True, "help": "number column below the ratio"},
        "top": {"kind": "int", "required": False, "default": 20, "help": "how many groups to show"},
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
        raise ValueError(f"'{name}' does not hold numbers, so it cannot be part of a ratio.")
    return conv


def _fmt(x):
    a = abs(x)
    return f"{x:,.0f}" if a >= 100 else f"{x:,.1f}" if a >= 10 else f"{x:,.2f}" if a >= 0.1 else f"{x:.4g}"


def run(df, **params):
    p = _settings(params)
    if p["top"] < 1:
        raise ValueError("'top' must be at least 1.")
    if p["numerator"] == p["denominator"]:
        raise ValueError("Please pick two different number columns for the ratio.")
    if p["group"] in (p["numerator"], p["denominator"]):
        raise ValueError("Please pick a group column different from the number columns.")
    d = pd.DataFrame({"g": _as_category(df, p["group"]), "n": _as_numeric(df, p["numerator"]),
                      "d": _as_numeric(df, p["denominator"])})
    full = d.dropna()
    skipped = len(d) - len(full)
    if full.empty:
        raise ValueError("No row has values in all three columns.")
    t = full.groupby("g", observed=True).agg(rows=("n", "size"), numerator=("n", "sum"),
                                             denominator=("d", "sum"))
    zero = t.index[t["denominator"] == 0]
    t["ratio"] = t["numerator"] / t["denominator"].where(t["denominator"] != 0)
    t = t.sort_values("ratio", ascending=False)
    total_n, total_d = full["n"].sum(), full["d"].sum()
    if total_d == 0:
        raise ValueError(f"The total of '{p['denominator']}' is zero, so no ratio can be computed.")
    overall = total_n / total_d
    t.index.name = p["group"]
    t = t.rename(columns={"numerator": f"total {p['numerator']}", "denominator": f"total {p['denominator']}"})
    shown = t.head(min(p["top"], 29)).copy()
    shown.loc["All"] = [len(full), total_n, total_d, overall]
    shown = shown.round(4)
    shown["rows"] = shown["rows"].astype(int)

    per = f"{p['numerator']} per {p['denominator']}"
    sents = [f"{per} is total {p['numerator']} divided by total {p['denominator']} in each group; "
             f"over all {len(full)} rows it is {_fmt(overall)}"
             + (f" ({skipped} rows with a blank were left out)." if skipped else ".")]
    valid = t.dropna(subset=["ratio"])
    solid = valid[valid["rows"] >= 30] if (valid["rows"] >= 30).sum() >= 2 else valid  # tiny groups are shaky
    if len(solid) > 1:
        hi, lo = solid.index[0], solid.index[-1]
        r_hi, r_lo = solid.loc[hi, "ratio"], solid.loc[lo, "ratio"]
        sents.append(f"It is highest in '{hi}' ({_fmt(r_hi)}) and lowest in '{lo}' ({_fmt(r_lo)})"
                     + ("." if r_lo <= 0 else f", {r_hi / r_lo:.1f} times as much." if r_hi / r_lo >= 1.5
                        else f", {(r_hi / r_lo - 1) * 100:.1f}% higher."))
    if len(solid) < len(valid):
        sents.append(f"{len(valid) - len(solid)} group(s) with fewer than 30 rows were not ranked.")
    if len(zero):
        sents.append(f"{len(zero)} group(s) have a total {p['denominator']} of zero, so no ratio is shown.")
    if len(t) > len(shown) - 1:
        sents.append(f"The table shows the {len(shown) - 1} groups with the highest ratio.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot = valid.head(min(p["top"], 25)).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.35 * len(plot)))
    ax.barh([str(i) for i in plot.index], plot["ratio"], color="#3c66bf")
    ax.axvline(overall, color="#0d0d0d", linestyle="--", linewidth=1, label=f"all rows {_fmt(overall)}")
    ax.set(xlabel=per, ylabel=p["group"])
    ax.legend(loc="lower right")
    path = os.path.join(os.environ.get("EDA_OUT", "/tmp"), META["id"] + ".png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return {"text": " ".join(sents), "table": shown, "figure": path}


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
