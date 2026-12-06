"""Distribution of one numeric column: chart plus mean, median and skew."""
import math
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "histogram",
    "title": "Histogram of a column",
    "description": "Shows how the values of one number column are spread out, as a bar chart, "
                   "with the average, the middle value and whether the values lean to one side.",
    "examples": [
        "show me the distribution of ages",
        "histogram of revenue",
        "how are the maths scores spread out",
        "what does the rainfall look like, are most values low or high",
        "plot how long people wait",
        "are the yields skewed",
        "frequency chart of patient weight",
        "spread of order sizes",
    ],
    "params": {
        "column": {"kind": "numeric", "required": True, "help": "number column to chart"},
        "bins": {"kind": "int", "required": False, "default": 20, "help": "how many bars"},
    },
}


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


def _as_numeric(df, name):
    if name not in df.columns:
        raise ValueError(f"There is no column called '{name}'.")
    s = df[name]
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    conv = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0 or conv.notna().sum() < 0.9 * s.notna().sum():
        raise ValueError(f"'{name}' does not hold numbers, so it cannot be drawn as a histogram.")
    return conv


def _fmt(x, scale, whole=False):
    if whole and float(x).is_integer():  # whole-number column (age, grade): no decimals
        return f"{x:,.0f}"
    a = abs(scale)  # one number of decimals for the whole column
    return f"{x:,.0f}" if a >= 1000 else f"{x:,.1f}" if a >= 10 else f"{x:,.2f}" if a >= 0.1 else f"{x:.3g}"


def skewness(x):
    """Sample skewness, adjusted Fisher-Pearson G1 (the formula pandas and Excel's SKEW use)."""
    n = len(x)
    if n < 3:
        return float("nan")
    d = x - x.mean()
    m2, m3 = np.mean(d ** 2), np.mean(d ** 3)
    if m2 == 0:
        return float("nan")
    return math.sqrt(n * (n - 1)) / (n - 2) * m3 / m2 ** 1.5


def run(df, **params):
    p = _settings(params)
    if not 2 <= p["bins"] <= 100:
        raise ValueError("'bins' must be between 2 and 100.")
    col = p["column"]
    s = _as_numeric(df, col)
    missing = int(s.isna().sum())
    x = s.dropna().to_numpy()
    if len(x) == 0:
        raise ValueError(f"'{col}' has no values.")
    mean, median = float(x.mean()), float(np.median(x))
    sc = max(abs(float(x.min())), abs(float(x.max())))
    wh = bool(np.all(np.mod(x, 1) == 0))
    std = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
    sk = skewness(x)
    table = pd.DataFrame({"value": [len(x), missing, mean, median, std, x.min(),
                                    np.quantile(x, 0.25), np.quantile(x, 0.75), x.max(), sk]},
                         index=["count", "missing", "mean", "median", "std", "min", "25%", "75%",
                                "max", "skew"]).round(3)
    table.index.name = col

    sents = [f"{col} has {len(x)} values" + (f" ({missing} blank cells left out)" if missing else "")
             + f", from {_fmt(x.min(), sc, wh)} to {_fmt(x.max(), sc, wh)}."]
    sents.append(f"The average is {_fmt(mean, sc, wh)} and the middle value (median) is {_fmt(median, sc, wh)}.")
    if math.isnan(sk):
        sents.append("There are too few distinct values to judge the shape.")
    else:
        side = "right, with a long tail of high values" if sk > 0 else "left, with a long tail of low values"
        if abs(sk) < 0.5:
            shape = "roughly symmetric"
        elif abs(sk) < 1:
            shape = f"moderately skewed to the {side}"
        else:
            shape = f"strongly skewed to the {side}"
        sents.append(f"The skew is {round(sk, 2) + 0.0:.2f}, so the values are {shape}.")
        if abs(sk) >= 1:
            sents.append("With this much skew the median describes a typical value better than the average.")
    q1, q3, p1, p99 = np.quantile(x, [0.25, 0.75, 0.01, 0.99])
    near = (x <= max(q3 + 3 * (q3 - q1), p99)) & (x >= min(q1 - 3 * (q3 - q1), p1))  # chart range
    far = int((~near).sum())
    if far:
        sents.append(f"{far} extreme value(s) are left out of the chart, but not of the numbers.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    shown = x[near] if far else x
    bins = p["bins"]
    if np.all(np.mod(shown, 1) == 0) and shown.max() - shown.min() + 1 <= bins:
        bins = np.arange(shown.min() - 0.5, shown.max() + 1.5)  # whole numbers (grade 1..8): one bar each
    ax.hist(shown, bins=bins, color="#3c66bf", edgecolor="white")
    ax.axvline(mean, color="#0d0d0d", linestyle="--", linewidth=1.2, label=f"average {_fmt(mean, sc, wh)}")
    ax.axvline(median, color="#d93025", linestyle="-", linewidth=1.2, label=f"median {_fmt(median, sc, wh)}")
    ax.set(xlabel=col, ylabel="rows", title=f"Distribution of {col}")
    ax.legend()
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
