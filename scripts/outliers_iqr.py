"""Values of a numeric column outside 1.5 IQR of the quartiles: count and the rows."""
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "outliers_iqr",
    "title": "Find outliers",
    "description": "Finds unusually high or low values in a number column, those far outside the "
                   "middle half of the data (the 1.5 IQR rule), and lists the rows.",
    "examples": [
        "are there any outliers in revenue",
        "find unusual ages",
        "which orders are suspiciously large",
        "show me extreme waiting times",
        "any strange values in the weight column",
        "flag yields that are way too high or too low",
        "list the odd test scores",
        "detect abnormal rainfall readings",
    ],
    "params": {
        "column": {"kind": "numeric", "required": True, "help": "number column to check"},
        "k": {"kind": "float", "required": False, "default": 1.5,
              "help": "how many IQRs beyond the quartiles counts as an outlier"},
        "show": {"kind": "int", "required": False, "default": 20, "help": "how many outlier rows to list"},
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
        elif p["kind"] in ("int", "float"):
            try:
                v = int(str(v)) if p["kind"] == "int" else float(v)
            except ValueError:
                raise ValueError(f"'{k}' must be a number, not '{v}'.")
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
        raise ValueError(f"'{name}' does not hold numbers, so it cannot be checked for outliers.")
    return conv


def _fmt(x, scale, whole=False):
    if whole and float(x).is_integer():  # whole-number column (age, grade): no decimals
        return f"{x:,.0f}"
    a = abs(scale)  # one number of decimals for the whole column
    return f"{x:,.0f}" if a >= 1000 else f"{x:,.1f}" if a >= 10 else f"{x:,.2f}"


def run(df, **params):
    p = _settings(params)
    if not 0 < p["k"] <= 10:
        raise ValueError("'k' must be above 0 and at most 10; 1.5 is usual, 3 finds only extreme values.")
    if not 1 <= p["show"] <= 30:
        raise ValueError("'show' must be between 1 and 30.")
    col = p["column"]
    s = _as_numeric(df, col)
    missing = int(s.isna().sum())
    x = s.dropna()
    if len(x) < 4:
        raise ValueError(f"'{col}' needs at least 4 values to find outliers.")
    q1, q3 = float(x.quantile(0.25)), float(x.quantile(0.75))
    sc = max(abs(float(x.min())), abs(float(x.max())))
    wh = bool(np.all(np.mod(x, 1) == 0))
    iqr = q3 - q1
    low, high = q1 - p["k"] * iqr, q3 + p["k"] * iqr
    is_low, is_high = x < low, x > high
    n_low, n_high = int(is_low.sum()), int(is_high.sum())
    n_out = n_low + n_high

    sents = [f"The middle half of {col} lies between {_fmt(q1, sc, wh)} and {_fmt(q3, sc, wh)} (IQR {_fmt(iqr, sc, wh)})"
             + (f"; {missing} blank cells were left out." if missing else ".")]
    sents.append(f"Values below {_fmt(low, sc, wh)} or above {_fmt(high, sc, wh)} count as outliers ({p['k']:g} IQR rule).")
    if n_out == 0:
        sents.append(f"None of the {len(x)} values is an outlier.")
        table = None
    else:
        sents.append(f"{n_out} of {len(x)} values ({n_out / len(x) * 100:.1f}%) are outliers: "
                     f"{n_high} high and {n_low} low.")
        ends = []
        if n_high:
            ends.append(f"the highest is {_fmt(x.max(), sc, wh)}")
        if n_low:
            ends.append(f"the lowest is {_fmt(x.min(), sc, wh)}")
        sents.append(" and ".join(ends).capitalize() + ".")
        # Furthest from the normal range first; the index is the row number in the file's data.
        dist = (low - x).where(is_low, x - high)[is_low | is_high]
        order = dist.sort_values(ascending=False).index[:p["show"]]
        table = df.loc[order].copy()
        table.insert(0, "side", np.where(x[order] > high, "high", "low"))
        table.index.name = "row"
        if n_out > len(order):
            sents.append(f"The table lists the {len(order)} most extreme.")
    if iqr == 0:
        sents.append(f"At least half the values are exactly {_fmt(q1, sc, wh)}, so any other value counts as an outlier.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 2.8))
    inside = x[~(is_low | is_high)]
    jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(x))
    ax.scatter(inside, jitter[~(is_low | is_high).to_numpy()], s=6, color="#3c66bf", alpha=0.4, label="normal")
    ax.scatter(x[is_low | is_high], jitter[(is_low | is_high).to_numpy()], s=14, color="#d93025",
               label="outlier")
    for b in (low, high):
        ax.axvline(b, color="#0d0d0d", linestyle="--", linewidth=1)
    ax.set_yticks([])
    ax.set(xlabel=col, title=f"Outliers in {col} (dashed lines: limits)")
    if x.min() > 0 and x.max() / max(high, 1e-9) > 20:
        ax.set_xscale("log")
    ax.legend(loc="upper right")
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
