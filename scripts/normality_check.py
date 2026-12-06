"""Normality check: skewness, kurtosis and a plain verdict on whether a column looks bell-shaped."""
import math
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "normality_check",
    "title": "Is it bell-shaped",
    "description": "Measures skewness and kurtosis of one number column and says in plain words "
                   "whether its values look like a normal, bell-shaped curve.",
    "examples": [
        "is the age data normally distributed",
        "does the price follow a bell curve",
        "check if the test scores are normal",
        "are the waiting times skewed",
        "how lopsided is the harvest distribution",
        "is this column symmetric or does it have a long tail",
        "can I treat body weight as roughly normal before a t test",
        "skewness and kurtosis of revenue",
    ],
    "params": {
        "column": {"kind": "numeric", "required": True, "help": "number column to check"},
    },
}


def _settings(params):
    spec, out = META["params"], {}
    extra = sorted(set(params) - set(spec))
    if extra:
        raise ValueError(f"Unknown setting: {', '.join(extra)}.")
    for k, p in spec.items():
        v, kind = params.get(k), p["kind"]
        if v is None or (isinstance(v, str) and not v.strip()):
            if p.get("required"):
                raise ValueError(f"Please choose the {p['help']} ('{k}').")
            v = p.get("default")
        elif kind in ("int", "float"):
            f = pd.to_numeric(str(v).strip(), errors="coerce")
            if not math.isfinite(f) or (kind == "int" and f != int(f)):
                raise ValueError(f"'{k}' must be a {'whole ' if kind == 'int' else ''}number, not '{v}'.")
            v = int(f) if kind == "int" else float(f)
        elif kind == "numeric_list":
            v = [c.strip() for c in v.split(",") if c.strip()] if isinstance(v, str) else [str(c) for c in v]
        else:
            v = str(v).strip()
            if kind == "choice" and v.lower() not in p["choices"]:
                raise ValueError(f"'{k}' must be one of {', '.join(p['choices'])}.")
            v = v.lower() if kind == "choice" else v
        out[k] = v
    return out


def _numeric(df, col):
    if col not in df.columns:
        raise ValueError(f"There is no column called '{col}'.")
    s = df[col]
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        conv = pd.to_numeric(s, errors="coerce")
        if s.notna().sum() == 0 or conv.notna().sum() < 0.9 * s.notna().sum():
            raise ValueError(f"Column '{col}' does not hold numbers.")
        s = conv
    return s.astype(float)


def run(df, **params):
    column = _settings(params)["column"]
    s = _numeric(df, column)
    x = s.dropna().to_numpy()
    n, missing = len(x), int(s.isna().sum())
    if n < 8:
        raise ValueError(f"Column '{column}' has only {n} numbers; at least 8 are needed to judge its shape.")
    mean, sd, median = float(x.mean()), float(x.std(ddof=1)), float(np.median(x))
    d = x - mean
    m2, m3, m4 = (d ** 2).mean(), (d ** 3).mean(), (d ** 4).mean()
    if m2 == 0:
        raise ValueError(f"Every value in '{column}' is the same, so it has no shape to check.")
    g1, g2 = m3 / m2 ** 1.5, m4 / m2 ** 2 - 3.0
    # Sample-adjusted skewness (G1) and excess kurtosis (G2), as in Excel and pandas.
    skew = g1 * math.sqrt(n * (n - 1)) / (n - 2)
    kurt = ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3))
    jb = n / 6.0 * (g1 ** 2 + g2 ** 2 / 4.0)  # Jarque-Bera: chi-square with 2 df, so p = exp(-jb/2)
    p = math.exp(-jb / 2.0)
    in1, in2 = float(np.mean(np.abs(d) <= sd) * 100), float(np.mean(np.abs(d) <= 2 * sd) * 100)

    side = "right (a few very high values)" if skew > 0 else "left (a few very low values)"
    bell = abs(skew) < 0.5 and abs(kurt) < 1
    if bell:
        verdict = f"'{column}' looks roughly bell-shaped: fairly symmetric, without unusual tails."
    elif abs(skew) >= 1:
        verdict = f"'{column}' is clearly not bell-shaped: it is lopsided, with a long tail to the {side}."
    elif abs(skew) >= 0.5:
        verdict = f"'{column}' is only roughly bell-shaped: somewhat lopsided, with a longer tail to the {side}."
    elif kurt >= 1:
        verdict = f"'{column}' is symmetric but has more extreme values than a bell curve (heavy tails)."
    else:
        verdict = f"'{column}' is symmetric but flatter than a bell curve, with fewer extreme values."
    ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    sents = [verdict,
             f"Skewness is {skew:.2f} (0 means symmetric) and excess kurtosis is {kurt:.2f} (0 matches a bell curve).",
             f"{in1:.0f}% of values lie within one standard deviation of the mean and {in2:.0f}% within two; "
             "a bell curve has 68% and 95%."]
    if p >= 0.05:
        sents.append(f"The Jarque-Bera test finds no clear departure from a bell curve ({ptxt}).")
    elif bell:
        sents.append(f"The Jarque-Bera test still flags small departures ({ptxt}), "
                     f"which is common with {n:,} values and rarely matters in practice.")
    else:
        sents.append(f"The Jarque-Bera test agrees that it is not bell-shaped ({ptxt}).")
    if missing:
        sents.append(f"{missing:,} missing cells were left out, leaving {n:,} values.")
    table = pd.DataFrame({"value": pd.Series([n, missing, round(mean, 4), round(median, 4), round(sd, 4), round(skew, 4),
                                    round(kurt, 4), round(in1, 1), round(in2, 1), round(jb, 2), "< 0.0001" if p < 1e-4 else f"{p:.4f}"], dtype=object).to_numpy()},
                         index=pd.Index(["count", "missing", "mean", "median", "std", "skewness", "excess kurtosis",
                                         "% within 1 std (bell: 68.3)", "% within 2 std (bell: 95.4)",
                                         "Jarque-Bera", "p value"], name="statistic"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(x, bins=min(50, max(10, int(math.sqrt(n)))), density=True, color="#7aa6c2", edgecolor="white")
    t = np.linspace(x.min(), x.max(), 200)
    ax.plot(t, np.exp(-(t - mean) ** 2 / (2 * sd ** 2)) / (sd * math.sqrt(2 * math.pi)),
            color="#d93025", label="bell curve with the same mean and spread")
    ax.set(xlabel=column, ylabel="density", title=f"Shape of {column}: skewness {skew:.2f}, kurtosis {kurt:.2f}")
    ax.legend(fontsize=8)
    return {"text": " ".join(sents), "table": table, "figure": _save(fig)}


def _save(fig):
    import matplotlib.pyplot as plt
    path = os.path.join(os.environ.get("EDA_OUT", "/tmp"), META["id"] + ".png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def _cli(args):
    if not args or args[0] in ("-h", "--help") or any("=" not in a for a in args[1:]):
        sys.exit(f"usage: python {META['id']}.py data.csv " + " ".join(f"{k}=..." for k in META["params"]))
    try:
        res = run(pd.read_csv(args[0]), **dict(a.split("=", 1) for a in args[1:]))
    except (ValueError, OSError) as e:
        sys.exit(f"Error: {e}")
    print(res["text"])
    if res["table"] is not None:
        print("\n" + res["table"].to_string())
    if res["figure"]:
        print(f"\nChart: {res['figure']}")


if __name__ == "__main__":
    _cli(sys.argv[1:])
