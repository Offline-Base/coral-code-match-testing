"""Compare a number column between two categories with Welch's t test (p value from numpy and math)."""
import math
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "compare_two_groups",
    "title": "Compare two groups",
    "description": "Tests whether a number column really differs between two categories, e.g. scores of girls "
                   "and boys, with the gap, a 95% range and a p value (Welch t test).",
    "examples": [
        "do irrigated plots yield more than rain-fed ones",
        "is there a real difference in scores between boys and girls",
        "do women wait longer than men",
        "compare average sales between the shop and the market stall",
        "is the gap in attendance between the two schools significant",
        "t test of blood pressure for referred versus not referred patients",
        "do coop members harvest more than non members or is it chance",
        "does the meals program raise reading scores",
    ],
    "params": {
        "value": {"kind": "numeric", "required": True, "help": "number column to compare"},
        "group": {"kind": "categorical", "required": True, "help": "column that holds the groups"},
        "a": {"kind": "str", "required": False, "default": None, "help": "first group (default: most common)"},
        "b": {"kind": "str", "required": False, "default": None, "help": "second group (default: next most common)"},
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


def _labels(s):
    """Category labels as text; whole numbers stored as floats (grade 2.0) read as 2."""
    if pd.api.types.is_float_dtype(s) and (s.dropna() % 1 == 0).all():
        s = s.astype("Int64")
    return s.astype(str).str.strip().where(s.notna())


def _betai(a, b, x):
    """Regularized incomplete beta I_x(a, b) by continued fraction (Numerical Recipes betacf)."""
    if x <= 0 or x >= 1:
        return 0.0 if x <= 0 else 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _betai(b, a, 1.0 - x)
    fix = lambda z: z if abs(z) > 1e-300 else 1e-300  # noqa: E731
    c, d = 1.0, 1.0 / fix(1.0 - (a + b) * x / (a + 1))
    h = d
    for m in range(1, 500):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d, c = 1.0 / fix(1.0 + num * d), fix(1.0 + num / c)
            h *= c * d
        if abs(c * d - 1.0) < 1e-15:
            break
    return h * math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a


def _t_p(t, df):
    """Two-sided p value of Student's t with df degrees of freedom."""
    return _betai(df / 2.0, 0.5, df / (df + t * t)) if math.isfinite(t) else 0.0


def _g(v):
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def run(df, **params):
    p = _settings(params)
    value, group = p["value"], p["group"]
    if value == group:
        raise ValueError("The number column and the group column must be different.")
    v = _numeric(df, value)
    if group not in df.columns:
        raise ValueError(f"There is no column called '{group}'.")
    data = pd.DataFrame({"v": v, "g": _labels(df[group])})
    dropped = int(data.isna().any(axis=1).sum())
    data = data.dropna()
    cats = list(data["g"].value_counts().index)
    if len(cats) < 2:
        raise ValueError(f"'{group}' has fewer than two groups with numbers in '{value}', so there is nothing to compare.")

    def pick(want):  # the exact label, else the one label that matches ignoring capitals
        if want is None or want in cats:
            return want
        if want.endswith(".0") and want[:-2].lstrip("-").isdigit() and want[:-2] in cats:
            return want[:-2]  # grade 2.0 typed for grade 2
        m = [c for c in cats if c.lower() == want.lower()]
        if len(m) > 1:
            raise ValueError(f"'{want}' matches {' and '.join(m)} in '{group}'; type the exact spelling.")
        if not m:
            raise ValueError(f"'{want}' is not a group in '{group}'; it has: {', '.join(cats[:15])}.")
        return m[0]

    a, b, note = pick(p["a"]), pick(p["b"]), ""
    if a is None or b is None:
        rest = [c for c in cats if c not in (a, b)]
        a, b = (a, rest[0]) if a else (rest[0], b) if b else (rest[0], rest[1])
        if len(cats) > 2:
            note = (f"'{group}' has {len(cats)} groups, so " + ("the most common were used" if p["a"] is None and p["b"] is None
                    else "the most common other group was used") + "; name both groups to compare others.")
    if a == b:
        raise ValueError("Pick two different groups to compare.")
    x1, x2 = data.loc[data["g"] == a, "v"].to_numpy(), data.loc[data["g"] == b, "v"].to_numpy()
    n1, n2 = len(x1), len(x2)
    if n1 < 2 or n2 < 2:
        raise ValueError(f"Each group needs at least 2 numbers; '{a}' has {n1} and '{b}' has {n2}.")
    m1, m2, v1, v2 = x1.mean(), x2.mean(), x1.var(ddof=1), x2.var(ddof=1)
    se2 = v1 / n1 + v2 / n2
    if se2 == 0:
        raise ValueError("Every value inside each group is the same, so a t test cannot be run.")
    se, diff = math.sqrt(se2), m1 - m2
    dfw = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))  # Welch-Satterthwaite
    pv = _t_p(diff / se, dfw)
    lo, hi = 0.0, 1e4  # bisection for the t whose two-sided p is 0.05, for the 95% range
    for _ in range(100):
        lo, hi = ((lo + hi) / 2, hi) if _t_p((lo + hi) / 2, dfw) > 0.05 else (lo, (lo + hi) / 2)
    half = (lo + hi) / 2 * se

    ptxt = "below 0.001" if pv < 0.001 else f"{pv:.3f}"
    gap = abs(diff)
    sents = [f"Average '{value}' is {_g(m1)} for '{a}' ({n1:,} rows) and {_g(m2)} for '{b}' ({n2:,} rows).",
             f"'{a if diff >= 0 else b}' is higher by {_g(gap)}; the true gap is likely between {_g(gap - half)} "
             f"and {_g(gap + half)} (95% range)" + (", which includes zero." if gap < half else "."),
             f"The p value is {ptxt} (Welch t test), so " + ("a gap this big is unlikely to be chance." if pv < 0.05
                                                  else "the gap could easily be chance.")]
    if note:
        sents.append(note)
    if dropped:
        sents.append(f"{dropped:,} rows with a missing number or group were left out.")
    table = pd.DataFrame({"count": [n1, n2], "mean": [m1, m2], "median": [np.median(x1), np.median(x2)],
                          "std": [math.sqrt(v1), math.sqrt(v2)]}, index=pd.Index([a, b], name=group)).round(4)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot([x1, x2], showmeans=True)
    ax.set_xticks([1, 2], [a, b])
    ax.set(xlabel=group, ylabel=value, title=f"{value}: {a} vs {b} (p {'< 0.001' if pv < 0.001 else f'= {pv:.3f}'})")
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
