"""Correlation of two number columns: r, p value, scatter chart and the strength in plain words."""
import math
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "correlation_pair",
    "title": "Correlation of two columns",
    "description": "Measures how strongly two number columns move together, e.g. rainfall and harvest, "
                   "with a scatter chart and the strength in plain words.",
    "examples": [
        "is there a link between rainfall and harvest",
        "do older patients have higher blood pressure",
        "does the price go up when fewer items are sold",
        "how related are math and reading scores",
        "correlation between distance from school and attendance",
        "when one number rises does the other rise too",
        "scatter plot of discount against sales amount",
        "are age and weight connected",
    ],
    "params": {
        "x": {"kind": "numeric", "required": True, "help": "first number column"},
        "y": {"kind": "numeric", "required": True, "help": "second number column"},
        "method": {"kind": "choice", "choices": ["pearson", "spearman"], "required": False, "default": "pearson",
                   "help": "pearson for straight-line links, spearman for any steady rise or fall"},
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


def _strength(r):
    a = abs(r)
    return "no real" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.5 else "strong" if a < 0.7 else "very strong"


def run(df, **params):
    p = _settings(params)
    x, y, method = p["x"], p["y"], p["method"]
    if x == y:
        raise ValueError("Pick two different columns; a column always matches itself.")
    both = pd.DataFrame({"x": _numeric(df, x), "y": _numeric(df, y)}).dropna()
    n, dropped = len(both), len(df) - len(both)
    if n < 3:
        raise ValueError(f"Only {n} rows have both '{x}' and '{y}' filled in; at least 3 are needed.")
    if both["x"].nunique() < 2 or both["y"].nunique() < 2:
        raise ValueError("One of the columns has the same value in every row, so no link can be measured.")
    xs, ys = (both["x"], both["y"]) if method == "pearson" else (both["x"].rank(), both["y"].rank())
    r = float(np.corrcoef(xs.to_numpy(), ys.to_numpy())[0, 1])
    t = math.inf if abs(r) >= 1 else r * math.sqrt((n - 2) / (1 - r * r))
    pv = _t_p(t, n - 2)  # Spearman uses the same t approximation

    word = _strength(r)
    sign = "" if abs(r) < 0.1 else " positive" if r > 0 else " negative"
    kind = "straight-line (Pearson)" if method == "pearson" else "rank (Spearman)"
    ptxt = "below 0.001" if pv < 0.001 else f"{pv:.3f}"
    sents = [f"The {kind} correlation between '{x}' and '{y}' is r = {r:.2f}, {'' if word == 'no real' else 'a '}{word}{sign} link.",
             "When one is higher, the other tends to be higher too." if r >= 0.1 else
             "When one is higher, the other tends to be lower." if r <= -0.1 else
             "Knowing one tells you almost nothing about the other.",
             f"The p value is {ptxt}, so " + ("this link is unlikely to be chance." if pv < 0.05 else "it could easily be chance."),
             f"Based on {n:,} rows" + (f"; {dropped:,} rows with a missing value were left out." if dropped else "."),
             "A correlation does not show that one causes the other."]
    table = pd.DataFrame({"value": pd.Series([n, dropped, method, round(r, 4), round(r * r, 4), "< 0.0001" if pv < 1e-4 else f"{pv:.4f}",
                                    "none" if word == "no real" else word + sign], dtype=object).to_numpy()},
                         index=pd.Index(["rows used", "rows left out", "method", "r", "r squared", "p value",
                                         "strength"], name="measure"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = both.sample(3000, random_state=0) if n > 3000 else both
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(pts["x"], pts["y"], s=8, alpha=0.4, color="#10a37f")
    if method == "pearson":
        b = ((both["x"] - both["x"].mean()) * (both["y"] - both["y"].mean())).sum() / ((both["x"] - both["x"].mean()) ** 2).sum()
        gx = np.array([both["x"].min(), both["x"].max()])
        ax.plot(gx, both["y"].mean() + b * (gx - both["x"].mean()), color="#d93025", label="trend line")
        ax.legend(fontsize=8)
    ax.set(xlabel=x, ylabel=y, title=f"{y} against {x}: r = {r:.2f}")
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
