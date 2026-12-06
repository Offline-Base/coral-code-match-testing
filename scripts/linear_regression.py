"""Straight-line fit y = a + b x: slope, intercept, R squared, p value and a chart."""
import math
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "linear_regression",
    "title": "Straight-line prediction",
    "description": "Fits a straight line y = a + b x between two number columns: how much y changes per unit "
                   "of x, how well the line fits (R squared), and an optional prediction for one x value.",
    "examples": [
        "how much more harvest do I get per extra kilo of fertilizer",
        "predict the score from attendance",
        "fit a line of revenue against units sold",
        "if a patient is 60 what blood pressure would we expect",
        "regression of weight on age",
        "how much does each extra kilometre lower attendance",
        "draw a trend line and tell me the slope",
        "how well does rainfall explain yield",
    ],
    "params": {
        "x": {"kind": "numeric", "required": True, "help": "column that explains (the input, e.g. fertilizer)"},
        "y": {"kind": "numeric", "required": True, "help": "column to explain or predict (e.g. yield)"},
        "predict": {"kind": "float", "required": False, "default": None, "help": "an x value to predict y for"},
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


def _g(v):
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def run(df, **params):
    p = _settings(params)
    x, y, pv = p["x"], p["y"], p["predict"]
    if x == y:
        raise ValueError("Pick two different columns for x and y.")
    both = pd.DataFrame({"x": _numeric(df, x), "y": _numeric(df, y)}).dropna()
    n, dropped = len(both), len(df) - len(both)
    if n < 3:
        raise ValueError(f"Only {n} rows have both '{x}' and '{y}' filled in; at least 3 are needed.")
    xv, yv = both["x"].to_numpy(), both["y"].to_numpy()
    xm, ym = xv.mean(), yv.mean()
    sxx, sst = ((xv - xm) ** 2).sum(), ((yv - ym) ** 2).sum()
    if sxx == 0:
        raise ValueError(f"'{x}' has the same value in every row, so no line can be fitted.")
    if sst == 0:
        raise ValueError(f"'{y}' has the same value in every row, so there is nothing to explain.")
    b = ((xv - xm) * (yv - ym)).sum() / sxx  # least squares
    a = ym - b * xm
    ssr = ((yv - a - b * xv) ** 2).sum()
    r2 = 1.0 - ssr / sst
    s2 = ssr / (n - 2)
    se_b, se_a = math.sqrt(s2 / sxx), math.sqrt(s2 * (1.0 / n + xm * xm / sxx))
    t_b = b / se_b if se_b > 0 else math.inf
    t_a = a / se_a if se_a > 0 else math.copysign(math.inf, a) if a else 0.0
    p_b, p_a = _t_p(t_b, n - 2), _t_p(t_a, n - 2)

    ptxt = "below 0.001" if p_b < 0.001 else f"{p_b:.3f}"
    sents = [f"The best straight line is {y} = {_g(a)} {'+' if b >= 0 else '-'} {_g(abs(b))} times {x}.",
             f"Each extra 1 of '{x}' goes with {_g(abs(b))} {'more' if b >= 0 else 'less'} '{y}' on average.",
             f"R squared is {r2:.2f}: '{x}' explains about {r2 * 100:.0f}% of the ups and downs in '{y}'"
             + (", so the line is a rough guide only." if r2 < 0.3 else "."),
             f"The slope's p value is {ptxt}, so " + ("the link is unlikely to be chance." if p_b < 0.05
                                                      else "the slope could easily be chance.")]
    if pv is not None:
        guess = a + b * pv
        sents.append(f"At {x} = {_g(pv)} the line predicts {y} of about {_g(guess)}"
                     + (f", but that is outside the data's range ({_g(xv.min())} to {_g(xv.max())}), so treat it with care."
                        if pv < xv.min() or pv > xv.max() else "."))
    sents.append(f"Based on {n:,} rows" + (f"; {dropped:,} rows with a missing value were left out." if dropped else "."))
    table = pd.DataFrame({"estimate": [a, b], "std_error": [se_a, se_b], "t": [t_a, t_b],
                          "p_value": ["< 0.0001" if q < 1e-4 else f"{q:.4f}" for q in (p_a, p_b)]},
                         index=pd.Index(["intercept (a)", f"slope (b, per 1 {x})"], name="term"))
    table = table.round({"estimate": 6, "std_error": 6, "t": 3})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = both.sample(3000, random_state=0) if n > 3000 else both
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(pts["x"], pts["y"], s=8, alpha=0.4, color="#10a37f")
    gx = np.array([min(xv.min(), pv if pv is not None else xv.min()), max(xv.max(), pv if pv is not None else xv.max())])
    ax.plot(gx, a + b * gx, color="#d93025", label=f"{y} = {_g(a)} {'+' if b >= 0 else '-'} {_g(abs(b))} x {x}")
    if pv is not None:
        ax.plot([pv], [guess], "o", color="#d93025", markersize=8, label="prediction")
    ax.set(xlabel=x, ylabel=y, title=f"{y} against {x}: R squared {r2:.2f}")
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
