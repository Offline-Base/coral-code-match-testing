"""Chi-square test: are two category columns related? p value from the incomplete gamma function."""
import math
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "chi_square",
    "title": "Are two categories related",
    "description": "Tests whether two category columns are linked, e.g. whether the outcome depends on the "
                   "district, with a chi-square test, a p value and the strength of the link.",
    "examples": [
        "does the outcome depend on the district",
        "is crop choice related to the village",
        "are boys and girls spread differently across schools",
        "is the payment channel linked to the region",
        "chi square test between gender and meals program",
        "do coop members irrigate more often or is it chance",
        "is there a relationship between sex and diagnosis",
        "are these two categories independent",
    ],
    "params": {
        "first": {"kind": "categorical", "required": True, "help": "first category column"},
        "second": {"kind": "categorical", "required": True, "help": "second category column"},
    },
}

MAX_CATS = 30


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


def _category(df, col):
    if col not in df.columns:
        raise ValueError(f"There is no column called '{col}'.")
    s = df[col]
    if pd.api.types.is_float_dtype(s) and (s.dropna() % 1 == 0).all():
        s = s.astype("Int64")  # grade 2.0 reads as 2
    k = s.nunique()
    if k > MAX_CATS:
        raise ValueError(f"'{col}' has {k} different values, too many to use as categories (at most {MAX_CATS}).")
    return s


def _chi2_p(stat, dof):
    """Upper tail of chi-square: Q(dof/2, stat/2), by series or continued fraction (Numerical Recipes)."""
    a, x = dof / 2.0, stat / 2.0
    if x <= 0:
        return 1.0
    front = math.exp(a * math.log(x) - x - math.lgamma(a))
    if x < a + 1:
        term = total = 1.0 / a
        for i in range(1, 2000):
            term *= x / (a + i)
            total += term
            if term < total * 1e-16:
                break
        return max(0.0, 1.0 - total * front)
    fix = lambda z: z if abs(z) > 1e-300 else 1e-300  # noqa: E731
    b = x + 1 - a
    c, d = 1e300, 1.0 / b
    h = d
    for i in range(1, 2000):
        an, b = -i * (i - a), b + 2
        d, c = 1.0 / fix(an * d + b), fix(b + an / c)
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return front * h


def run(df, **params):
    p = _settings(params)
    c1, c2 = p["first"], p["second"]
    if c1 == c2:
        raise ValueError("Pick two different columns.")
    s1, s2 = _category(df, c1), _category(df, c2)
    keep = s1.notna() & s2.notna()
    obs = pd.crosstab(s1[keep], s2[keep])
    if obs.shape[0] < 2 or obs.shape[1] < 2:
        raise ValueError("Each column needs at least two different values with data in the other column.")
    O = obs.to_numpy(dtype=float)
    n = O.sum()
    E = O.sum(axis=1, keepdims=True) * O.sum(axis=0, keepdims=True) / n
    stat = float(((O - E) ** 2 / E).sum())
    dof = (O.shape[0] - 1) * (O.shape[1] - 1)
    pv = _chi2_p(stat, dof)
    v = math.sqrt(stat / (n * (min(O.shape) - 1)))  # Cramer's V
    word = "very weak" if v < 0.1 else "weak" if v < 0.3 else "moderate" if v < 0.5 else "strong"
    i, j = np.unravel_index(np.argmax((O - E) / np.sqrt(E)), O.shape)

    ptxt = "below 0.001" if pv < 0.001 else f"{pv:.3f}"
    sents = [f"Chi-square is {stat:.1f} with {dof} degree{'s' if dof > 1 else ''} of freedom and the p value is {ptxt}, using {int(n):,} rows.",
             (f"So '{c1}' and '{c2}' look related: the mix of {c2} differs between {c1} groups more than chance would explain."
              if pv < 0.05 else f"So there is no clear sign that '{c1}' and '{c2}' are related; the differences could be chance."),
             f"The strength of the link (Cramer's V) is {v:.2f}, {word}."]
    if pv < 0.05:
        sents.append(f"The biggest surprise is {c1} '{obs.index[i]}' with {c2} '{obs.columns[j]}': "
                     f"{int(O[i, j]):,} rows where about {E[i, j]:,.0f} would be expected if they were unrelated.")
    if (E < 5).mean() > 0.2:
        sents.append("More than a fifth of the combinations are rare (expected under 5), so the p value is only rough.")
    if (~keep).sum():
        sents.append(f"{int((~keep).sum()):,} rows with a blank in either column were left out.")
    table = obs.copy()
    table["Total"] = obs.sum(axis=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    share = obs.div(obs.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(7, 1.5 + 0.35 * len(share)))
    left = np.zeros(len(share))
    for k, col in enumerate(share.columns):
        ax.barh([str(r) for r in share.index], share[col], left=left, label=str(col), color=plt.cm.tab20(k % 20))
        left += share[col].to_numpy()
    ax.set(xlabel=f"% of each {c1} group", ylabel=c1, xlim=(0, 100), title=f"{c2} within each {c1} (p {'< 0.001' if pv < 0.001 else f'= {pv:.3f}'})")
    ax.legend(title=c2, fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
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
