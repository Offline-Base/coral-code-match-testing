"""Percent of missing cells in every column within each category of one column."""
import math
import os
import sys

import numpy as np
import pandas as pd

META = {
    "id": "missing_by_group",
    "title": "Missing data by group",
    "description": "Shows what percent of each column is blank within each category of one column, e.g. "
                   "which district or school has the most gaps in its records.",
    "examples": [
        "which district has the most missing data",
        "are blanks more common in some villages than others",
        "missing values broken down by school",
        "does one region leave more fields empty",
        "percent of empty cells per category",
        "is the missing information concentrated in one group",
        "which sales channel has incomplete records",
        "compare data completeness across grades",
    ],
    "params": {
        "group": {"kind": "categorical", "required": True, "help": "column whose categories are compared"},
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


def run(df, **params):
    group = _settings(params)["group"]
    if group not in df.columns:
        raise ValueError(f"There is no column called '{group}'.")
    g = df[group]
    if pd.api.types.is_float_dtype(g) and (g.dropna() % 1 == 0).all():
        g = g.astype("Int64")  # grade 2.0 reads as 2
    k = g.nunique()
    if k > MAX_CATS:
        raise ValueError(f"'{group}' has {k} different values, too many to compare as groups (at most {MAX_CATS}).")
    if k < 1:
        raise ValueError(f"'{group}' is empty, so there are no groups to compare.")
    labels = g.astype(str).str.strip().where(g.notna()).fillna("(missing)")
    others = [c for c in df.columns if c != group]
    if not others:
        raise ValueError("The table has no other columns to check for blanks.")
    sizes = labels.value_counts()
    pct = (df[others].isna().groupby(labels).mean() * 100).loc[sizes.index]
    blank_cols = [c for c in others if df[c].isna().any()]
    n_group_missing = int(g.isna().sum())

    extra = []
    if n_group_missing:
        extra.append(f"{n_group_missing:,} rows have no '{group}' and are shown as '(missing)'.")
    low = pd.Series([s for s in sizes.index if s != "(missing)"], dtype=str)
    clash = low[low.str.lower().duplicated(keep=False)]
    if len(clash):
        extra.append(f"Some groups differ only in capital letters ({', '.join(sorted(clash)[:4])}); "
                     "they are kept apart here.")
    big = sizes.index[sizes >= 20] if (sizes >= 20).sum() >= 2 else sizes.index
    if len(big) < len(sizes):
        extra.append("Groups with fewer than 20 rows are in the table but left out of these comparisons.")
    if not blank_cols:
        sents = [f"No column other than '{group}' has a missing cell, so every {group} group is complete."]
        table = pd.DataFrame({"rows": sizes}).rename_axis(group)
    else:
        total = df[blank_cols].isna().to_numpy().mean() * 100
        cut = pct.loc[big, blank_cols]
        cell_rate = cut.mean(axis=1)
        worst, best = cell_rate.idxmax(), cell_rate.idxmin()
        sents = [f"{len(blank_cols)} of {len(others)} columns have blanks; across them {total:.1f}% of cells are missing.",
                 f"'{worst}' has the most gaps ({cell_rate[worst]:.1f}% of those cells) and '{best}' the fewest "
                 f"({cell_rate[best]:.1f}%)."]
        spread = (cut.max() - cut.min()).sort_values(ascending=False)
        for col in spread.index[:2 if len(extra) < 2 else 1]:
            if spread[col] >= 1:
                sents.append(f"'{col}' is missing most in '{cut[col].idxmax()}' ({cut[col].max():.1f}%) "
                             f"and least in '{cut[col].idxmin()}' ({cut[col].min():.1f}%).")
        table = pct[blank_cols].round(1)
        table.insert(0, "rows", sizes)
    sents += extra
    table = table.iloc[:MAX_CATS]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = pct[blank_cols] if blank_cols else pct
    fig, ax = plt.subplots(figsize=(1.5 + 0.8 * max(1, shown.shape[1]), 1.2 + 0.4 * shown.shape[0]))
    ax.imshow(shown.to_numpy(dtype=float), cmap="Reds", aspect="auto", vmin=0)
    ax.set_xticks(range(shown.shape[1]), shown.columns, rotation=45, ha="right")
    ax.set_yticks(range(shown.shape[0]), shown.index)
    if shown.size <= 300:
        for (r, c), val in np.ndenumerate(shown.to_numpy(dtype=float)):
            ax.text(c, r, f"{val:.0f}", ha="center", va="center", fontsize=7)
    ax.set(ylabel=group, title=f"% missing by {group}")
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
