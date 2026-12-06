"""Percent of rows meeting a condition, within each category of a group column."""
import os
import sys

import pandas as pd

META = {
    "id": "threshold_rate",
    "title": "Rate meeting a condition",
    "description": "For each category, the percent of rows that meet a condition, e.g. the share "
                   "of patients with a fever above 38 in each district.",
    "examples": [
        "what percent of patients had a fever over 38 in each district",
        "share of students scoring below 50 in maths per school",
        "which region has the most orders over 1000",
        "percent of farms with yield under 1000 kg by village",
        "how many children were referred, as a rate for each district",
        "proportion of pupils with attendance below 80 percent by grade",
        "rate of discounted sales in every channel",
        "in each crop, how often was rainfall less than 500",
    ],
    "params": {
        "column": {"kind": "any", "required": True, "help": "column the condition is about"},
        "op": {"kind": "choice", "required": True, "choices": [">", ">=", "<", "<=", "==", "!="],
               "help": "comparison to make"},
        "value": {"kind": "str", "required": True, "help": "value to compare with"},
        "group": {"kind": "categorical", "required": True, "help": "column whose categories to compare"},
    },
}

MAX_CATS = 50
ALIASES = {"gt": ">", "ge": ">=", "lt": "<", "le": "<=", "eq": "==", "=": "==", "ne": "!=", "<>": "!="}
WORDS = {">": "above", ">=": "at least", "<": "below", "<=": "at most", "==": "equal to", "!=": "not equal to"}
DATE_WORDS = {">": "after", ">=": "on or after", "<": "before", "<=": "on or before"}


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
        elif p["kind"] == "choice":
            v = ALIASES.get(str(v).strip().lower(), str(v).strip().lower())
            if v not in p["choices"]:
                raise ValueError(f"'{k}' must be one of {', '.join(p['choices'])}.")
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


def _compare(s, op, value, name):
    present = s.notna().sum()  # compare as numbers, else dates, else text
    num = s.astype(float) if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) \
        else pd.to_numeric(s, errors="coerce")
    if present and num.notna().sum() >= 0.9 * present:
        try:
            return num, float(value)
        except ValueError:
            raise ValueError(f"'{name}' holds numbers, so the value must be a number, not '{value}'.")
    dates = pd.to_datetime(s, errors="coerce", format="mixed")
    if present and dates.notna().sum() >= 0.9 * present:
        target = pd.to_datetime(value, errors="coerce")
        if pd.isna(target):
            raise ValueError(f"'{name}' holds dates, so the value must be a date like 2024-06-30.")
        return dates, target
    if op not in ("==", "!="):
        raise ValueError(f"'{name}' holds text, so only == or != can be used with it.")
    text = s.astype("string").str.strip()
    v = str(value).strip()
    if not (text == v).any():
        near = sorted(set(text.dropna()[text.dropna().str.lower() == v.lower()]))
        hint = f" Did you mean {', '.join(repr(x) for x in near)}? Capital letters differ." if near else \
            f" Values include: {', '.join(repr(x) for x in text.dropna().unique()[:6])}."
        raise ValueError(f"'{v}' never appears in '{name}'.{hint}")
    return text, v


def run(df, **params):
    p = _settings(params)
    if p["column"] == p["group"]:
        raise ValueError("Please pick a group column different from the condition column.")
    g = _as_category(df, p["group"])
    s, target = _compare(_column(df, p["column"]), p["op"], p["value"], p["column"])
    keep = s.notna() & g.notna()
    skipped = int((~keep).sum())
    if keep.sum() == 0:
        raise ValueError("No row has values in both columns.")
    s, g = s[keep], g[keep]
    hit = {">": s > target, ">=": s >= target, "<": s < target, "<=": s <= target,
           "==": s == target, "!=": s != target}[p["op"]].astype(int)
    t = hit.groupby(g, observed=True).agg(rows="size", meeting="sum")
    t["percent"] = (t["meeting"] / t["rows"] * 100).round(1)
    t = t.sort_values("percent", ascending=False)
    t.index.name = p["group"]
    overall = hit.mean() * 100
    shown = t.head(29).copy()  # plus the All row: 30 at most
    shown.loc["All"] = [len(hit), int(hit.sum()), round(overall, 1)]

    words = dict(WORDS, **DATE_WORDS) if isinstance(target, pd.Timestamp) else WORDS
    cond = f"{p['column']} {words[p['op']]} {p['value']}"
    sents = [f"Overall {overall:.1f}% of rows ({int(hit.sum())} of {len(hit)}) have {cond}"
             + (f"; {skipped} rows with a blank were left out." if skipped else ".")]
    solid = t[t["rows"] >= 30] if (t["rows"] >= 30).sum() >= 2 else t  # tiny groups give shaky rates
    if len(solid) > 1:
        hi, lo = solid.iloc[0], solid.iloc[-1]
        sents.append(f"The rate is highest in '{solid.index[0]}' ({hi.percent}%, {int(hi.meeting)} of {int(hi.rows)}) "
                     f"and lowest in '{solid.index[-1]}' ({lo.percent}%, {int(lo.meeting)} of {int(lo.rows)}).")
    if len(solid) < len(t):
        sents.append(f"{len(t) - len(solid)} group(s) with fewer than 30 rows were not ranked.")
    if len(t) > 29:
        sents.append("The table shows the 29 groups with the highest rates.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot = t.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.35 * len(plot)))
    ax.barh([str(i) for i in plot.index], plot["percent"], color="#3c66bf")
    ax.axvline(overall, color="#0d0d0d", linestyle="--", linewidth=1, label=f"all rows {overall:.1f}%")
    ax.set(xlabel=f"% of rows with {cond}", ylabel=p["group"])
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
