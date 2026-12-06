"""EDA router core: rank scripts for a request vector, then fill the chosen script's params.

No model here: it takes vectors made by EmbeddingGemma-2 (on the board) and does numpy and
string work only, so the same code runs on the board and, for analysis, on the Mac.

Script ranking: cosine between the request and each library text (description + examples),
aggregated per script (max, or mean of the best two).
Column filling: each column gets a score = cosine(request, column text) + lexical match of its
name in the request + a bonus when one of its category values appears in the request. Params are
filled greedily, best compatible column first, never reusing a column.
"""
from __future__ import annotations

import difflib, importlib.util, re
from pathlib import Path

import numpy as np
import pandas as pd


def load_library(scripts_dir):
    mods = {}
    for p in sorted(Path(scripts_dir).glob("*.py")):
        spec = importlib.util.spec_from_file_location(f"eda_{p.stem}", p)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        mods[m.META["id"]] = m
    return mods


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def rank_scripts(q, lib_vecs, lib_ids, agg="max", desc_mask=None, desc_weight=1.0):
    """Return [(script_id, score)] best first. q and lib_vecs unit-normalised."""
    s = lib_vecs @ q
    if desc_mask is not None:
        s = np.where(desc_mask, s * desc_weight, s)
    ids = np.asarray(lib_ids)
    out = []
    for sid in dict.fromkeys(lib_ids):
        v = np.sort(s[ids == sid])[::-1]
        out.append((sid, float(v[0] if agg == "max" else v[:2].mean() if agg == "top2" else v.mean())))
    return sorted(out, key=lambda t: -t[1])


# ---------------- columns ----------------

_KINDS = {}


def column_kinds(df):
    """Cached per DataFrame object: the date check parses text, about 0.1 s per call on the board."""
    key = (id(df), tuple(df.columns), len(df))
    if key in _KINDS:
        return _KINDS[key]
    kinds = _KINDS[key] = {}
    for c in df.columns:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        k = set()
        if numeric:
            if re.search(r"(^|_)id$", c):
                k.add("id")
            else:
                k.add("numeric")
            if s.nunique() <= 12:
                k.add("categorical")
        else:
            sample = s.dropna().astype(str).head(50)
            if len(sample) and pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > .9:
                k.add("date")
            else:
                k.add("categorical")
        kinds[c] = k
    return kinds


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def lexical(col, req_words):
    toks = [t for t in col.lower().split("_") if len(t) >= 3]
    if not toks:
        return 0.0
    hit = 0
    for t in toks:
        if any(w == t or (len(w) >= 4 and (t.startswith(w[:4]) and w.startswith(t[:4])))
               or difflib.SequenceMatcher(None, w, t).ratio() >= .8 for w in req_words):
            hit += 1
    return hit / len(toks)


def value_hits(df, kinds, request):
    r = request.lower(); out = {}
    for c, k in kinds.items():
        if "categorical" in k and not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 60:
            for v in df[c].dropna().astype(str).unique():
                if len(v) >= 3 and re.search(r"(?<![a-z0-9])" + re.escape(v.lower()) + r"(?![a-z0-9])", r):
                    out.setdefault(c, []).append(v)
    return out


OPS = [(r"\b(at least|or more|minimum of|>=)", ">="), (r"\b(at most|or less|maximum of|<=)", "<="),
       (r"(above|over|more than|greater than|higher than|exceed\w*|>)", ">"),
       (r"(below|under|less than|lower than|fewer than|<)", "<"),
       (r"\b(not|except|other than|!=)\b", "!="), (r"(\bis\b|equal\w*|==|=)", "==")]
SYN = {"month": ["month", "monthly"], "week": ["week", "weekly"], "day": ["day", "daily"],
       "year": ["year", "yearly", "annual"], "quarter": ["quarter", "quarterly"],
       "mean": ["average", "avg", "mean"], "sum": ["total", "sum"], "median": ["median"],
       "lowest": ["lowest", "bottom", "least", "worst", "smallest", "fewest", "poorest"],
       "year_ago": ["year ago", "last year", "year over year", "yoy", "same month last year"],
       "quantile": ["quantile", "quartile", "percentile", "equal size", "equal-size"],
       "spearman": ["spearman", "rank"],
       "weekday": ["weekday", "day of week", "days of the week", "monday"], "month_of_year": ["month of year", "time of year", "seasonal"]}


def pick_choice(choices, request, default):
    r = request.lower()
    if "row" in choices and ("%" in r or "percent" in r or "share" in r):
        return "row"
    for ch in choices:
        c = str(ch).lower()
        keys = [c] + SYN.get(c, []) + [w for k, ws in SYN.items() if k in c or c in k for w in ws]
        if any(re.search(r"(?<![a-z])" + re.escape(k), r) for k in keys):
            return ch
    return default


def fill_params(meta, request, q, df, col_vecs, w_lex=0.35, w_val=0.25):
    """col_vecs: {column: unit vector}. Returns (params, column_scores)."""
    kinds = column_kinds(df)
    rw = words(request)
    hits = value_hits(df, kinds, request)
    score = {c: float(col_vecs[c] @ q) + w_lex * lexical(c, rw) + w_val * (c in hits) for c in df.columns}
    used, params = set(), {}
    nums = [int(x) for x in re.findall(r"(?<![\d.])(\d{1,3})(?![\d.])", request)]
    numbers = re.findall(r"-?\d+(?:\.\d+)?", request)
    # a request naming a category value ("malaria", "Kibera") puts the condition on that value's column
    has_cond = "op" in meta["params"] or {"a", "b"} <= set(meta["params"])
    if has_cond and hits and not (numbers and "op" in meta["params"]):
        hc = next(iter(hits))
        for name in ("column", "group"):
            p = meta["params"].get(name)
            if p and p.get("kind") in ("any", "categorical"):
                params[name] = hc; used.add(hc); break
    want = {"numeric": {"numeric"}, "categorical": {"categorical"}, "date": {"date"}, "any": {"numeric", "categorical", "date", "id"}}
    specs = sorted(meta["params"].items(), key=lambda kv: (not kv[1].get("required", False)))
    for name, p in specs:
        kind = p.get("kind")
        if name in params:
            continue
        if name == "op":
            for pat, op in OPS:
                if re.search(pat, request.lower()):
                    params[name] = op; break
            else:
                params[name] = "=="
            continue
        if kind in want:
            cand = [c for c in df.columns if kinds[c] & want[kind] and c not in used]
            # a condition with a number ("above 38") is on a number column
            if kind == "any" and "op" in meta["params"] and numbers and re.search(r"above|over|more|greater|higher|exceed|below|under|less|lower|fewer|least|most|[<>]", request.lower()):
                cand = [c for c in cand if "numeric" in kinds[c]] or cand
            if kind == "date" and not cand:
                continue
            if not cand:
                continue
            best = max(cand, key=score.get)
            evidence = lexical(best, rw) > 0 or best in hits
            if p.get("required", False) or evidence:
                params[name] = best; used.add(best)
        elif kind == "numeric_list":
            sel = [c for c in df.columns if "numeric" in kinds[c] and lexical(c, rw) > 0 and c not in used]
            if len(sel) >= 2:
                params[name] = sel; used.update(sel)
        elif kind == "int":
            if nums and name in ("n", "top", "k", "bins", "window", "show"):
                params[name] = nums[0]
        elif kind == "choice":
            ch = pick_choice(p.get("choices", []), request, p.get("default"))
            if ch is not None and ch != p.get("default"):
                params[name] = ch
        elif kind in ("str", "float"):
            low = name.lower()
            if low in ("op", "operator"):
                for pat, op in OPS:
                    if re.search(pat, request.lower()):
                        params[name] = op; break
            elif kind == "float":
                if name == "predict" and numbers and re.search(r"predict|expect|estimate|\bif\b|would", request.lower()):
                    params[name] = float(numbers[-1])
            elif kind == "str":
                vals = [v for c in hits for v in hits[c]]
                if "value" in low and numbers:
                    params[name] = numbers[-1]
                elif vals:
                    idx = 1 if low.endswith(("b", "2", "second")) and len(vals) > 1 else 0
                    params[name] = vals[idx]
    # an op/value pair whose column was not chosen by evidence: use the value's column
    return params, score


def evidence_fit(meta, request, df, params):
    """Share of the script's required column params whose chosen column the request names
    (by word or by one of its category values). 1.0 when the script needs no columns."""
    kinds = column_kinds(df); rw = words(request); hits = value_hits(df, kinds, request)
    req = [k for k, p in meta["params"].items() if p.get("required") and p.get("kind") in ("numeric", "categorical", "date", "any")]
    if not req:
        return 1.0
    ok = sum(1 for k in req if k in params and (lexical(params[k], rw) > 0 or params[k] in hits))
    return ok / len(req)
