"""Keyword signal for the EDA router: BM25 over each script's own words, fused with the
semantic scores the server already computes. Pure Python + numpy, no model, no new dependency.

  idx = build_index(mods, sids)          # mods: {sid: module with META}, or {sid: [texts]}
  kw, cov = idx.scores(question, with_coverage=True)   # [len(sids)], 0 where nothing matches
  z   = fuse(logits, near, kw, coverage=cov)          # the chosen fusion; then the top-6 rerank
                                                      # with FIT_WEIGHT
  sure = margin >= CUTOFF

Tokens: NFKD, Latin accents stripped (U+0300..U+036F only, so Devanagari vowel signs stay),
casefold, runs of letters, marks and digits in any script, underscores split
("unit_price" -> unit, price), optionally a small stopword set dropped and a light English
suffix stemmer on ASCII words (both off in the chosen setting). Optional character n-grams (3..5 inside each padded word) catch
cognates across languages (correlacion / correlation).
The defaults below are the setting hybrid_tune.py chose on the dev half (see hybrid.json):
one BM25 document per library text (title + description, and each example), best two per
script, plain words, and the keyword z-score weighted by w x coverage. On the test half it ties
the production ranking (84.4% top-1 both): it is a safe add, not a measured gain.
"""
from __future__ import annotations

import math, re, unicodedata
from collections import Counter

import numpy as np

# ---- chosen on the dev half by hybrid_tune.py (copied from hybrid.json) ----
CONFIG = {"mode": "text", "units": "word", "k1": 1.6, "b": 0.3, "stop": False,
          "params": False, "agg": "top2", "nmin": 3, "nmax": 5}
FUSION = {"method": "zcov", "w": 0.8}
FIT_WEIGHT = 2.0   # evidence-fit weight in the top-6 rerank under this fusion (production had 1.5)
CUTOFF = 1.24      # 0.3 quantile of the dev half's reranked top-1 margin under this fusion

STOP = set("""
a an the of in on at to for and or is are was were be been do does did it its this that these
those i me my we our you your what which who how there here with from as by than then into
can could would should will please show give tell let lets me us want need
el la los las de del en y o un una que es por para con al se su sus mas muy cada
le les des du et ou une est pour avec dans au aux ce cette il elle y t
o os as do da dos das e um uma em no na nos nas com por cada mais
ya wa za la cha kwa na ni katika
का की के में है हैं और पर से को
le les des du et ou une est pour avec dans au aux ce cette
o os as do da dos das e um uma em no na nos nas com
""".split())

_LATIN_MARKS = range(0x300, 0x370)
_cat_cache: dict[str, bool] = {}


def _wordchar(ch):
    v = _cat_cache.get(ch)
    if v is None:
        v = _cat_cache[ch] = unicodedata.category(ch)[0] in "LMN"
    return v


def _stem(w):
    if not w.isascii() or len(w) <= 3 or w.isdigit():
        return w
    for suf, rep in (("ational", "ate"), ("ations", "ate"), ("ation", "ate"), ("ments", ""), ("ment", ""),
                     ("ness", ""), ("ities", ""), ("ity", ""), ("ingly", ""), ("ings", ""), ("ing", ""),
                     ("ies", "y"), ("ied", "y"), ("edly", ""), ("ed", ""), ("ly", ""), ("es", ""), ("s", "")):
        if suf == "s" and w.endswith(("ss", "us", "is")):
            break
        if suf == "es" and not w[:-2].endswith(("s", "x", "z", "ch", "sh")):
            continue
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: len(w) - len(suf)] + rep
            break
    if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in "aeiouls":  # binn -> bin, plott -> plot
        w = w[:-1]
    if len(w) > 4 and w.endswith("e"):  # average/averag, compare/compar
        w = w[:-1]
    return w


def words(text, stop=True):
    """Unicode word tokens: casefolded, Latin accents stripped, any script kept."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if ord(c) not in _LATIN_MARKS).casefold()
    out, cur = [], []
    for ch in t:
        if _wordchar(ch):
            cur.append(ch)
        elif cur:
            out.append("".join(cur)); cur = []
    if cur:
        out.append("".join(cur))
    return [w for w in out if not (stop and w in STOP)]


def tokens(text, units="stem+char", stop=True, nmin=3, nmax=5):
    ws = words(text, stop)
    out = []
    if "word" in units:
        out += ["w:" + w for w in ws]
    if "stem" in units:
        out += ["s:" + _stem(w) for w in ws]
    if "char" in units:
        for w in ws:
            p = "<" + w + ">"
            for n in range(nmin, nmax + 1):
                out += ["c:" + p[i:i + n] for i in range(len(p) - n + 1)]
    return out


def _docs_from(mods_or_texts, sids, params=False):
    """{sid: [texts]}: title, description, examples (and param names when asked)."""
    out = {}
    for sid in sids:
        m = mods_or_texts[sid]
        if isinstance(m, (list, tuple)):
            out[sid] = list(m)
            continue
        meta = m.META if hasattr(m, "META") else m
        texts = [meta["title"] + ". " + meta["description"]] + list(meta.get("examples", []))
        if params:
            texts[0] += " " + " ".join(k.replace("_", " ") for k in meta.get("params", {}))
        out[sid] = texts
    return out


class KeywordIndex:
    def __init__(self, docs_by_sid, sids, mode="script", units="stem+char", k1=1.2, b=0.75, stop=True,
                 agg="top2", nmin=3, nmax=5, **_):
        self.sids, self.mode, self.units, self.stop, self.agg = list(sids), mode, units, stop, agg
        self.nmin, self.nmax = nmin, nmax
        if mode == "script":
            docs = [" ".join(docs_by_sid[s]) for s in self.sids]
            self.owner = np.arange(len(self.sids))
        else:  # one document per library text, best two per script
            docs, own = [], []
            for j, s in enumerate(self.sids):
                docs += docs_by_sid[s]; own += [j] * len(docs_by_sid[s])
            self.owner = np.array(own)
        bags = [Counter(tokens(d, units, stop, nmin, nmax)) for d in docs]
        n = len(bags); dl = np.array([sum(c.values()) for c in bags], float); avg = dl.mean() or 1.0
        df = Counter(t for c in bags for t in c)
        post = {}
        for d, c in enumerate(bags):
            norm = k1 * (1 - b + b * dl[d] / avg)
            for t, tf in c.items():
                idf = math.log(1 + (n - df[t] + .5) / (df[t] + .5))
                post.setdefault(t, ([], []))
                post[t][0].append(d); post[t][1].append(idf * tf * (k1 + 1) / (tf + norm))
        self.post = {t: (np.array(d, np.int32), np.array(w, np.float32)) for t, (d, w) in post.items()}
        self.ndocs = n
        # [scripts, most texts] indices into the doc scores, padded with the slot after the last
        # doc (scored -inf), so the per-script best-two runs as one numpy sort
        rows = [np.where(self.owner == j)[0] for j in range(len(self.sids))]
        width = max(len(r) for r in rows)
        self.pad = np.array([np.r_[r, [n] * (width - len(r))] for r in rows], np.int64)

    def scores(self, question, with_coverage=False):
        """BM25 per script (0 where nothing matches). with_coverage also returns the share of the
        question's distinct tokens the library knows at all (0 for a question in a language the
        library does not share any words with, 1 for one written in its words)."""
        qt = set(tokens(question, self.units, self.stop, self.nmin, self.nmax))
        hit = [self.post[t] for t in qt if t in self.post]
        cov = len(hit) / len(qt) if qt else 0.0
        if not hit:
            z = np.zeros(len(self.sids), np.float32)
            return (z, 0.0) if with_coverage else z
        d = np.concatenate([h[0] for h in hit]); w = np.concatenate([h[1] for h in hit])
        s = np.bincount(d, w, minlength=self.ndocs).astype(np.float32)
        if self.mode == "script":
            out = s
        else:
            v = -np.sort(-np.append(s, -np.inf)[self.pad], axis=1)
            if self.agg == "max":
                out = v[:, 0]
            else:  # mean of the best two; a script with one text keeps its one score
                second = np.where(np.isfinite(v[:, 1]), v[:, 1], v[:, 0]) if v.shape[1] > 1 else v[:, 0]
                out = ((v[:, 0] + second) / 2).astype(np.float32)
        return (out, cov) if with_coverage else out


_DEFAULT: KeywordIndex | None = None


def build_index(mods_or_texts, sids, **cfg):
    """Index each script's title + description + examples. cfg overrides CONFIG."""
    global _DEFAULT
    c = {**CONFIG, **cfg}
    _DEFAULT = KeywordIndex(_docs_from(mods_or_texts, sids, c.get("params", False)), sids, **c)
    return _DEFAULT


def scores(question, index=None, with_coverage=False):
    return (index or _DEFAULT).scores(question, with_coverage)


def zs(a):
    """z-score that returns zeros when every value is the same (no NaN)."""
    a = np.asarray(a, np.float64); sd = a.std()
    return (a - a.mean()) / sd if sd > 1e-9 else np.zeros_like(a)


def rrf(*score_arrays, k=60, weights=None):
    out = np.zeros(len(score_arrays[0]))
    for i, a in enumerate(score_arrays):
        a = np.asarray(a, float)
        if a.std() <= 1e-9:  # a signal with nothing to say ranks nothing
            continue
        r = np.empty(len(a)); r[np.argsort(-a, kind="stable")] = np.arange(1, len(a) + 1)
        out += (1.0 if weights is None else weights[i]) / (k + r)
    return out


def fuse(logits, near, kw, w=None, method=None, coverage=1.0):
    """The fusion hybrid_tune.py chose. Returns the pre-rerank score per script.
    zsum: z(logits) + z(near) + w * z(kw); zcov: the keyword term scaled by coverage, so a
    question the library shares few words with leans on the semantic scores; rrf: reciprocal
    rank fusion (k=60) with the keyword rank weighted by w."""
    w = FUSION["w"] if w is None else w
    method = method or FUSION["method"]
    if method == "rrf":
        return rrf(logits, near, kw, weights=(1.0, 1.0, w))
    if method == "zcov":
        w = w * coverage
    return zs(logits) + zs(near) + w * zs(kw)
