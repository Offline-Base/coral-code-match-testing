"""Ask your data: the EDA router as a phone web page, served from the Coral board.

One process owns the NPU: EmbeddingGemma-2 (text) embeds the question, a softmax classifier
picks one of 40 reviewed pandas scripts, the router fills its columns, and the script runs on
the CPU. Nothing leaves the board; no model writes code.

Python standard library HTTP server, bound to 127.0.0.1 (the Mac forwards a port to it).
Every /api call needs the access code printed at start (header X-Code, or ?code= on the page
link, which the page then keeps).
Run from EmbeddingGemma-2/ with the venv and torqfix on PYTHONPATH:
  python server.py --eda /home/root/exp/eda --port 8090
"""
import argparse, json, os, re, secrets, shutil, sys, threading, time, traceback, uuid, warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--eda", default="/home/root/exp/eda")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--code", default=os.environ.get("EDA_CODE") or f"{secrets.randbelow(10**6):06d}")
args = ap.parse_args()

EDA = Path(args.eda); APP = EDA / "app"; STATIC = APP / "static"
OUT = Path("/tmp/eda_web"); UPLOADS = EDA / "uploads"
OUT.mkdir(exist_ok=True); UPLOADS.mkdir(exist_ok=True)
sys.path.insert(0, str(EDA)); sys.path.insert(0, "src")
from router import column_kinds, evidence_fit, fill_params, load_library, unit  # noqa: E402
import keywords  # noqa: E402
from runner import EmbeddingGemma2  # noqa: E402

MAX_UPLOAD = 20 * 1024 * 1024
BUILTIN = {"sales": "Sales of a small distributor", "clinic": "Rural clinic visits",
           "farm": "Smallholder harvests", "school": "Primary school pupils"}
SUGGEST = {
    "sales": ["Total revenue by region", "Which products sell the most?", "How did sales change month to month?", "Are there unusual orders?"],
    "clinic": ["How many malaria cases each month?", "Average waiting time by district", "Is there missing data?", "Do older patients have higher blood pressure?"],
    "farm": ["Yield per hectare in each village", "Does fertilizer increase yield?", "Compare yields with and without irrigation", "Which crops are grown most?"],
    "school": ["Average maths score per school", "How many pupils attend less than 80% of days?", "Does distance to school affect attendance?", "Girls vs boys reading scores"],
}
GENERIC = ["Give me an overview of this file", "Which columns have missing values?", "Show summary statistics", "Are there duplicate rows?"]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
from cycler import cycler  # noqa: E402
# charts in the chat page's look: white, near-black ink, blue first
matplotlib.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
    "axes.edgecolor": "#d9d9d9", "axes.labelcolor": "#0d0d0d", "text.color": "#0d0d0d",
    "xtick.color": "#5d5d5d", "ytick.color": "#5d5d5d", "axes.spines.top": False, "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=["#3c66bf", "#10a37f", "#e8710a", "#a142f4", "#d93025", "#8f8f8f", "#b6c8ee", "#0d0d0d"]),
    "grid.color": "#ececec", "legend.frameon": False, "font.size": 10,
    "font.family": ["DejaVu Sans"], "date.converter": "concise",  # short date ticks that do not overlap
})
# the scripts save at 80 dpi; save at twice that and let the page show it at the same size
import matplotlib.figure  # noqa: E402
CHART_DPI = 160
_savefig = matplotlib.figure.Figure.savefig
def _sharp_savefig(self, *a, **kw):
    kw["dpi"] = max(kw.get("dpi") or 0, CHART_DPI)
    return _savefig(self, *a, **kw)
matplotlib.figure.Figure.savefig = _sharp_savefig

UNIT_WORDS = {"pct": "%", "ksh": "KSh", "usd": "USD", "kes": "KES", "id": "ID", "km": "km", "kg": "kg", "ha": "ha"}


def readable_names(columns):
    """{column: readable label} for the run only: total_ksh -> total KSh, fat_pct -> fat %. Skipped on any clash."""
    out = {}
    for c in columns:
        words = [UNIT_WORDS.get(w.lower(), w) for w in re.split(r"[_]+", str(c)) if w]
        out[c] = " ".join(words) if words else str(c)
    labels = list(out.values())
    if len(set(labels)) < len(labels):  # every column is renamed at once, so only labels can clash
        return {c: c for c in columns}
    return out
lock = threading.Lock()
t0 = time.perf_counter()
mods = load_library(EDA / "scripts")
C = np.load(EDA / "classifier.npz")
SIDS = list(C["sids"]); CW, CB, SCALE, CUT = C["W"], C["b"], float(C["scale"]), float(C["cutoff"])
FIT_W = float(C["fit_weight"]) if "fit_weight" in C else 0.0
# keyword (BM25) signal mixed with the meaning-based one; its own rerank weight and cutoff (hybrid_tune.py)
KWX = keywords.build_index(mods, SIDS)
FIT_W, CUT = keywords.FIT_WEIGHT, keywords.CUTOFF
model = EmbeddingGemma2("/home/root/sl2610-examples/models/Synaptics/Google-EmbeddingGemma-2", modalities=("text",))
files = {}  # name -> {"df", "vecs", "label", "builtin"}


def add_file(name, df, label, builtin, vecs=None):
    if vecs is None:
        vecs = {c: unit(model.encode_text(c.replace("_", " "), prompt_name="document")) for c in df.columns}
    files[name] = {"df": df, "vecs": vecs, "label": label, "builtin": builtin}


Z = np.load(EDA / "vectors.npz")
colv = unit(Z["colname_qd"])
# nearest-example scores (mean of the best two, descriptions x1.1), blended with the classifier:
# held-out 83% top-1, 96% top-3 (route_tune.py, classifier + nearest examples, z-scored)
LIBV = unit(Z["lib_qd"]); LIB_IDS = np.array(list(Z["lib_id"])); LIB_DESC = Z["lib_kind"] == "desc"
LIB_MASKS = [LIB_IDS == sid for sid in SIDS]
# translated examples (sw, pt, es, fr, hi; examples_i18n.json, i18n_eval.py): used only when the
# question shares few words with the English library, so English questions route as before
I18N_COV = 0.3
I18N = EDA / "i18n_vectors.npz"
if I18N.exists() and (EDA / "classifier_i18n.npz").exists():
    X = np.load(I18N); C2 = np.load(EDA / "classifier_i18n.npz")
    assert list(C2["sids"]) == SIDS
    CW2, CB2 = C2["W"], C2["b"]; CUT = float(C2["cutoff"])
    LIBV2 = np.vstack([LIBV, unit(X["lib_qd"])]); LIB_DESC2 = np.r_[LIB_DESC, np.zeros(len(X["lib_id"]), bool)]
    LIB_IDS2 = np.r_[LIB_IDS, np.array(list(X["lib_id"]))]; LIB_MASKS2 = [LIB_IDS2 == sid for sid in SIDS]
    _docs = keywords._docs_from(mods, SIDS)
    for _sid, _q in zip(X["lib_id"], X["lib_text"]):
        _docs[str(_sid)].append(str(_q))
    KWX2 = keywords.KeywordIndex(_docs, SIDS, **keywords.CONFIG)
else:
    KWX2 = None
for ds, label in BUILTIN.items():
    df = pd.read_csv(EDA / "data" / f"{ds}.csv")
    add_file(ds, df, label, True, {c: colv[i] for i, (d, c) in enumerate(zip(Z["col_ds"], Z["col_name"])) if d == ds})
for p in sorted(UPLOADS.glob("*.csv")):  # Excel uploads were saved as CSV
    try:
        add_file(p.stem, pd.read_csv(p), "Your file", False)
    except Exception:  # noqa: BLE001
        pass
STARTUP_S = round(time.perf_counter() - t0, 1)


def safe_stem(fname):
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(fname).stem)[:40].strip("_") or "upload"
    return stem + "_mine" if stem in BUILTIN else stem


def read_upload(fname, raw):
    """[(sheet, DataFrame)] from a CSV or an Excel .xlsx (every non-empty sheet, at most 8)."""
    import io
    ext = Path(fname).suffix.lower()
    if ext == ".xls":
        raise ValueError("Old .xls files are not supported. Save it as .xlsx or CSV and try again.")
    if ext in (".xlsx", ".xlsm") or raw[:2] == b"PK":
        try:
            sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, engine="openpyxl")
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"That does not read as an Excel file ({type(e).__name__}).")
        out = [(str(k), v.dropna(how="all").dropna(axis=1, how="all")) for k, v in sheets.items()]
        out = [(k, v) for k, v in out if not v.empty][:8]
        if not out:
            raise ValueError("Every sheet in that file is empty.")
        for _, v in out:
            v.columns = [str(c) for c in v.columns]
        return out
    try:
        df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")  # sniffs comma, semicolon or tab
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"That does not read as a CSV file ({type(e).__name__}).")
    if df.empty:
        raise ValueError("That file has no rows.")
    return [("1", df)]


def rows_page(name, offset, limit, q, sort, desc):
    df = files[name]["df"]
    view = df
    if q:
        ql = q.lower()
        mask = np.zeros(len(df), bool)
        for c in df.columns:
            mask |= df[c].astype(str).str.lower().str.contains(ql, regex=False, na=False).to_numpy()
        view = df[mask]
    if sort in df.columns:
        view = view.sort_values(sort, ascending=not desc, kind="stable", na_position="last")
    total = len(view)
    page = view.iloc[offset:offset + limit]
    return {"file": name, "columns": [str(c) for c in df.columns], "index": [int(i) + 1 for i in page.index],
            "rows": [[jsonable(v) for v in r] for r in page.itertuples(index=False)],
            "total": total, "all_rows": len(df), "offset": offset, "limit": limit}


def file_info(name):
    f = files[name]; df = f["df"]; kinds = column_kinds(df)
    kind_of = lambda c: "date" if "date" in kinds[c] else "id" if "id" in kinds[c] else "number" if "numeric" in kinds[c] else "category"
    return {"name": name, "label": f["label"], "builtin": f["builtin"], "rows": len(df), "cols": len(df.columns),
            "columns": [{"name": c, "kind": kind_of(c), "levels": sorted(kinds[c])} for c in df.columns],
            "suggest": SUGGEST.get(name, GENERIC)}


def script_info(sid):
    m = mods[sid].META
    return {"id": sid, "title": m["title"], "description": m["description"],
            "params": {k: {kk: vv for kk, vv in v.items() if kk in ("kind", "required", "default", "choices", "help")}
                       for k, v in m["params"].items()}}


def jsonable(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return None if np.isnan(x) else round(float(x), 4)
    if isinstance(x, float): return None if x != x else round(x, 4)
    if isinstance(x, (pd.Timestamp,)): return str(x.date()) if x == x.normalize() else str(x)
    if x is pd.NaT or x is None: return None
    if isinstance(x, (list, tuple)): return [jsonable(v) for v in x]
    if isinstance(x, dict): return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (str, int, bool)): return x
    return str(x)


def table_json(t):
    if t is None or not isinstance(t, pd.DataFrame):
        return None
    t = t.head(30)
    idx_named = t.index.name is not None or not isinstance(t.index, pd.RangeIndex)
    if idx_named:
        t = t.reset_index()
    return {"columns": [str(c) for c in t.columns], "rows": [[jsonable(v) for v in r] for r in t.itertuples(index=False)]}


def run_script(name, sid, params):
    df = files[name]["df"]; d = OUT / uuid.uuid4().hex[:12]; d.mkdir()
    os.environ["EDA_OUT"] = str(d)
    nice = readable_names(df.columns)  # the text, chart and table say "fat %", the details keep fat_pct
    rn = lambda v: nice.get(v, v) if isinstance(v, str) else [nice.get(x, x) if isinstance(x, str) else x for x in v] if isinstance(v, list) else v
    t = time.perf_counter()
    try:
        out = mods[sid].run(df.rename(columns=nice), **{k: rn(v) for k, v in params.items()}); err = None
    except ValueError as e:
        out, err = {}, str(e)
    except Exception as e:  # noqa: BLE001
        out, err = {}, f"The script stopped: {type(e).__name__}: {e}"[:300]
    run_ms = (time.perf_counter() - t) * 1e3
    fig = out.get("figure")
    fig_url = f"/out/{d.name}/{Path(fig).name}" if fig and Path(fig).exists() else None
    old = sorted(OUT.iterdir(), key=lambda p: p.stat().st_mtime)[:-60]
    for p in old:
        shutil.rmtree(p, ignore_errors=True)
    return {"text": out.get("text"), "table": table_json(out.get("table")), "figure": fig_url, "error": err,
            "run_ms": round(run_ms)}


def ask(name, question):
    df = files[name]["df"]
    t = time.perf_counter()
    q = unit(model.encode_text(question, prompt_name="query")); embed_ms = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    kw, cov = KWX.scores(question, with_coverage=True)
    if KWX2 is not None and cov < I18N_COV:  # few English words: use the translated examples too
        logits = (q * SCALE) @ CW2 + CB2
        sim = LIBV2 @ q; sim = np.where(LIB_DESC2, sim * 1.1, sim)
        near = np.array([np.sort(sim[m])[::-1][:2].mean() for m in LIB_MASKS2])
        kw, cov = KWX2.scores(question, with_coverage=True)
    else:
        logits = (q * SCALE) @ CW + CB
        sim = LIBV @ q; sim = np.where(LIB_DESC, sim * 1.1, sim)
        near = np.array([np.sort(sim[m])[::-1][:2].mean() for m in LIB_MASKS])
    z = keywords.fuse(logits, near, kw, coverage=cov)
    # rerank the best six by how many of each script's required columns the question names
    cand = {}
    for k in np.argsort(-z)[:6]:
        sid = SIDS[k]
        params, _ = fill_params(mods[sid].META, question, q, df, files[name]["vecs"])
        cand[k] = (z[k] + FIT_W * evidence_fit(mods[sid].META, question, df, params), params)
    order = sorted(cand, key=lambda k: -cand[k][0])
    p = np.exp(logits - logits.max()); p /= p.sum()
    margin = float(cand[order[0]][0] - cand[order[1]][0])
    choices = [{**script_info(SIDS[k]), "filled": jsonable(cand[k][1]), "confidence": round(float(p[k]), 3)} for k in order[:3]]
    route_ms = (time.perf_counter() - t) * 1e3
    sure = margin >= CUT
    res = {"question": question, "file": name, "sure": sure, "margin": round(margin, 2), "choices": choices,
           "embed_ms": round(embed_ms), "route_ms": round(route_ms)}
    # always run the best guess; when unsure the page shows the other two right under it
    res["chosen"] = choices[0]["id"]; res["params"] = choices[0]["filled"]
    res.update(run_script(name, choices[0]["id"], choices[0]["filled"]))
    return res


def coerce(sid, params):
    spec = mods[sid].META["params"]; out = {}
    for k, v in (params or {}).items():
        if k not in spec or v in (None, ""):
            continue
        kind = spec[k].get("kind")
        if kind == "int": out[k] = int(float(v))
        elif kind == "float": out[k] = float(v)
        elif kind == "numeric_list": out[k] = [c for c in (v if isinstance(v, list) else [v]) if c]
        else: out[k] = str(v)
    return out


class H(BaseHTTPRequestHandler):
    server_version = "AskYourData"

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % a))

    def send(self, code, body, ctype="application/json", extra=None):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if ctype.startswith(("font/", "image/")) and "/out/" not in self.path else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def authed(self):
        code = self.headers.get("X-Code") or parse_qs(urlparse(self.path).query).get("code", [""])[0]
        return secrets.compare_digest(code, args.code)

    def static(self, path):
        base = STATIC if path.startswith("/static/") else OUT
        rel = path.split("/", 2)[2]
        p = (base / rel).resolve()
        if not str(p).startswith(str(base.resolve())) or not p.is_file():
            return self.send(404, {"error": "Not found"})
        ctype = {".woff2": "font/woff2", ".png": "image/png", ".txt": "text/plain; charset=utf-8"}.get(p.suffix, "application/octet-stream")
        self.send(200, p.read_bytes(), ctype)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self.send(200, (APP / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path.startswith("/static/"):
            return self.static(u.path)
        if not self.authed():
            return self.send(401, {"error": "This page needs the access code from the board."})
        if u.path.startswith("/out/"):
            return self.static(u.path)
        if u.path == "/api/rows":
            a = parse_qs(u.query); g = lambda k, d="": a.get(k, [d])[0]
            if g("file") not in files:
                return self.send(400, {"error": "Pick a file first."})
            off = max(0, int(g("offset", "0") or 0)); lim = min(200, max(1, int(g("limit", "50") or 50)))
            return self.send(200, rows_page(g("file"), off, lim, g("q").strip()[:100], g("sort"), g("desc") == "1"))
        if u.path == "/api/state":
            return self.send(200, {"files": [file_info(n) for n in files], "scripts": [script_info(s) for s in SIDS],
                                   "startup_s": STARTUP_S})
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if not self.authed():
            return self.send(401, {"error": "This page needs the access code from the board."})
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            return self.send(413, {"error": "That file is over 20 MB, too big for this board."})
        raw = self.rfile.read(n)
        try:
            if u.path == "/api/upload":
                fname = parse_qs(u.query).get("name", ["upload.csv"])[0]
                stem = safe_stem(fname)
                try:
                    tables = read_upload(fname, raw)
                except ValueError as e:
                    return self.send(400, {"error": str(e)})
                infos = []
                for sheet, df in tables:
                    nm = stem if len(tables) == 1 else safe_stem(f"{stem}_{sheet}")
                    df.to_csv(UPLOADS / f"{nm}.csv", index=False)  # kept as CSV so it reloads after a restart
                    with lock:
                        add_file(nm, df, "Your file" if len(tables) == 1 else f"Sheet {sheet}", False)
                    infos.append(file_info(nm))
                return self.send(200, {"files": infos})
            body = json.loads(raw or b"{}")
            name = body.get("file")
            if name not in files:
                return self.send(400, {"error": "Pick a file first."})
            if u.path == "/api/ask":
                question = (body.get("question") or "").strip()[:500]
                if not question:
                    return self.send(400, {"error": "Type a question first."})
                with lock:
                    t = time.perf_counter(); res = ask(name, question)
                res["total_ms"] = round((time.perf_counter() - t) * 1e3)
                return self.send(200, jsonable(res))
            if u.path == "/api/run":
                sid = body.get("script")
                if sid not in mods:
                    return self.send(400, {"error": "Unknown script."})
                params = coerce(sid, body.get("params"))
                if body.get("autofill") and not params:
                    # no question (picked from the list): fill from the script's own description
                    fq = (body.get("question") or "").strip()[:500] or mods[sid].META["description"]
                    with lock:
                        q = unit(model.encode_text(fq, prompt_name="query"))
                        params, _ = fill_params(mods[sid].META, fq, q, files[name]["df"], files[name]["vecs"])
                with lock:
                    t = time.perf_counter(); res = run_script(name, sid, params)
                res.update({"chosen": sid, "params": jsonable(params), "file": name, "question": body.get("question"),
                            "sure": True, "choices": [script_info(sid)], "total_ms": round((time.perf_counter() - t) * 1e3)})
                return self.send(200, jsonable(res))
            if u.path == "/api/delete":
                if files[name]["builtin"]:
                    return self.send(400, {"error": "The sample files stay."})
                files.pop(name); (UPLOADS / f"{name}.csv").unlink(missing_ok=True)
                return self.send(200, {"ok": True})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self.send(500, {"error": f"Something went wrong on the board: {type(e).__name__}."})
        self.send(404, {"error": "Not found"})


# warm the chart library (its first import and first figure take about 4 s on the A55s)
run_script("sales", "value_counts", {"column": "region"})
STARTUP_S = round(time.perf_counter() - t0, 1)
print(json.dumps({"ready": True, "startup_s": STARTUP_S, "port": args.port, "code": args.code}), flush=True)
ThreadingHTTPServer((args.host, args.port), H).serve_forever()
