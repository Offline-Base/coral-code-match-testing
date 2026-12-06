"""missing_values: missing cells per column, count and percent."""
import os
import sys

import pandas as pd

META = {
    "id": "missing_values",
    "title": "Missing values per column",
    "description": "Counts the empty cells in every column, as a number and a percent of rows.",
    "examples": [
        "which columns have missing values",
        "how many blanks are in the data",
        "is any information missing",
        "count the empty cells in each column",
        "what percent of the data is missing",
        "are there gaps in this spreadsheet",
        "where are the null values",
        "how complete is this file",
    ],
    "params": {},
}


def _rows(k):
    return f"{k:,} row{'' if k == 1 else 's'}"


def _blank(s):
    """Missing cells, counting text cells that are only spaces as missing too."""
    m = s.isna()
    if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
        m = m | s.astype("string").str.strip().eq("").fillna(False).astype(bool)
    return m


def run(df, **params):
    if params:
        raise ValueError(f"This check takes no settings, but got: {', '.join(params)}.")
    if df.shape[1] == 0:
        raise ValueError("The table has no columns.")
    n = len(df)
    mask = pd.DataFrame({c: _blank(df[c]) for c in df.columns})
    counts = mask.sum()
    table = pd.DataFrame({"column": df.columns, "missing": counts.values.astype(int),
                          "percent": (counts.values / n * 100).round(2) if n else 0.0})
    table = table.sort_values(["missing", "column"], ascending=[False, True], kind="stable")
    total = int(counts.sum())
    cells = n * df.shape[1]
    rows_any = int(mask.any(axis=1).sum())
    has = table[table["missing"] > 0]
    if total == 0:
        text = f"No cells are missing in the {n:,} rows and {df.shape[1]} columns."
        return {"text": text, "table": table.head(30).reset_index(drop=True), "figure": None}
    top = has.iloc[0]
    text = [f"{total:,} of {cells:,} cells are missing ({total / cells * 100:.1f}%), "
            f"spread over {len(has)} of {df.shape[1]} columns.",
            f"The most is in {top['column']}: {_rows(int(top['missing']))} ({top['percent']:.1f}%).",
            f"{rows_any:,} of {n:,} rows ({rows_any / n * 100:.1f}%) {'has' if rows_any == 1 else 'have'} at least one missing cell; "
            f"{_rows(n - rows_any)} {'is' if n - rows_any == 1 else 'are'} complete."]
    full = has[has["missing"] == n]
    if len(full):
        text.append(f"Completely empty: {', '.join(map(str, full['column']))}.")
    if len(table) > 30:
        text.append(f"The table lists the 30 columns with the most missing of {len(table)}.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = has.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(shown) + 1.5))
    ax.barh(shown["column"].astype(str), shown["percent"], color="#3c66bf")
    ax.set_xlabel("percent of rows missing")
    ax.set_title("Missing cells per column")
    fig.tight_layout()
    out = os.environ.get("EDA_OUT", "/tmp")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{META['id']}.png")
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return {"text": " ".join(text), "table": table.head(30).reset_index(drop=True), "figure": path}


def _cli():
    if len(sys.argv) < 2:
        sys.exit(f"usage: python {META['id']}.py data.csv [key=value ...]")
    df = pd.read_csv(sys.argv[1])
    params = {}
    for arg in sys.argv[2:]:
        k, eq, v = arg.partition("=")
        spec = META["params"].get(k)
        if not eq or spec is None:
            sys.exit(f"unknown argument: {arg}")
        kind = spec["kind"]
        try:
            params[k] = (int(v) if kind == "int" else float(v) if kind == "float"
                         else [c.strip() for c in v.split(",") if c.strip()] if kind == "numeric_list" else v)
        except ValueError:
            sys.exit(f"error: {k} must be a{'n' if kind == 'int' else ''} {kind} value, not '{v}'.")
    try:
        out = run(df, **params)
    except ValueError as e:
        sys.exit(f"error: {e}")
    print(out["text"])
    if out["table"] is not None:
        print(out["table"].to_string(index=False))
    if out["figure"]:
        print(f"figure: {out['figure']}")


if __name__ == "__main__":
    _cli()
