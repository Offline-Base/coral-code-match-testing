"""sample_rows: first N rows, last N rows, or a random sample of N."""
import sys

import numpy as np
import pandas as pd

META = {
    "id": "sample_rows",
    "title": "Show some rows",
    "description": "Shows the first few rows of the table, the last few, or a random handful, to see what the data looks like.",
    "examples": [
        "show me the first 10 rows",
        "let me see a few lines of the data",
        "give me a random sample of records",
        "what does the data look like",
        "print the top of the file",
        "show 5 random entries",
        "show the last rows",
        "preview the spreadsheet",
    ],
    "params": {
        "n": {"kind": "int", "required": False, "default": 10, "help": "how many rows, at most 30"},
        "mode": {"kind": "choice", "required": False, "default": "first",
                 "choices": ["first", "last", "random"], "help": "which rows to show"},
        "seed": {"kind": "int", "required": False, "default": 0,
                 "help": "random seed, so a random sample can be repeated"},
    },
}


def run(df, n=10, mode="first", seed=0, **extra):
    if extra:
        raise ValueError(f"Unknown setting: {', '.join(extra)}.")
    try:
        n, seed = int(n), int(seed)
    except (TypeError, ValueError):
        raise ValueError("'n' and 'seed' must be whole numbers.") from None
    if n < 1:
        raise ValueError("'n' must be 1 or more rows.")
    asked, n = n, min(n, 30)
    mode = str(mode).strip().lower()
    if mode not in META["params"]["mode"]["choices"]:
        raise ValueError("'mode' must be first, last or random.")
    total = len(df)
    if total == 0:
        raise ValueError("The table has no rows.")
    k = min(n, total)
    if mode == "first":
        pos = list(range(k))
        where = f"the first {k}"
    elif mode == "last":
        pos = list(range(total - k, total))
        where = f"the last {k}"
    else:
        pos = sorted(np.random.default_rng(seed).choice(total, size=k, replace=False).tolist())
        where = f"{k} random"
    table = df.iloc[pos].copy()
    blanks = int(table.isna().sum().sum())
    label = "row" if "row" not in table.columns else "row_number"
    if label not in table.columns:
        table.insert(0, label, [p + 1 for p in pos])
    text = f"Showing {where} of {total:,} rows, {df.shape[1]} column{'' if df.shape[1] == 1 else 's'}."
    if mode == "random":
        text += f" The sample uses seed {seed}; the same seed gives the same rows."
    if asked > k:
        why = "at most 30 rows are shown at once" if total > 30 else f"the table only has {total:,}"
        text += f" You asked for {asked:,}, but {why}."
    if blanks:
        text += f" {blanks} cell{'s' if blanks != 1 else ''} shown {'are' if blanks != 1 else 'is'} empty."
    return {"text": text, "table": table.reset_index(drop=True), "figure": None}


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
