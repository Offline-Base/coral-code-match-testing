"""Embed the translated example questions (examples_i18n.json) on the Coral NPU with the
"document" prompt, the same way embed_all.py embedded the English library.
Run from EmbeddingGemma-2/ with the venv and torqfix on PYTHONPATH, with the web app stopped
(the NPU runs one job at a time).
Usage: embed_i18n.py examples_i18n.json out.npz
"""
import json, sys, time

import numpy as np

sys.path.insert(0, "src")
from runner import EmbeddingGemma2  # noqa: E402

ex = json.load(open(sys.argv[1]))
rows = [(sid, f"ex_{lang}", q) for sid in sorted(ex) for lang in sorted(ex[sid]) for q in ex[sid][lang]]
m = EmbeddingGemma2("/home/root/sl2610-examples/models/Synaptics/Google-EmbeddingGemma-2", modalities=("text",))
vecs, ms = [], []
for i, (_, _, q) in enumerate(rows):
    s = time.perf_counter(); vecs.append(m.encode_text(q, prompt_name="document")); ms.append((time.perf_counter() - s) * 1e3)
    if i % 100 == 0:
        print(i, "of", len(rows), flush=True)
m.close()
np.savez(sys.argv[2], lib_id=[r[0] for r in rows], lib_kind=[r[1] for r in rows], lib_text=[r[2] for r in rows],
         lib_qd=np.stack(vecs).astype(np.float32), ms=np.array(ms, np.float32))
print("saved", len(rows), "texts, median ms", round(float(np.median(ms)), 1))
