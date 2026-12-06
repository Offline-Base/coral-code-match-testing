# Coral code match testing

Ask a question about a spreadsheet in plain words, in any of six languages. A Coralboard SL
(Synaptics SL2619, Torq NPU, 2 GB RAM) matches the question to one of 40 reviewed pandas scripts,
fills in the columns and runs the script. No model writes code, and the data never leaves the
board. A phone on the same Wi-Fi uses it through a chat page.

This is an experiment, not a product. Every number below was measured on one board on
2026-12-05 and 2026-12-06.

## Demo

<p align="center"><img src="demo/ask-your-data-demo.gif" width="390" alt="Phone walkthrough of Ask your data on the Coral board"></p>

The GIF plays at 1.25x. Full quality, real speed: [`demo/ask-your-data-demo.mp4`](demo/ask-your-data-demo.mp4)
(87 s, 780x1688). It was recorded
on 2026-12-06 against the live board, in a headless browser driven by `demo/record.js`. The
captions and the blue tap marker are added for the video only. In order, it shows:

1. A question in English.
2. The details line, which shows which script ran on which columns.
3. The same question in Swahili.
4. A Spanish question on another file.
5. A best guess, then one tap to run the other choice.
6. An Excel upload, then a question about it.
7. The raw rows, searched and sorted.
8. Dark mode.

The phone video predates the answer formatting described under Notes.

### Laptop demos

<p align="center"><img src="demo/laptop/poster.jpg" width="720" alt="Laptop demo: the chat on the left, the board and a timer on the right"></p>

Four videos, recorded on 2026-12-06. Each is about 21 s at 1920x1080 and plays at 1.5x. Each one
uploads a file, shows the rows, then asks one question. The right quarter shows the board, the
steps and a timer. The timer counts in real time from the click to the answer on screen, then
shows the board's own split. Because the video plays at 1.5x, the digits tick faster than real
time, but the numbers are real.

| Video | File | Question | Question to answer | Read, match, run |
|---|---|---|---|---|
| [`1-school.mp4`](demo/laptop/1-school.mp4) | `school_term3_results.xlsx` | Do school meals raise maths scores? | 1.57 s | 403 ms, 250 ms, 828 ms |
| [`2-shop.mp4`](demo/laptop/2-shop.mp4) | `duka_sales_jul_nov.xlsx` | Monthly trend of total sales | 1.93 s | 406 ms, 304 ms, 1.20 s |
| [`3-milk.mp4`](demo/laptop/3-milk.mp4) | `milk_cooperative_deliveries.csv` | Average fat percentage by breed | 1.79 s | 408 ms, 307 ms, 1.00 s |
| [`4-vaccines.mp4`](demo/laptop/4-vaccines.mp4) | `vaccination_campaign_turkana.csv` | Are there problems in this data? | 1.17 s | 404 ms, 376 ms, 289 ms |

- **Chosen questions:** these were tried first through the API. Plain first attempts on the
  same files often went wrong on shares, rates and yes/no columns ("Share of broken water points
  by type" ran a missing-values script).
- **Sample files:** they are in `demo/samples/` and are synthetic, made by `make_samples.py`.
  Each has a few blanks and duplicate rows, and some built-in links: meals and maths, distance
  and attendance, breed and fat.
- **Known bug:** the vaccination file's dates are written day first (28/09/2026), and the data
  check reports 682 of them as unreadable.
- **Recording it again:** `demo/record_panel.js` drives `demo/stage.html`, which frames the app
  next to a side panel. The panel needs a `board.jpg` beside `stage.html`. It is not in this
  repo because the image used includes Synaptics' marketing artwork.
- **Vertical version:** `demo/record_vertical.js` and `demo/stage_vertical.html` make 1080x1920
  versions for short-form video. The chat runs in its phone layout, with the timer and the steps
  above it and `board.jpg` as a short opening card. The arguments are the same as
  `record_panel.js`, except that the fifth is the hook shown on the opening card. Join the
  frames with `setpts=PTS/1.5`, and add a silent audio track (`-f lavfi -i anullsrc`) for
  platforms that require one.

## How it works

1. The board embeds the question with EmbeddingGemma-2 on the NPU (about 0.41 s).
2. Three signals score the 40 scripts:
   - a small softmax classifier trained on the library's example vectors;
   - the nearest examples;
   - BM25 keywords, weighted by how many of the question's words the library knows.

   The library has English examples, plus three per script in Swahili, Portuguese, Spanish,
   French and Hindi. The translated ones are used only when under 30% of the question's words
   are in the English library, so English questions route exactly as before.
3. The best six scripts are reranked by how many of their required columns the question names.
4. Columns are filled from three things:
   - a column-name embedding;
   - word matches;
   - category values named in the question (for example "malaria").
5. The best script runs on the CPU. When the top two scores are close, the page says it is a
   best guess and offers the next two scripts as one-tap buttons.

## Results (160 held-out questions)

| | First pick right | Right one in top three |
|---|---|---|
| Word overlap only, no model | 53% | 68% |
| Nearest examples (embeddings) | 76% | 91% |
| Classifier + nearest examples + column rerank | 84.4% | 95.6% |
| Same + gated BM25 keywords | 84.4% | 95.0% |
| Same + translated examples for non-English questions (live) | 85.0% | 96.9% |

- **Keywords:** BM25 adds no measurable gain at this sample size. Without the gate it hurt
  non-English questions (78.8%).
- **Auto-run:** about 73% of questions clear the confidence cutoff, and 94% of those are right.
- **Columns:** when the script is right, the exact labelled columns are chosen 83% of the time.
- **Language** (first pick, all 320 questions): non-English goes from 78.6% to 85.4% with the
  translated examples, and Swahili from 11 of 22 to 19 of 22. English is unchanged (194 of 217).
  Portuguese drops from 17 to 15. 11 questions were fixed and 4 broken, all non-English.
- **Caveats on the translations:**
  - The 30% gate was chosen on the dev half, but designed after seeing English losses that
    included test questions.
  - No native speaker has checked the Swahili or Hindi wording.
  - Columns are still filled from English words, so a Swahili question can get the right script
    and the wrong column.

## Speed on the board

| Step | Time |
|---|---|
| Read the question (NPU) | about 0.41 s |
| Match the question | about 0.1 to 0.4 s |
| Run the script | 0.05 to 1 s; the chart is most of it |
| Start the server | about 20 s |

## Layout

| Path | What |
|---|---|
| `scripts/` | The 40 analysis scripts. Contract in `SPEC.md`: META (description, 8 examples, typed params) and `run(df, **params)` |
| `tests/` | 320 test questions: plain, analyst, phone typing, field staff, and 103 in es/fr/pt/sw/hi, each with accepted scripts and columns |
| `data/` | Four synthetic CSVs (sales, clinic, farm, school) with deliberate flaws. Rebuild with `make_data.py` |
| `router.py` | Script ranking helpers, column typing and filling, evidence fit |
| `keywords.py` | BM25 index and the score fusion used live |
| `examples_i18n.json` | 600 translated example questions: 3 per script in sw, pt, es, fr, hi. Written without opening `tests/` |
| `embed_i18n.py` | Runs on the board: embeds the translations into `i18n_vectors.npz` |
| `i18n_eval.py` | Scores the translations against the live path, writes `i18n.json` and `classifier_i18n.npz` |
| `embed_all.py` | Runs on the board: embeds library, columns and questions into `vectors.npz` |
| `route_eval.py`, `route_tune.py`, `hybrid_tune.py` | Accuracy evaluations (numpy only, run anywhere) |
| `make_classifier.py` | Builds `classifier.npz` from `vectors.npz` |
| `board_e2e.py` | End-to-end timing on the board |
| `*.json`, `*.jsonl` | Saved results |
| `app/` | The phone page: `server.py` (standard-library HTTP), `index.html`, `start.sh` |
| `board/torqfix/` | Adds `--torq_device_allocator=cpu` to every Torq session. The default allocator fails on these boards with `failed to writeXram()` |

## Running it

The board needs:

- Synaptics' `sl2610-examples` checkout with its venv and the EmbeddingGemma-2 model, at the
  paths in `app/server.py`;
- pandas, matplotlib and openpyxl in that venv;
- this folder at `/home/root/exp/eda`;
- `board/torqfix` at `/home/root/torqfix`.

`app/start.sh` restarts the server on the board and forwards port 8090 from the Mac's Wi-Fi
address. The board has no Wi-Fi, so it reaches the network over USB through the Mac. The script
prints the link for the phone. The access code comes from the first argument or `EDA_CODE`;
otherwise it is random.

Reproduce the accuracy numbers on any machine with numpy and pandas:

```sh
python route_tune.py vectors.npz > tune.json
python hybrid_tune.py          # builds fit_cache.npy on the first run
python i18n_eval.py vectors.npz i18n_vectors.npz > i18n.json
```

## Notes

- **The page:** it copies the look of the ChatGPT web chat, but not its name or logo. The icons
  are from Lucide (ISC, see `NOTICE`).
- **One NPU job at a time:** the server holds a lock around each question.
- **Answers:** while a script runs, columns get readable names ("total_ksh" becomes "total KSh",
  "fat_pct" becomes "fat %"). The details line keeps the real column names. The page trims
  numbers to three significant figures and shows the first sentence as a lead with the rest as
  bullets. Charts are saved at 160 dpi, shown at their normal size, with short date labels. The
  sharper charts add about 0.1 s per run.
- **Uploads:** CSV (sniffed separator) or `.xlsx` up to 20 MB. Each sheet becomes a file, stored
  on the board as CSV.
