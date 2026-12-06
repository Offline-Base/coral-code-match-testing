# EDA router: script library spec

A person asks a question about a CSV in plain words, in any language. The Coral board embeds
the question with EmbeddingGemma-2 (on the NPU), picks one script from this library, picks the
columns, and runs it on the CPU with pandas. No model writes code. This file is the contract
between the scripts, the router and the test set.

Python 3.12, pandas 3.1, numpy 2.3, matplotlib 3.11 (Agg backend). **No scipy, no sklearn, no
seaborn, no statsmodels** (not on the board). Anything statistical is written with numpy and
`math`. The board has 2 GB of RAM and two Cortex-A55 cores: keep scripts light.

## Script interface

One file per script: `eda/scripts/<id>.py`. Each file defines:

```python
META = {
    "id": "group_sum",                       # same as the file name
    "title": "Total by group",               # 2 to 5 words
    "description": "Adds up a number column for each category, e.g. revenue per region.",
    "examples": [                            # 8 English requests a non-expert might type,
        "total revenue by region",           # varied wording, mixed datasets; no column
        ...                                  # names from one dataset only
    ],
    "params": {                              # every argument run() takes besides df
        "group": {"kind": "categorical", "required": True, "help": "column to group by"},
        "value": {"kind": "numeric", "required": True, "help": "column to add up"},
        "top":   {"kind": "int", "required": False, "default": 20, "help": "rows to show"},
    },
}

def run(df, **params) -> dict:
    ...
    return {"text": "...", "table": <DataFrame or None>, "figure": <path or None>}
```

Param kinds the router knows how to fill: `numeric`, `categorical`, `date`, `any` (a column of
any type), `numeric_list` (zero or more numeric columns; empty means all), `int`, `float`,
`str`, `choice` (add `"choices": [...]`). Column params receive a column name (str).

`run()` rules:
- Never mutate the caller's df (copy if needed). Never read or write files other than the
  figure, which goes to `os.environ.get("EDA_OUT", "/tmp")` as `<id>.png` (dpi 80, closed after
  saving). Import matplotlib inside run() with `matplotlib.use("Agg")` first.
- Handle the warts: missing cells (drop them for that step and say how many), date columns
  stored as text (parse with `pd.to_datetime(..., errors="coerce")`), a categorical stored as
  numbers (grade 1..8), mixed-case categories (do not silently merge; mention them only in the
  quality scripts).
- `text` is 1 to 6 plain sentences a non-expert can read, with the key numbers. Tables at most
  30 rows.
- If a param does not fit (text column given where a number is needed), raise
  `ValueError("<one sentence>")`.
- Also add a CLI so a person can run it by hand:
  `python <id>.py data.csv group=region value=revenue` (parse `k=v` args, print text and table).

## The 40 scripts

| id | does |
| --- | --- |
| overview | rows, columns, each column's type and an example value |
| summary_stats | count, mean, std, min, quartiles, max of numeric columns (numeric_list) |
| missing_values | missing cells per column, count and percent |
| duplicates | count of fully duplicated rows, show a few |
| unique_counts | number of distinct values in every column |
| data_quality_report | one report: missing, duplicates, constant columns, impossible negatives, mixed-case categories, numbers stored as text |
| sample_rows | first N rows or a random sample of N |
| column_profile | everything about one column (any): type, missing, distinct, top values or stats, a small chart |
| value_counts | how often each category appears in one categorical column, with a bar chart |
| percent_share | each category's share of a numeric total (e.g. % of revenue by region) |
| pareto | categories sorted by a numeric total with cumulative %, the 80/20 view |
| top_n | the N rows with the highest (or lowest, `order=choice`) value of a numeric column |
| filter_rows | rows where a column meets a condition (`column`, `op` choice of > >= < <= == !=, `value` str) and how many |
| group_sum | total of a numeric column per category |
| group_mean | average of a numeric column per category, with counts |
| group_stats | count, mean, median, min, max of a numeric column per category |
| crosstab | counts of two categorical columns against each other (optionally row %) |
| pivot_table | a numeric value summarised (sum or mean, `agg` choice) by two categorical columns |
| threshold_rate | percent of rows meeting a condition (`column`, `op`, `value`) within each category of `group` |
| ratio_by_group | ratio of two numeric totals per category (e.g. yield per hectare per village) |
| binning | cut a numeric column into bins (`bins` int, default 5, or quantile) and count each bin |
| histogram | distribution of one numeric column: chart plus mean, median, skew |
| boxplot_by_group | spread of a numeric column across categories, chart plus medians and IQRs |
| outliers_iqr | values of a numeric column outside 1.5 IQR, count and the rows |
| normality_check | skewness, kurtosis and a plain verdict on whether a numeric column looks bell-shaped |
| correlation_matrix | correlations between all numeric columns, strongest pairs named |
| correlation_pair | correlation of two numeric columns, scatter chart, plain-words strength |
| linear_regression | fit y = a + b x for two numeric columns: slope, intercept, R squared, chart |
| compare_two_groups | difference in a numeric column between two categories of a column (Welch t test, p value from numpy/math) |
| chi_square | whether two categorical columns are related (chi-square test, p value from math) |
| missing_by_group | percent missing of every column within each category of a column |
| kmeans_segments | k-means (numpy) on chosen numeric columns, k default 3, size and mean of each segment |
| date_range | earliest and latest date in a date column, number of distinct days, longest gap |
| count_over_time | number of rows per day, week, month or year (`freq` choice), line chart |
| trend_over_time | a numeric column summed or averaged per period (`freq`, `agg`), line chart, direction in words |
| moving_average | rolling mean of a numeric column over time (`window` int periods), chart |
| period_change | change from one period to the next (month over month or year over year), % change table |
| seasonality | average of a numeric column by month of year or by weekday (`by` choice) |
| anomalies_over_time | periods whose total is unusual (z score above 2.5 on the per-period series) |
| top_categories_over_time | the top K categories of a column by a numeric total, per period, line chart |

## The datasets (`eda/data/`, made by `make_data.py`, fixed seed)

- **sales.csv** (3008 rows): order_date, region, product, category, channel, customer_id, units,
  unit_price, revenue, discount_pct. A small distributor (maize flour, solar lamps, phones...).
- **clinic.csv** (2508 rows): visit_date, patient_id, age, sex, district, diagnosis,
  temperature_c, weight_kg, systolic_bp, wait_minutes, referred, outcome. A rural health clinic.
- **farm.csv** (1808 rows): season, village, farmer_id, crop, field_ha, rainfall_mm,
  fertilizer_kg, irrigated, yield_kg, price_per_kg, planting_date, coop_member. Smallholder plots.
- **school.csv** (2208 rows): student_id, school, grade, gender, age, attendance_pct, math_score,
  reading_score, distance_km, meals_program, term, enrolled_date. Primary school pupils.

Warts on purpose: a few percent missing cells, 8 duplicate rows per file, revenue outliers, ages
of -1 in clinic, some lower-case district names in clinic. Dates are text in the CSV.
