"""Synthetic sample spreadsheets for trying "Ask your data". Usage: make_samples.py <outdir>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]); rng = np.random.default_rng(20261206)
days = lambda start, n: pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, n, size=N), unit="D")


def flaws(df, cols_missing, dup=8):
    """A few blanks and duplicate rows, like a real export."""
    for c in cols_missing:
        df.loc[rng.choice(len(df), size=max(3, len(df) // 60), replace=False), c] = np.nan
    return pd.concat([df, df.sample(dup, random_state=1)], ignore_index=True)


# 1. water points (CSV)
N = 640
county = rng.choice(["Kitui", "Makueni", "Machakos", "Garissa", "Turkana"], N, p=[.25, .2, .2, .15, .2])
kind = rng.choice(["borehole", "shallow well", "spring", "water kiosk"], N, p=[.4, .3, .15, .15])
age = rng.integers(1, 25, N)
works = rng.random(N) > (0.08 + 0.02 * age + np.where(kind == "shallow well", .1, 0)).clip(0, .8)
df = pd.DataFrame({
    "water_point_id": [f"WP-{i:04d}" for i in range(1, N + 1)], "county": county,
    "ward": [f"{c} {w}" for c, w in zip(county, rng.choice(["North", "Central", "East", "South"], N))],
    "type": kind, "year_built": 2026 - age,
    "depth_m": np.where(kind == "borehole", rng.normal(90, 30, N), np.where(kind == "shallow well", rng.normal(12, 4, N), np.nan)).round(1),
    "people_served": (rng.lognormal(6, .6, N)).astype(int), "functional": np.where(works, "yes", "no"),
    "days_since_repair": np.where(works, rng.integers(10, 900, N), rng.integers(200, 2000, N)),
    "repair_cost_ksh": (rng.gamma(2, 9000, N) * np.where(kind == "borehole", 2.5, 1)).round(-2),
    "survey_date": days("2026-06-01", 120).strftime("%Y-%m-%d"),
})
flaws(df, ["people_served", "repair_cost_ksh"]).to_csv(OUT / "water_points_survey.csv", index=False)

# 2. vaccination campaign (CSV)
N = 1100
fac = {"Lodwar CH": "Turkana Central", "Kakuma MD": "Turkana West", "Lokichar HC": "Turkana South",
       "Kalokol HC": "Turkana Central", "Lorugum HC": "Turkana West", "Katilu HC": "Turkana South"}
f = rng.choice(list(fac), N)
antigen = rng.choice(["Measles-Rubella", "Pentavalent", "Polio (bOPV)", "PCV", "Rotavirus"], N)
target = rng.integers(20, 80, N)
df = pd.DataFrame({
    "date": days("2026-09-01", 60).strftime("%d/%m/%Y"), "facility": f, "sub_county": [fac[x] for x in f],
    "antigen": antigen, "session": rng.choice(["fixed", "outreach", "mobile"], N, p=[.5, .35, .15]),
    "target": target, "doses_given": (target * rng.beta(6, 2, N)).astype(int),
    "doses_wasted": rng.poisson(2, N), "stockout": rng.choice(["No", "Yes"], N, p=[.9, .1]),
    "vaccinator": rng.choice(["A. Ekai", "M. Lokwang", "J. Nakiru", "P. Ewoi", "S. Achuka"], N),
})
df.loc[df.stockout == "Yes", "doses_given"] //= 3
df.loc[rng.choice(N, 15, replace=False), "facility"] = "lodwar ch "  # inconsistent spelling
flaws(df, ["doses_wasted"]).to_csv(OUT / "vaccination_campaign_turkana.csv", index=False)

# 3. milk deliveries (CSV, semicolon separated as some exports are)
N = 1500
village = rng.choice(["Kaptagat", "Kapsoya", "Ziwa", "Moiben", "Tarakwa"], N)
breed = rng.choice(["Friesian", "Ayrshire", "Jersey", "Cross"], N)
litres = (rng.gamma(4, 3, N) * np.where(breed == "Friesian", 1.4, 1)).round(1)
fat = (rng.normal(3.8, .4, N) + np.where(breed == "Jersey", .9, 0)).round(2)
df = pd.DataFrame({
    "delivery_date": days("2026-10-01", 61).strftime("%Y-%m-%d"), "farmer_id": [f"F{n:03d}" for n in rng.integers(1, 180, N)],
    "village": village, "main_breed": breed, "session": rng.choice(["morning", "evening"], N, p=[.65, .35]),
    "litres": litres, "fat_pct": fat, "price_per_litre_ksh": np.where(fat >= 4, 55, 50),
    "rejected": np.where(rng.random(N) < .04, "yes", "no"),
})
df["payment_ksh"] = np.where(df.rejected == "yes", 0, df.litres * df.price_per_litre_ksh).round(0)
flaws(df, ["fat_pct"]).to_csv(OUT / "milk_cooperative_deliveries.csv", index=False, sep=";")

# 4. microfinance loans (XLSX, two sheets)
N = 820
branch = rng.choice(["Kisumu", "Siaya", "Homa Bay", "Migori", "Bondo"], N)
sector = rng.choice(["retail shop", "fish trading", "farming", "tailoring", "boda boda", "salon"], N)
amount = (rng.lognormal(10.3, .5, N)).round(-2)
gender = rng.choice(["F", "M"], N, p=[.68, .32])
late = rng.random(N) < (.08 + np.where(sector == "boda boda", .1, 0) + (amount > 50000) * .08)
loans = pd.DataFrame({
    "loan_id": [f"L-{26000 + i}" for i in range(N)], "branch": branch, "group_name": [f"{b} Group {g}" for b, g in zip(branch, rng.integers(1, 12, N))],
    "gender": gender, "age": rng.integers(19, 66, N), "sector": sector, "loan_amount_ksh": amount,
    "term_months": rng.choice([3, 6, 9, 12], N, p=[.2, .4, .2, .2]), "interest_rate_pct": rng.choice([12, 14, 16], N),
    "disbursed": days("2026-01-05", 270), "repaid_on_time": np.where(late, "no", "yes"),
    "days_late": np.where(late, rng.integers(5, 120, N), 0),
})
branches = pd.DataFrame({"branch": ["Kisumu", "Siaya", "Homa Bay", "Migori", "Bondo"], "county": ["Kisumu", "Siaya", "Homa Bay", "Migori", "Siaya"],
                         "loan_officers": [6, 3, 4, 3, 2], "opened": [2017, 2019, 2020, 2022, 2024]})
with pd.ExcelWriter(OUT / "microfinance_loans_2026.xlsx") as x:
    flaws(loans, ["age"]).to_excel(x, sheet_name="Loans", index=False)
    branches.to_excel(x, sheet_name="Branches", index=False)

# 5. shop sales (XLSX)
N = 2100
items = {"maize flour 2kg": ("food", 210), "sugar 1kg": ("food", 160), "cooking oil 1L": ("food", 340), "soap bar": ("household", 90),
         "paraffin 1L": ("energy", 180), "airtime 100": ("airtime", 100), "exercise book": ("school", 60), "matches": ("household", 10)}
it = rng.choice(list(items), N); qty = rng.integers(1, 6, N)
price = np.array([items[i][1] for i in it]) * rng.choice([1, 1, 1, 1.05], N)
df = pd.DataFrame({
    "date": days("2026-07-01", 153), "shop": rng.choice(["Mama Wanjiku Shop", "Kamau Duka", "Riverside Kiosk"], N, p=[.45, .35, .2]),
    "item": it, "category": [items[i][0] for i in it], "quantity": qty, "unit_price_ksh": price.round(0),
    "payment": rng.choice(["cash", "M-Pesa", "credit"], N, p=[.45, .45, .1]),
})
df["total_ksh"] = df.quantity * df.unit_price_ksh
df.loc[rng.choice(N, 6, replace=False), "quantity"] = -1  # returns
flaws(df, ["payment"]).to_excel(OUT / "duka_sales_jul_nov.xlsx", sheet_name="Sales", index=False)

# 6. school term results (XLSX)
N = 900
school = rng.choice(["Nyeri Primary", "Karatina Primary", "Othaya Primary", "Mukurwe-ini Primary"], N)
dist = rng.gamma(2, 1.6, N).round(1)
present = (65 - dist * 1.8 + rng.normal(0, 4, N)).clip(20, 66).astype(int)
meals = rng.choice(["yes", "no"], N, p=[.6, .4])
base = 40 + present * .45 + np.where(meals == "yes", 4, 0)
df = pd.DataFrame({
    "student_id": [f"S{i:04d}" for i in range(N)], "school": school, "grade": rng.choice([4, 5, 6, 7, 8], N),
    "gender": rng.choice(["Girl", "Boy"], N), "distance_km": dist, "school_meals": meals,
    "days_present": present, "days_in_term": 66,
    "maths": (base + rng.normal(0, 10, N)).clip(0, 100).round(0), "english": (base + rng.normal(3, 9, N)).clip(0, 100).round(0),
    "kiswahili": (base + rng.normal(5, 9, N)).clip(0, 100).round(0), "science": (base + rng.normal(-2, 11, N)).clip(0, 100).round(0),
})
flaws(df, ["maths", "distance_km"]).to_excel(OUT / "school_term3_results.xlsx", sheet_name="Results", index=False)

for p in sorted(OUT.iterdir()):
    print(p.name, p.stat().st_size // 1024, "KB")
