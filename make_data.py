"""Four synthetic CSVs for the EDA router, fixed seed: sales, clinic, farm, school.

Each has the warts real files have: missing cells, a few duplicate rows, outliers, mixed-case
categories in one column. No downloads. Usage: python make_data.py  (writes data/*.csv)
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)


def warts(df, cols, frac=0.03, dups=8):
    for c in cols:
        df.loc[rng.random(len(df)) < frac, c] = np.nan
    return pd.concat([df, df.sample(dups, random_state=1)], ignore_index=True)


# sales: a small distributor
n = 3000
d = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n), "D")
region = rng.choice(["North", "South", "East", "West", "Central"], n, p=[.25, .2, .2, .2, .15])
cat = rng.choice(["Food", "Household", "Agri inputs", "Phones"], n)
prod = {"Food": ["Maize flour", "Rice", "Cooking oil"], "Household": ["Soap", "Solar lamp"],
        "Agri inputs": ["Fertilizer", "Seeds"], "Phones": ["Feature phone", "Smartphone"]}
product = [rng.choice(prod[c]) for c in cat]
base = {"Maize flour": 4, "Rice": 6, "Cooking oil": 9, "Soap": 1.5, "Solar lamp": 25,
        "Fertilizer": 30, "Seeds": 12, "Feature phone": 20, "Smartphone": 110}
units = rng.poisson(12, n) + 1
unit_price = np.round([base[p] * rng.uniform(.9, 1.1) for p in product], 2)
season = 1 + 0.3 * np.sin((d.dayofyear.values / 365) * 2 * np.pi)
units = np.maximum(1, (units * season).astype(int))
revenue = np.round(units * unit_price, 2)
revenue[rng.choice(n, 6, replace=False)] *= 40  # data-entry outliers
sales = pd.DataFrame({"order_date": d.strftime("%Y-%m-%d"), "region": region, "product": product,
                      "category": cat, "channel": rng.choice(["Shop", "Market stall", "Mobile money"], n),
                      "customer_id": rng.integers(1000, 1600, n), "units": units,
                      "unit_price": unit_price, "revenue": revenue,
                      "discount_pct": np.round(rng.choice([0, 0, 0, 5, 10, 15], n), 0)})
sales = warts(sales.sort_values("order_date").reset_index(drop=True), ["channel", "discount_pct", "unit_price"])
sales.to_csv(OUT / "sales.csv", index=False)

# clinic: rural health clinic visits
n = 2500
age = np.clip(rng.gamma(2.2, 14, n).astype(int), 0, 95)
diag = rng.choice(["Malaria", "Respiratory infection", "Diarrhoea", "Hypertension", "Diabetes",
                   "Injury", "Antenatal check"], n, p=[.22, .2, .15, .13, .1, .1, .1])
temp = np.round(np.where(diag == "Malaria", rng.normal(38.6, .6, n), rng.normal(36.9, .5, n)), 1)
visit = pd.to_datetime("2024-03-01") + pd.to_timedelta(rng.integers(0, 540, n), "D")
district = rng.choice(["Kibera", "Mathare", "Kisumu", "Nakuru", "Eldoret"], n)
district = np.where(rng.random(n) < .04, np.char.lower(district.astype(str)), district)  # mixed case
clinic = pd.DataFrame({"visit_date": visit.strftime("%Y-%m-%d"), "patient_id": rng.integers(1, 1800, n),
                       "age": age, "sex": rng.choice(["F", "M"], n, p=[.56, .44]), "district": district,
                       "diagnosis": diag, "temperature_c": temp,
                       "weight_kg": np.round(np.clip(rng.normal(8 + age * 1.1, 8), 2, 120), 1),
                       "systolic_bp": np.round(rng.normal(118 + age * .35 + (diag == "Hypertension") * 25, 12)),
                       "wait_minutes": np.round(rng.exponential(45, n)), "referred": rng.choice(["yes", "no"], n, p=[.12, .88]),
                       "outcome": rng.choice(["Treated", "Referred", "Follow-up", "Left before seen"], n, p=[.7, .1, .15, .05])})
clinic.loc[rng.choice(n, 5, replace=False), "age"] = -1  # impossible values
clinic = warts(clinic, ["temperature_c", "weight_kg", "systolic_bp", "wait_minutes"])
clinic.to_csv(OUT / "clinic.csv", index=False)

# farm: smallholder plots across villages and seasons
n = 1800
crop = rng.choice(["Maize", "Beans", "Cassava", "Sorghum", "Rice"], n)
village = rng.choice(["Amani", "Baraka", "Chanzo", "Dalili", "Faraja", "Giza"], n)
seasonv = rng.choice(["2023 long rains", "2023 short rains", "2024 long rains", "2024 short rains"], n)
ha = np.round(rng.lognormal(-.2, .5, n), 2)
rain = np.round(rng.normal(650, 160, n))
fert = np.round(np.maximum(0, rng.normal(60, 30, n)) * ha)
irr = rng.choice(["yes", "no"], n, p=[.25, .75])
yld = np.round(ha * (900 + 1.4 * rain + 6 * fert / ha.clip(.1) + (irr == "yes") * 500) * rng.lognormal(0, .2, n))
farm = pd.DataFrame({"season": seasonv, "village": village, "farmer_id": rng.integers(1, 700, n), "crop": crop,
                     "field_ha": ha, "rainfall_mm": rain, "fertilizer_kg": fert, "irrigated": irr,
                     "yield_kg": yld, "price_per_kg": np.round(rng.uniform(.2, .9, n), 2),
                     "planting_date": (pd.to_datetime("2023-03-01") + pd.to_timedelta(rng.integers(0, 640, n), "D")).strftime("%Y-%m-%d"),
                     "coop_member": rng.choice(["yes", "no"], n)})
farm = warts(farm, ["rainfall_mm", "fertilizer_kg", "yield_kg"])
farm.to_csv(OUT / "farm.csv", index=False)

# school: primary school pupils
n = 2200
school = rng.choice(["Hillside Primary", "Lakeview Primary", "Riverside Primary", "Sunrise Academy"], n)
grade = rng.integers(1, 9, n)
dist = np.round(rng.gamma(2, 1.6, n), 1)
meals = rng.choice(["yes", "no"], n, p=[.6, .4])
att = np.clip(np.round(rng.normal(92 - dist * 1.8 + (meals == "yes") * 4, 7), 1), 20, 100)
math_ = np.clip(np.round(rng.normal(35 + att * .35 + grade, 12)), 0, 100)
school_df = pd.DataFrame({"student_id": np.arange(1, n + 1), "school": school, "grade": grade,
                          "gender": rng.choice(["Girl", "Boy"], n), "age": grade + 5 + rng.integers(0, 3, n),
                          "attendance_pct": att, "math_score": math_,
                          "reading_score": np.clip(np.round(math_ * .6 + rng.normal(28, 10, n)), 0, 100),
                          "distance_km": dist, "meals_program": meals,
                          "term": rng.choice(["Term 1", "Term 2", "Term 3"], n),
                          "enrolled_date": (pd.to_datetime("2019-01-07") + pd.to_timedelta(rng.integers(0, 1900, n), "D")).strftime("%Y-%m-%d")})
school_df = warts(school_df, ["math_score", "reading_score", "distance_km"])
school_df.to_csv(OUT / "school.csv", index=False)

for f in sorted(OUT.glob("*.csv")):
    df = pd.read_csv(f)
    print(f.name, df.shape, ", ".join(f"{c}:{t}" for c, t in df.dtypes.astype(str).items()))
