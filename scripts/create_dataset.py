from urllib.parse import urlencode

import pandas as pd

API = "https://data.cdc.gov/resource/n8mc-b4w4.csv"
SAMPLE_SIZE = 100_000
STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO",
    "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
]
IMPORTANT_COLUMNS = ["case_month", "res_state", "age_group", "sex"]


def get_csv(params):
    return pd.read_csv(f"{API}?{urlencode(params)}", dtype=str)


def count_cases_per_state():
    counts = get_csv({"$select": "res_state, count(*)", "$group": "res_state"})
    counts = counts[counts["res_state"].isin(STATES)]
    counts["count"] = counts["count"].astype(int)
    return counts


def rows_per_state(counts):
    counts["rows"] = (counts["count"] / counts["count"].sum() * SAMPLE_SIZE).round().astype(int)
    return counts


def download_states(counts):
    parts = []
    for state, rows in zip(counts["res_state"], counts["rows"]):
        print(f"{state}: {rows} rows")
        parts.append(get_csv({"$where": f"res_state = '{state}'", "$order": ":id", "$limit": rows}))
    return pd.concat(parts, ignore_index=True)


def remove_missing(sample):
    sample = sample.replace(["Missing", "Unknown"], pd.NA)
    return sample.dropna(subset=IMPORTANT_COLUMNS)


counts = rows_per_state(count_cases_per_state())
sample = remove_missing(download_states(counts))
sample.to_csv("data/covid_us_sample.csv", index=False)
print("CSV READY")
