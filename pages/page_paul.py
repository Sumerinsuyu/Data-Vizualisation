import pandas as pd
import plotly.express as px
import streamlit as st


@st.cache_data
def load_data():
    return pd.read_csv("data/covid_us_sample.csv")


def get_top_states(df):
    return df["res_state"].value_counts().head(10).index


def count_cases_per_month(df, states):
    return (
        df.query("res_state in @states")
          .groupby(["case_month", "res_state"])
          .size()
          .unstack(fill_value=0)
          .stack()
          .reset_index(name="cases")
    )


def mark_monthly_leader(counts):
    counts = counts.copy()
    counts["status"] = "Other states"

    for _month, rows in counts.groupby("case_month"):
        biggest_row = rows["cases"].idxmax()
        counts.loc[biggest_row, "status"] = "Most cases"

    return counts


def build_bar_chart(counts, states):
    return px.bar(
        counts,
        x="res_state",
        y="cases",
        color="status",
        color_discrete_map={"Most cases": "#d62728", "Other states": "#b0b0b0"},
        animation_frame="case_month",
        range_y=[0, 1200],
        category_orders={
            "res_state": list(states),
            "status": ["Most cases", "Other states"],
        },
        title="Monthly cases in the 10 states with the most cases",
        labels={"res_state": "State", "cases": "Cases", "case_month": "Month", "status": ""},
        template="plotly_white"
    )


def bar_chart(df):
    top_states = get_top_states(df)
    counts = count_cases_per_month(df, top_states)
    counts = mark_monthly_leader(counts)
    return build_bar_chart(counts, top_states)


st.write("# Paul")
df = load_data()

with st.container(border=True):
    st.plotly_chart(bar_chart(df))
    st.caption("Bar chart for the states with the most cases of COVID across US over time")
