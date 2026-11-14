import pandas as pd
import plotly.express as px
import streamlit as st

from utils.colors import NEUTRAL, PRIMARY


@st.cache_data
def load_data():
    return pd.read_csv("data/covid_us_sample.csv")


### Bar chart ###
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
        color_discrete_map={"Most cases": PRIMARY, "Other states": NEUTRAL},
        animation_frame="case_month",
        range_y=[0, counts["cases"].max()],
        category_orders={
            "res_state": list(states),
            "status": ["Most cases", "Other states"],
        },
        title="Monthly cases in the 10 states with the most cases",
        labels={"res_state": "State", "cases": "Cases", "case_month": "Month", "status": ""},
    )


def bar_chart(df):
    top_states = get_top_states(df)
    counts = count_cases_per_month(df, top_states)
    counts = mark_monthly_leader(counts)
    return build_bar_chart(counts, top_states)


### Map chart ###
def list_state(df):
    return df["res_state"].value_counts().reset_index(name="cases")


def map_chart(df, month=None):
    if month is not None:
        df = df[df["case_month"] == month]
    counts = list_state(df)
    return px.choropleth(
        counts,
        locations="res_state",
        locationmode="USA-states",
        color="cases",
        color_continuous_scale=["#FFFFFF", PRIMARY],
        scope="usa",
        labels={"res_state": "State", "cases": "Cases"},
        title=f"COVID-19 cases per state in {month}" if month else "Total COVID-19 cases per state",
    )


df = load_data()
st.write("# Geography and time")

### Bar chart ###
st.subheader("A shifting map: which state carried the pandemic, month by month")
st.markdown("""*Over four years, the state with the most COVID-19 cases changed again and again.
            Ten states account for almost half of the cases in our sample, and following them month
            by month shows how the virus moved across the country.*""")
st.markdown("""When the first cases appear in our data in March 2020, Pennsylvania is in front, with
            only 25 cases. A month later Florida takes the lead, and by July 2020 Ohio is ahead.
            No single state stays on top for long in the first year. Texas then becomes the most
            consistent leader. It is first in 12 of the 52 months, including the whole winter of
            2020–21 and again in August 2021. New York comes next, leading in 9 months. As the virus
            spreads, the lead keeps moving: North Carolina in September 2021, Illinois in
            December 2021. Then January 2022 breaks every record. During the Omicron wave, the
            sample records 16,569 cases in a single month, nearly three times its next-highest
            month. California's bar reaches 1,084 cases, the highest of any state in any month of
            the period. After that, the bars shrink, and by mid-2024 only a handful of cases
            remain.""")

with st.container(border=True):
    st.plotly_chart(bar_chart(df))
    st.caption("Bar chart for the states with the most cases of COVID across US over time")


### Map chart ###
st.subheader("Where did we have the most COVID cases in the US")

with st.container(border=True):
    view = st.segmented_control(
        "View", ["Total", "By month"], default="Total", required=True
    )
    month = None
    if view == "By month":
        month = st.select_slider("Month", options=sorted(df["case_month"].unique()))
    st.plotly_chart(map_chart(df, month))
    st.caption("Map chart with the total number of cases per state")
