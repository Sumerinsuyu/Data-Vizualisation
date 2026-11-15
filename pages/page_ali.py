import pandas as pd
import plotly.express as px
import streamlit as st

from utils.colors import NEUTRAL, PRIMARY

LIGHT = "#e0e0e0"
AGE_ORDER = ["0 - 17 years", "18 to 49 years", "50 to 64 years", "65+ years"]


@st.cache_data
def load_data():
    return pd.read_csv("data/covid_us_sample.csv")


def keep_known(df, columns):
    df = df.dropna(subset=columns)
    return df[~df[columns].isin(["Missing", "Unknown"]).any(axis=1)]


def yes_rate(df, column):
    known = keep_known(df, [column])
    if known.empty:
        return 0, 0
    return (known[column] == "Yes").mean() * 100, len(known)


def filter_data(df, states, first_month, last_month):
    if states:
        df = df[df["res_state"].isin(states)]
    return df[(df["case_month"] >= first_month) & (df["case_month"] <= last_month)]


### Line chart ###
def count_cases_per_month_by_age(df):
    return (
        keep_known(df, ["age_group"])
        .groupby(["case_month", "age_group"])
        .size()
        .unstack(fill_value=0)
        .stack()
        .reset_index(name="cases")
    )


def to_share_of_month(counts):
    counts = counts.copy()
    month_total = counts.groupby("case_month")["cases"].transform("sum")
    counts["cases"] = counts["cases"] / month_total * 100
    return counts


def smooth(counts):
    counts = counts.sort_values("case_month").copy()
    counts["cases"] = counts.groupby("age_group")["cases"].transform(
        lambda cases: cases.rolling(3, min_periods=1).mean()
    )
    return counts


def build_line_chart(counts, highlight, as_share):
    fig = px.line(
        counts,
        x="case_month",
        y="cases",
        color="age_group",
        color_discrete_map={age: PRIMARY if age == highlight else NEUTRAL for age in AGE_ORDER},
        category_orders={"age_group": AGE_ORDER},
        title="Share of each month's cases by age group" if as_share else "Monthly cases by age group",
        labels={
            "case_month": "Month",
            "cases": "Share of cases (%)" if as_share else "Cases",
            "age_group": "Age group",
        },
    )
    for line in fig.data:
        line.line.width = 4 if line.name == highlight else 1.5

    chosen = counts[counts["age_group"] == highlight]
    if not chosen.empty:
        peak = chosen.loc[chosen["cases"].idxmax()]
        fig.add_scatter(
            x=[peak["case_month"]],
            y=[peak["cases"]],
            mode="markers+text",
            text=["Peak"],
            textposition="top center",
            marker={"color": PRIMARY, "size": 10},
            showlegend=False,
            hoverinfo="skip",
        )
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(rangeslider_visible=True)
    return fig


def line_chart(df, highlight, view, average):
    counts = count_cases_per_month_by_age(df)
    as_share = view == "Share of the month (%)"
    if as_share:
        counts = to_share_of_month(counts)
    if average:
        counts = smooth(counts)
    return build_line_chart(counts, highlight, as_share)


def age_table(df):
    counts = count_cases_per_month_by_age(df)
    total = counts.groupby("age_group")["cases"].sum()
    peaks = counts.loc[counts.groupby("age_group")["cases"].idxmax()].set_index("age_group")
    table = pd.DataFrame(
        {
            "Cases": total,
            "Share (%)": (total / total.sum() * 100).round(1),
            "Peak month": peaks["case_month"],
            "Cases in peak month": peaks["cases"],
        }
    )
    return table.reindex([age for age in AGE_ORDER if age in table.index])


### Sunburst ###
def sunburst_chart(df):
    data = keep_known(df, ["age_group", "sex"]).fillna({"death_yn": "Missing"})
    counts = data.groupby(["age_group", "sex", "death_yn"]).size().reset_index(name="cases")
    fig = px.sunburst(
        counts,
        path=["age_group", "sex", "death_yn"],
        values="cases",
        color="death_yn",
        color_discrete_map={"Yes": PRIMARY, "No": NEUTRAL, "Missing": LIGHT, "(?)": LIGHT},
        title="Cases by age group, then sex, then death outcome",
    )
    fig.update_traces(
        textinfo="label+percent parent",
        hovertemplate="%{label}<br>%{value:,} cases<br>%{percentParent:.1%} of the ring inside<extra></extra>",
    )
    fig.update_layout(height=600)
    return fig


def death_rates(df):
    data = keep_known(df, ["age_group", "sex", "death_yn"])
    data = data.assign(died=data["death_yn"] == "Yes")
    rates = data.groupby(["age_group", "sex"]).agg(cases=("died", "size"), deaths=("died", "sum"))
    rates = rates.reset_index()
    rates["rate"] = rates["deaths"] / rates["cases"] * 100
    return rates


def death_rate_chart(rates):
    fig = px.bar(
        rates,
        x="age_group",
        y="rate",
        color="sex",
        barmode="group",
        color_discrete_map={"Female": PRIMARY, "Male": NEUTRAL},
        category_orders={"age_group": AGE_ORDER},
        hover_data={"cases": ":,", "deaths": ":,", "rate": ":.2f"},
        title="Death rate by age group and sex (known outcomes only)",
        labels={"age_group": "Age group", "rate": "Death rate (%)", "sex": "Sex"},
    )
    fig.update_layout(height=600)
    return fig


### Treemap ###
def hospital_rates(df):
    data = keep_known(df, ["race", "ethnicity", "hosp_yn"])
    data = data.assign(hospitalized=data["hosp_yn"] == "Yes")
    rates = data.groupby(["race", "ethnicity"]).agg(
        cases=("hospitalized", "size"), hospitalized=("hospitalized", "sum")
    )
    rates = rates.reset_index()
    rates["rate"] = rates["hospitalized"] / rates["cases"] * 100
    rates["group"] = rates["race"] + " / " + rates["ethnicity"]
    return rates


def treemap_chart(df, color_by):
    if color_by == "Hospitalization rate":
        fig = px.treemap(
            hospital_rates(df),
            path=[px.Constant("All cases"), "race", "ethnicity"],
            values="cases",
            color="rate",
            color_continuous_scale=[LIGHT, PRIMARY],
            title="Known cases by race and ethnicity, coloured by hospitalization rate",
            labels={"rate": "Hospitalized (%)"},
        )
    else:
        data = keep_known(df, ["race", "ethnicity", "hosp_yn"])
        counts = data.groupby(["race", "ethnicity", "hosp_yn"]).size().reset_index(name="cases")
        fig = px.treemap(
            counts,
            path=[px.Constant("All cases"), "race", "ethnicity", "hosp_yn"],
            values="cases",
            color="hosp_yn",
            color_discrete_map={"Yes": PRIMARY, "No": NEUTRAL, "(?)": LIGHT},
            title="Known cases by race, then ethnicity, then hospitalization",
        )
    fig.update_traces(
        textinfo="label+percent parent",
        hovertemplate="%{label}<br>%{value:,} cases<br>%{percentParent:.1%} of the block above<extra></extra>",
    )
    fig.update_layout(height=600)
    return fig


def hospital_rate_chart(rates, min_cases):
    rates = rates[rates["cases"] >= min_cases].sort_values("rate").copy()
    rates["status"] = "Other groups"
    rates.loc[rates["rate"].idxmax(), "status"] = "Highest rate"
    fig = px.bar(
        rates,
        x="rate",
        y="group",
        orientation="h",
        color="status",
        color_discrete_map={"Highest rate": PRIMARY, "Other groups": NEUTRAL},
        hover_data={"cases": ":,", "hospitalized": ":,", "rate": ":.1f", "status": False},
        title=f"Hospitalization rate, groups with at least {min_cases} known cases",
        labels={"rate": "Hospitalized (%)", "group": "", "status": ""},
    )
    fig.update_layout(height=600)
    return fig


### Data quality ###
def data_quality(df):
    rows = []
    for column in ["age_group", "sex", "race", "ethnicity", "hosp_yn", "death_yn"]:
        known = len(keep_known(df, [column]))
        rows.append({"Column": column, "Known values": known, "Known (%)": round(known / len(df) * 100, 1)})
    return pd.DataFrame(rows)


df = load_data()
st.write("# Demography")
st.markdown("""*Who caught COVID-19, and who was hit hardest? This page looks at the cases in our
            sample through age, sex, race and ethnicity.*""")
st.markdown("""The **line chart** follows each age group month by month to show who drove each
            wave. The **sunburst** splits the cases by age group, then sex, then death outcome, with
            the death rate of each group beside it. The **treemap** compares how often cases from
            each racial and ethnic group ended up in the hospital. Use the filters to focus on some
            states or a period; every chart and number on the page follows them. Most cases have no
            recorded outcome, so every rate is computed only from the cases where it is known.""")
### Filters ###
with st.expander("Filters (they apply to every chart on this page)"):
    states = st.multiselect(
        "States", sorted(df["res_state"].unique()), placeholder="All states"
    )
    months = sorted(df["case_month"].unique())
    first_month, last_month = st.select_slider(
        "Months", options=months, value=(months[0], months[-1])
    )

df = filter_data(df, states, first_month, last_month)
if df.empty:
    st.warning("No cases match these filters.")
    st.stop()

death_rate, death_known = yes_rate(df, "death_yn")
hospital_rate, hospital_known = yes_rate(df, "hosp_yn")
cases_col, death_col, hospital_col = st.columns(3)
cases_col.metric("Cases", f"{len(df):,}")
death_col.metric("Death rate", f"{death_rate:.2f}%", help=f"Out of {death_known:,} cases with a known outcome")
hospital_col.metric("Hospitalized", f"{hospital_rate:.1f}%", help=f"Out of {hospital_known:,} cases with a known status")


### Line chart ###
st.subheader("Who drove each wave: cases over time by age group")
with st.container(border=True):
    highlight_col, view_col, average_col = st.columns([2, 2, 1])
    highlight = highlight_col.selectbox("Highlight an age group", AGE_ORDER, index=1)
    view = view_col.segmented_control(
        "Show", ["Number of cases", "Share of the month (%)"], default="Number of cases", required=True
    )
    average = average_col.checkbox("3-month average")

    if keep_known(df, ["age_group"]).empty:
        st.info("No cases with a known age group for these filters.")
    else:
        st.plotly_chart(line_chart(df, highlight, view, average))
        st.caption("Line chart of COVID-19 cases by age group (drag the slider under it to zoom)")
        with st.expander("Numbers behind the chart"):
            st.dataframe(age_table(df))


### Sunburst ###
st.subheader("Who dies: age, then sex, then outcome")
with st.container(border=True):
    sunburst_col, bars_col = st.columns([3, 2])
    sunburst_col.plotly_chart(sunburst_chart(df))
    sunburst_col.caption("Sunburst: click a slice to zoom in, click the centre to go back")

    rates = death_rates(df)
    if rates.empty:
        bars_col.info("No cases with a known outcome for these filters.")
    else:
        bars_col.plotly_chart(death_rate_chart(rates))
        bars_col.caption("Bars: deaths divided by cases with a known outcome (hover for the counts)")


### Treemap ###
st.subheader("Severity gaps: hospitalization by race and ethnicity")
with st.container(border=True):
    rates = hospital_rates(df)
    if rates.empty:
        st.info("No cases with a known race, ethnicity and hospitalization status for these filters.")
    else:
        color_col, min_col = st.columns(2)
        color_by = color_col.segmented_control(
            "Colour the treemap by",
            ["Hospitalized or not", "Hospitalization rate"],
            default="Hospitalized or not",
            required=True,
        )
        min_cases = min_col.slider("Minimum known cases per group (bar chart)", 10, 500, 100, step=10)

        treemap_col, bars_col = st.columns([3, 2])
        treemap_col.plotly_chart(treemap_chart(df, color_by))
        treemap_col.caption("Treemap: click a block to drill down")

        if (rates["cases"] >= min_cases).sum() >= 2:
            bars_col.plotly_chart(hospital_rate_chart(rates, min_cases))
            bars_col.caption("Bars: hospitalized cases divided by cases with a known status")
        else:
            bars_col.info("Lower the minimum number of cases to compare more groups.")


### Data quality ###
with st.expander("Data quality: how many cases have a known value?"):
    st.dataframe(data_quality(df), hide_index=True)
    st.caption("Empty values are left out of every rate on this page.")
