import pandas as pd
import plotly.express as px
import streamlit as st

from utils.colors import NEUTRAL, PRIMARY

MISSING = ["Missing", "Unknown"]
LIGHT = "#e0e0e0"
OUTCOME_COLORS = {"Yes": PRIMARY, "No": NEUTRAL, "Missing": LIGHT, "Unknown": LIGHT, "(?)": LIGHT}
AGE_ORDER = ["0 - 17 years", "18 to 49 years", "50 to 64 years", "65+ years"]


@st.cache_data
def load_data():
    df = pd.read_csv("data/covid_us_sample.csv")
    df["case_month"] = pd.to_datetime(df["case_month"], errors="coerce")
    return df.dropna(subset=["case_month"])


def known(df, cols):
    """Keep only rows where none of `cols` is Missing, Unknown or empty."""
    return df[~df[cols].isin(MISSING).any(axis=1) & df[cols].notna().all(axis=1)]


def order_ages(values):
    values = set(values)
    return [a for a in AGE_ORDER if a in values] + sorted(values - set(AGE_ORDER))


def known_rate(df, col):
    """Share of 'Yes' (in %) among rows where `col` is known, and how many rows that is."""
    data = known(df, [col])
    if data.empty:
        return None, 0
    return data[col].eq("Yes").mean() * 100, len(data)


def percent(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}%"


st.write("# Demography")
df_all = load_data()

with st.expander("Filters (apply to every chart on this page)"):
    chosen_states = st.multiselect(
        "States", sorted(df_all["res_state"].dropna().unique()), placeholder="All states"
    )
    first_month = df_all["case_month"].min().to_pydatetime()
    last_month = df_all["case_month"].max().to_pydatetime()
    start, end = st.slider(
        "Months", min_value=first_month, max_value=last_month,
        value=(first_month, last_month), format="YYYY-MM",
    )

df = df_all
if chosen_states:
    df = df[df["res_state"].isin(chosen_states)]
df = df[(df["case_month"] >= pd.Timestamp(start)) & (df["case_month"] <= pd.Timestamp(end))]
if df.empty:
    st.warning("No cases match these filters.")
    st.stop()

death_rate, n_death_known = known_rate(df, "death_yn")
hosp_rate, n_hosp_known = known_rate(df, "hosp_yn")
col_1, col_2, col_3 = st.columns(3)
col_1.metric("Cases in selection", f"{len(df):,}")
col_2.metric("Death rate (known outcomes)", percent(death_rate), help=f"Based on {n_death_known:,} cases")
col_3.metric("Hospitalized (known status)", percent(hosp_rate), help=f"Based on {n_hosp_known:,} cases")


def count_cases_per_month_by_age(df):
    return (
        known(df, ["age_group"])
        .groupby(["case_month", "age_group"])
        .size()
        .unstack(fill_value=0)
        .stack()
        .reset_index(name="cases")
    )


def to_share_of_month(counts):
    """Turn counts into each age group's share (%) of that month's cases."""
    counts = counts.copy()
    month_total = counts.groupby("case_month")["cases"].transform("sum").replace(0, float("nan"))
    counts["cases"] = counts["cases"] / month_total * 100
    return counts


def build_line_chart(counts, highlight, smooth, as_share, peak):
    counts = to_share_of_month(counts) if as_share else counts.copy()
    if smooth:
        counts["cases"] = counts.groupby("age_group")["cases"].transform(
            lambda s: s.rolling(3, min_periods=1).mean()
        )
    ages = order_ages(counts["age_group"].unique())
    fig = px.line(
        counts,
        x="case_month",
        y="cases",
        color="age_group",
        color_discrete_map={a: PRIMARY if a == highlight else NEUTRAL for a in ages},
        category_orders={"age_group": ages},
        title="Share of the month's cases by age group" if as_share else "Monthly cases by age group",
        labels={
            "case_month": "Month",
            "cases": "Share of cases (%)" if as_share else "Cases",
            "age_group": "Age group",
        },
    )
    for trace in fig.data:
        trace.line.width = 4 if trace.name == highlight else 1.5
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(rangeslider_visible=True)
    if as_share:
        fig.update_yaxes(ticksuffix="%", rangemode="tozero")
    else:
        fig.add_annotation(
            x=peak["case_month"].strftime("%Y-%m-%d"), y=float(peak["cases"]),
            text=f"Peak: {peak['case_month']:%b %Y}", showarrow=True, arrowhead=2, ax=-60, ay=-30,
        )
    return fig


def age_summary(counts):
    total = counts.groupby("age_group")["cases"].sum()
    peaks = counts.loc[counts.groupby("age_group")["cases"].idxmax()].set_index("age_group")
    table = pd.DataFrame({
        "Total cases": total,
        "Share of cases (%)": (total / total.sum() * 100).round(1),
        "Peak month": peaks["case_month"].dt.strftime("%Y-%m"),
        "Peak cases": peaks["cases"],
    })
    return table.reindex(order_ages(table.index)).rename_axis("Age group").reset_index()


def show_line_section(df):
    st.subheader("Who drove each wave: cases over time by age group")
    counts = count_cases_per_month_by_age(df)
    if counts.empty:
        st.info("No cases with a known age group in this selection.")
        return
    ages = order_ages(counts["age_group"].unique())

    col_a, col_b, col_c = st.columns([2, 2, 1])
    highlight = col_a.selectbox(
        "Highlight an age group", ages,
        index=ages.index("18 to 49 years") if "18 to 49 years" in ages else 0,
    )
    view = col_b.radio("Show", ["Number of cases", "Share of the month's cases (%)"], horizontal=True)
    smooth = col_c.checkbox("3-month average")
    as_share = view.startswith("Share")

    chosen = counts[counts["age_group"] == highlight]
    peak = chosen.nlargest(1, "cases").iloc[0]
    st.markdown(
        f"The **{highlight}** group peaks in **{peak['case_month']:%B %Y}** "
        f"with **{int(peak['cases']):,}** cases in our sample. In total it accounts for "
        f"**{chosen['cases'].sum() / counts['cases'].sum() * 100:.1f}%** of cases with a known age."
    )
    with st.container(border=True):
        st.plotly_chart(build_line_chart(counts, highlight, smooth, as_share, peak))
        st.caption("Line chart of COVID-19 cases by age group (drag the slider below to zoom)")
    with st.expander("Numbers behind the chart"):
        st.dataframe(age_summary(counts), hide_index=True)


show_line_section(df)


def build_sunburst(df, hide_unknown):
    cols = ["age_group", "sex", "death_yn"]
    data = known(df, cols) if hide_unknown else df[cols].fillna("Missing")
    counts = data.groupby(cols).size().reset_index(name="cases")
    return px.sunburst(
        counts,
        path=cols,
        values="cases",
        color="death_yn",
        color_discrete_map=OUTCOME_COLORS,
        title="Cases split by age group, sex and death outcome",
    )


def death_rate_table(df):
    data = known(df, ["age_group", "sex", "death_yn"])
    data = data.assign(died=data["death_yn"].eq("Yes"))
    table = (
        data.groupby(["age_group", "sex"])
        .agg(cases=("died", "size"), deaths=("died", "sum"))
        .reset_index()
    )
    table["death_rate"] = table["deaths"] / table["cases"] * 100
    table["label"] = table["death_rate"].round(1).astype(str) + "% (n=" + table["cases"].astype(str) + ")"
    return table


def build_death_rate_bars(table):
    return px.bar(
        table,
        x="age_group",
        y="death_rate",
        color="sex",
        barmode="group",
        text="label",
        color_discrete_map={"Female": PRIMARY, "Male": NEUTRAL},
        category_orders={"age_group": order_ages(table["age_group"].unique())},
        hover_data={"cases": ":,", "deaths": ":,", "death_rate": ":.2f", "label": False},
        title="Death rate by age group and sex",
        labels={"age_group": "Age group", "death_rate": "Death rate (%)", "sex": "Sex"},
    )


def show_sunburst_section(df):
    st.subheader("Who dies: age, then sex, then outcome")
    table = death_rate_table(df)
    if table.empty:
        st.info("No cases with a known age, sex and outcome in this selection.")
        return

    n_known, n_deaths = int(table["cases"].sum()), int(table["deaths"].sum())
    by_age = table.groupby("age_group")[["cases", "deaths"]].sum()
    by_age["rate"] = by_age["deaths"] / by_age["cases"] * 100
    by_age = by_age.sort_values("rate")
    sentence = (
        f"Among the **{n_known:,}** cases with a known outcome (**{n_deaths:,}** deaths), the death "
        f"rate is highest for **{by_age.index[-1]}** (**{by_age['rate'].iloc[-1]:.1f}%**) and lowest "
        f"for **{by_age.index[0]}** (**{by_age['rate'].iloc[0]:.2f}%**)."
    )
    by_sex = table.groupby("sex")[["cases", "deaths"]].sum()
    if {"Female", "Male"} <= set(by_sex.index):
        rates = by_sex["deaths"] / by_sex["cases"] * 100
        sentence += (
            f" Men: **{rates['Male']:.1f}%**, women: **{rates['Female']:.1f}%** "
            "(older groups are over-represented among deaths, so compare within an age group)."
        )
    st.markdown(sentence)

    hide_unknown = st.checkbox("Hide Missing/Unknown values in the sunburst", value=True, key="sun_known")
    left, right = st.columns([3, 2])
    with left.container(border=True):
        fig_sun = build_sunburst(df, hide_unknown)
        fig_sun.update_traces(
            textinfo="label+percent parent",
            hovertemplate="%{label}<br>Cases: %{value:,}<br>%{percentParent:.1%} of parent<extra></extra>",
        )
        fig_sun.update_layout(height=600)
        st.plotly_chart(fig_sun)
        st.caption("Sunburst: age group > sex > death (click a slice to zoom in, click the centre to go back)")
    with right.container(border=True):
        fig_bar = build_death_rate_bars(table)
        fig_bar.update_traces(textposition="outside", cliponaxis=False)
        fig_bar.update_layout(height=600, legend_title_text="")
        fig_bar.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_bar)
        st.caption("Bars: death rate among cases with a known outcome, with the number of cases (n)")
    st.caption(
        "Most cases have no recorded outcome, so rates are based only on cases where death_yn is known. "
        "Small groups (low n) can swing a lot."
    )


show_sunburst_section(df)
