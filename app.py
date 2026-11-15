import streamlit as st


def init_page():
    st.set_page_config(
        page_title="Data Vizualisation Project",
        page_icon="📊",
    )


def page_section(page, image, title, author, description):
    with st.container(border=True):
        st.image(image, width="stretch")
        st.subheader(title)
        st.caption(f"By {author}")
        st.markdown(description)
        st.page_link(page, label=f"Open {title}", icon="➡️")


def home():
    st.write("# COVID-19 in the United States, 2020–2024")
    st.caption("Data Visualization project by Selcuk, Paul and Ali")
    st.image("static/images/home_banner.svg", width="stretch")

    st.markdown("""This dashboard explores COVID-19 cases in the United States through the CDC's
                *COVID-19 Case Surveillance Public Use Data with Geography*. Our sample holds about
                88,000 cases from January 2020 to May 2024, covering the 50 states and Washington
                DC. Each state is represented in proportion to its real number of cases, and rows
                missing the month, state, age group or sex were removed.""")
    st.markdown("""The dashboard is split into three pages. Each one looks at the same cases from a
                different angle: where and when they happened, who they affected, and how
                serious they were.""")

    geography_col, demography_col, outcomes_col = st.columns(3)

    with geography_col:
        page_section(
            "pages/page_paul.py",
            "static/images/home_geography.jpg",
            "Geography and time",
            "Paul",
            """How the pandemic moved across the country. An animated bar chart follows the ten
            states with the most cases month by month, a map shows where the cases were
            concentrated, and a heatmap shows when each wave hit each state, with details for
            any state you pick.""",
        )

    with demography_col:
        page_section(
            "pages/page_ali.py",
            "static/images/home_demography.jpg",
            "Demography",
            "Ali",
            """Who the cases were. A line chart shows which age groups drove each wave, a
            sunburst breaks cases down by age, sex and death outcome, and a treemap compares
            hospitalization between racial and ethnic groups.""",
        )

    with outcomes_col:
        page_section(
            "pages/page_selcuk.py",
            "static/images/home_outcomes.jpg",
            "Outcomes",
            "Selcuk",
            """How serious the cases were. A waffle chart compares how many of every 100 cases end
            up in hospital for any two profiles, or asks a what-if question of a logistic
            regression. A parallel categories chart shows how age, sex, symptoms and case type
            combine, and a mosaic shows who fills the hospital beds, wave by wave.""",
        )

    st.caption("""Photos (public domain, via Wikimedia Commons): United States at night, NASA Earth
               Observatory/NOAA NGDC · COVID-19 vaccination, U.S. Department of Agriculture ·
               ICU aboard USNS Comfort, U.S. Navy Medicine.""")


def init_sidebar():
    return st.navigation(
        [
            st.Page(home, title="Home", default=True),
            st.Page("pages/page_paul.py", title="Geography and time (Paul)"),
            st.Page("pages/page_selcuk.py", title="Outcomes (Selcuk)"),
            st.Page("pages/page_ali.py", title="Demography (Ali)"),
        ]
    )


st.set_page_config(layout="wide")
init_page()
pg = init_sidebar()
pg.run()
