import streamlit as st


def init_page():
    st.set_page_config(
        page_title="Data Vizualisation Project",
        page_icon="📊",
    )


def home():
    st.write("# Data Vizualisation Selcuk - Paul - Ali")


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
