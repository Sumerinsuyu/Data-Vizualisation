"""Shared chart colors, so every page uses the same palette as the app theme."""

import streamlit as st

# Highlight color: read from .streamlit/config.toml so charts follow the theme.
PRIMARY = st.get_option("theme.primaryColor") or "#c41e3a"

# Everything that is not highlighted (not in the theme, so defined here).
NEUTRAL = "#949494"
