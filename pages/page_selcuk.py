"""Outcomes page: who ends up in hospital?

Three views of the same question, each with its own angle:
  1. Waffle chart         - hospitalizations per 100 cases: compare two profiles, or ask a what-if
                            question of a logistic regression
  2. Parallel categories  - how risk factors combine
  3. Mosaic (Marimekko)   - who fills the hospital beds, wave by wave

Only real records are used. A case counts only when its hospitalization status is
known (hosp_yn is Yes or No); everything else is left out instead of guessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from utils.colors import PRIMARY

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "covid_us_sample.csv"

AGE_MAP = {"0 - 17 years": "0–17", "18 to 49 years": "18–49", "50 to 64 years": "50–64", "65+ years": "65+"}
AGE_ORDER = list(AGE_MAP.values())
SEXES = ["Female", "Male"]
SYMPTOMS = ["Symptomatic", "Asymptomatic"]
CASE_MAP = {"Laboratory-confirmed case": "Confirmed", "Probable Case": "Probable"}
CASE_TYPES = list(CASE_MAP.values())
OUTCOMES = ["Hospitalized", "Not hospitalized"]
# Calendar periods (approximate, not variant sequencing): used to see how severity moved over time.
WAVES = ["Early (to Jun 2021)", "Delta (Jul–Nov 2021)", "Omicron (Dec 2021–22)", "Late (2023+)"]

# Column of the `cases` table behind every selectable dimension, and its category order.
DIM_COL = {
    "Age group": "age_group",
    "Sex": "sex",
    "Symptoms": "symptom_status",
    "Case type": "current_status",
    "Hospitalized": "outcome",
}
ORDER = {
    "age_group": AGE_ORDER,
    "sex": SEXES,
    "symptom_status": SYMPTOMS,
    "current_status": CASE_TYPES,
    "outcome": OUTCOMES,
    "wave": WAVES,
}

LIGHT = "#d9d9d9"
SMALL_GROUP = 100  # below this many cases a rate is shaky
Z95 = 1.96


# =============================================================================
# DATA
# =============================================================================
@st.cache_data
def load_cases():
    """Return (cases, total_rows).

    `cases` has one row per (age_group, sex, symptom_status, current_status, wave, outcome)
    with the number of cases `n` and how many of them were hospitalized `k`.
    Every number on this page is derived from this small table.
    """
    columns = ["age_group", "sex", "symptom_status", "current_status", "hosp_yn", "case_month"]
    raw = pd.read_csv(DATA_PATH, usecols=columns, dtype=str)
    known = raw[
        raw["hosp_yn"].isin(["Yes", "No"])
        & raw["age_group"].isin(AGE_MAP)
        & raw["sex"].isin(SEXES)
        & raw["current_status"].isin(CASE_MAP)
        & raw["case_month"].notna()
    ].copy()
    known["age_group"] = known["age_group"].map(AGE_MAP)
    known["current_status"] = known["current_status"].map(CASE_MAP)
    known["symptom_status"] = known["symptom_status"].where(known["symptom_status"].isin(SYMPTOMS), "Unknown")
    month = known["case_month"]  # "YYYY-MM" strings sort chronologically
    known["wave"] = np.select([month <= "2021-06", month <= "2021-11", month <= "2022-12"], WAVES[:3], default=WAVES[3])
    known["outcome"] = np.where(known["hosp_yn"] == "Yes", OUTCOMES[0], OUTCOMES[1])
    keys = ["age_group", "sex", "symptom_status", "current_status", "wave", "outcome"]
    cases = known.groupby(keys, as_index=False).size().rename(columns={"size": "n"})
    cases["k"] = cases["n"].where(cases["outcome"] == OUTCOMES[0], 0)
    return cases, len(raw)


def wilson_interval(k, n):
    """95% Wilson score interval for a proportion, in percent. NaN where n == 0."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    safe_n = np.where(n > 0, n, np.nan)
    p = k / safe_n
    denom = 1 + Z95**2 / safe_n
    center = (p + Z95**2 / (2 * safe_n)) / denom
    half = Z95 * np.sqrt(p * (1 - p) / safe_n + Z95**2 / (4 * safe_n**2)) / denom
    return (center - half) * 100, (center + half) * 100


def rate_table(cases, by):
    """Cases, hospitalized, rate and 95% interval for every combination of the `by` columns."""
    table = cases.groupby(by, as_index=False).agg(n=("n", "sum"), k=("k", "sum"))
    table["rate"] = table["k"] / table["n"] * 100
    table["lo"], table["hi"] = wilson_interval(table["k"], table["n"])
    return table


def percent(k, n):
    return k / n * 100 if n else None


try:
    cases, total_rows = load_cases()
except FileNotFoundError:
    st.error("data/covid_us_sample.csv is missing. Run `python scripts/create_dataset.py` first.")
    st.stop()
except ValueError as error:  # missing columns or an unreadable file
    st.error(
        f"data/covid_us_sample.csv does not look like the expected CDC sample ({error}). "
        "Re-create it with `python scripts/create_dataset.py`."
    )
    st.stop()

if cases.empty:
    st.error("The dataset has no cases with a known hospitalization status.")
    st.stop()

n_known, n_hosp = int(cases["n"].sum()), int(cases["k"].sum())
age_rates = rate_table(cases, ["age_group"]).set_index("age_group").reindex(AGE_ORDER)


# =============================================================================
# RISK MODEL: logistic regression behind the "What if?" mode
# =============================================================================
MODEL_FACTORS = [  # (label, column, levels, reference level)
    ("Age group", "age_group", AGE_ORDER, AGE_ORDER[1]),
    ("Sex", "sex", SEXES, SEXES[0]),
    ("Symptoms", "symptom_status", SYMPTOMS + ["Unknown"], SYMPTOMS[0]),
    ("Case type", "current_status", CASE_TYPES, CASE_TYPES[0]),
    ("Wave", "wave", WAVES, WAVES[0]),
]
# Which factors go into each model when we ask "how much does each factor add?"
FACTOR_SETS = {
    "Age only": ["Age group"],
    "Age + case type": ["Age group", "Case type"],
    "Age + sex + symptoms + case type": ["Age group", "Sex", "Symptoms", "Case type"],
    "All five factors": None,
}


def design_matrix(frame, labels=None):
    """One-hot encoding of the chosen factors; the reference level of each factor is the baseline."""
    factors = [f for f in MODEL_FACTORS if labels is None or f[0] in labels]
    columns = [(frame[col] == level).to_numpy(float) for _, col, levels, ref in factors for level in levels if level != ref]
    return np.column_stack(columns)


def new_classifier():
    # C is huge so the fit is the plain (unpenalized) maximum-likelihood one; newton-cholesky converges
    # exactly, while the default lbfgs stops early and can be off by more than a point.
    return LogisticRegression(C=1e6, solver="newton-cholesky", tol=1e-10, max_iter=200)


@st.cache_resource(show_spinner="Fitting the risk model…")
def fit_risk_model(_cases):
    """Fit on every case and report honest, cross-validated quality (5 folds, never scored on its own training data)."""
    rows = _cases.loc[_cases.index.repeat(_cases["n"])]  # one row per case
    y = (rows["outcome"] == OUTCOMES[0]).to_numpy(int)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    report, full_predictions = [], None
    for name, labels in FACTOR_SETS.items():
        X = design_matrix(rows, labels)
        predictions, scores = np.zeros(len(y)), []
        for train, test in folds.split(X, y):
            predictions[test] = new_classifier().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
            scores.append(roc_auc_score(y[test], predictions[test]))
        report.append({"Factors in the model": name, "AUC": float(np.mean(scores)), "Spread across folds (±)": float(np.std(scores))})
        if labels is None:
            full_predictions = predictions
    quintile = pd.qcut(pd.Series(full_predictions).rank(method="first"), 5, labels=False)
    calibration = (
        pd.DataFrame({"predicted": full_predictions * 100, "observed": y * 100.0, "quintile": quintile})
        .groupby("quintile")
        .agg(predicted=("predicted", "mean"), observed=("observed", "mean"), cases=("observed", "size"))
    )
    return {
        "model": new_classifier().fit(design_matrix(rows), y),
        "report": pd.DataFrame(report),
        "calibration": calibration,
        "brier": float(brier_score_loss(y, full_predictions)),
        "brier_baseline": float(np.mean((y - y.mean()) ** 2)),
        "cases": len(y),
        "hospitalized": int(y.sum()),
    }


def predict_risk(model, profiles):
    """Predicted hospitalization probability (in %) for a list of profiles ({column: value})."""
    return model.predict_proba(design_matrix(pd.DataFrame(profiles)))[:, 1] * 100


# =============================================================================
# CONTROL STATE (defaults live here so "Reset" can restore them)
# =============================================================================
DEFAULTS = {
    "wf_a_age": "0–17",
    "wf_a_sex": "All",
    "wf_a_sym": "All",
    "wf_a_case": "All",
    "wf_b_age": "65+",
    "wf_b_sex": "All",
    "wf_b_sym": "All",
    "wf_b_case": "All",
    "wf_mode": "Compare two profiles",
    "wi_age": "50–64",
    "wi_sex": "Male",
    "wi_sym": "Symptomatic",
    "wi_case": "Confirmed",
    "wi_wave": "Early (to Jun 2021)",
    "wi_factor": "Age group",
    "wi_value": "65+",
    "pc_dims": ["Age group", "Sex", "Symptoms", "Hospitalized"],
    "pc_color": "Outcome",
    "pc_min": 25,
    "pc_hover": "Hover a block",
    "mo_spot": "All",
    "mo_equal": False,
}


def fresh(value):
    return list(value) if isinstance(value, list) else value


for _key, _value in DEFAULTS.items():
    st.session_state.setdefault(_key, fresh(_value))
st.session_state.setdefault("reset_count", 0)


def reset_view():
    st.session_state.update({k: fresh(v) for k, v in DEFAULTS.items()})
    st.session_state["reset_count"] += 1  # a new mosaic key restarts its animation


def set_state(**values):
    """Callback helper for the quick-view buttons."""
    st.session_state.update({k: fresh(v) for k, v in values.items()})


# =============================================================================
# HEADER
# =============================================================================
head_left, head_right = st.columns([5, 1])
head_left.write("# Outcomes: who ends up in hospital?")
head_right.button("Reset all controls", on_click=reset_view, help="Put every control back to its starting position.")
st.markdown(
    """*Catching COVID-19 and landing in hospital are two very different stories. Using only the
    cases where hospitalization was actually recorded, this page shows how many of every 100 cases
    end in hospital, how risk factors combine, and who really fills the hospital beds.*"""
)

top_age = age_rates["rate"].idxmax()
m1, m2, m3 = st.columns(3)
m1.metric(
    "Cases with known status",
    f"{n_known:,}",
    help=f"Out of {total_rows:,} sampled cases. The rest have no recorded hospitalization status and are left out.",
)
m2.metric("Hospitalization rate", f"{percent(n_hosp, n_known):.1f}%", help=f"{n_hosp:,} of {n_known:,} cases")
m3.metric("Highest-risk age group", f"{top_age} years", delta=f"{age_rates.loc[top_age, 'rate']:.1f}% hospitalized", delta_color="off")


# =============================================================================
# 1. WAFFLE CHART: HOSPITALIZATION PER 100 CASES (compare profiles / what if?)
# =============================================================================
PROFILE_FACTORS = [  # (key, label, column, options)
    ("age", "Age group", "age_group", AGE_ORDER),
    ("sex", "Sex", "sex", SEXES),
    ("sym", "Symptoms", "symptom_status", SYMPTOMS),
    ("case", "Case type", "current_status", CASE_TYPES),
]
GRID = 10  # 10 x 10 squares = 100 cases
PALE_RED = "#efc4cb"
WF_MODES = ["Compare two profiles", "What if?"]


def any_label(value):
    return "Any" if value == "All" else value


def profile_counts(data, picks):
    """(hospitalized, cases) for a profile. 'All' means: do not filter on that factor."""
    for (_, _, col, _), pick in zip(PROFILE_FACTORS, picks):
        if pick != "All":
            data = data[data[col] == pick]
    return int(data["k"].sum()), int(data["n"].sum())


def describe_profile(picks):
    parts = [f"age {p}" if key == "age" else p for (key, *_), p in zip(PROFILE_FACTORS, picks) if p != "All"]
    return " · ".join(parts) if parts else "all cases"


def build_waffle(rate, lo, hi, hover, title, band=True):
    """Unit chart: one square = one case out of 100, filled from the bottom left.

    Dark red = the rate (rounded to whole cases); pale red = how much higher the true rate could
    plausibly be (upper end of the 95% interval, only for observed rates); grey = the rest.
    """
    observed = int(rate + 0.5)
    upper = max(observed, int(hi + 0.5)) if band else observed
    position = np.arange(GRID * GRID)
    state = np.where(position < observed, 0, np.where(position < upper, 1, 2))
    xs, ys = position % GRID, position // GRID

    fig = go.Figure()
    traces = [(0, "Hospitalized", PRIMARY)] + ([(1, "Plausible upper range (95% interval)", PALE_RED)] if band else []) + [(2, "Not hospitalized", LIGHT)]
    for code, name, color in traces:
        mask = state == code
        fig.add_scatter(
            x=xs[mask],
            y=ys[mask],
            mode="markers",
            name=name,
            marker=dict(symbol="square", size=28, color=color, line=dict(color="white", width=2)),
            hovertext=[hover[code]] * int(mask.sum()),
            hoverinfo="text",
        )
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=14)),
        height=430,
        margin=dict(t=55, b=75, l=65, r=10),
        legend=dict(orientation="h", x=0, y=-0.1, title_text=""),
    )
    fig.update_xaxes(visible=False, range=[-0.6, GRID - 0.4], fixedrange=True)
    fig.update_yaxes(
        range=[-0.6, GRID - 0.4],
        tickmode="array",
        tickvals=list(range(GRID)),
        ticktext=[str((row + 1) * GRID) for row in range(GRID)],
        title="Cases (cumulative, per 100)",
        scaleanchor="x",
        showgrid=False,
        zeroline=False,
        fixedrange=True,
    )
    return fig


def observed_waffle(k, n, title):
    """Waffle for an observed rate (k hospitalized out of n cases), with its 95% interval."""
    if n == 0:
        return build_waffle(0.0, 0.0, 0.0, {0: "No cases", 1: "No cases", 2: "No cases for this profile"}, title)
    rate = k / n * 100
    lo, hi = (float(v[0]) for v in wilson_interval([k], [n]))
    hover = {
        0: f"<b>Hospitalized</b><br>{rate:.1f} of every 100 cases<br>{k:,} of {n:,} cases<br>95% interval: {lo:.1f}% to {hi:.1f}%",
        1: f"<b>Plausible range</b><br>The true rate could be as high as {hi:.1f}%<br>(95% interval, {n:,} cases)",
        2: f"<b>Not hospitalized</b><br>{100 - rate:.1f} of every 100 cases",
    }
    return build_waffle(rate, lo, hi, hover, title)


def model_waffle(rate, title):
    """Waffle for a model estimate (no interval)."""
    hover = {
        0: f"<b>Hospitalized (model estimate)</b><br>{rate:.1f} of every 100 cases like this",
        1: "",
        2: f"<b>Not hospitalized (model estimate)</b><br>{100 - rate:.1f} of every 100 cases like this",
    }
    return build_waffle(rate, rate, rate, hover, title, band=False)


def rate_ratio(k_a, n_a, k_b, n_b):
    """Rate ratio B / A with a 95% interval (log method); None when a ratio is not defined."""
    if min(k_a, k_b, n_a, n_b) == 0:
        return None
    ratio = (k_b / n_b) / (k_a / n_a)
    se = np.sqrt(1 / k_a - 1 / n_a + 1 / k_b - 1 / n_b)
    return ratio, ratio * np.exp(-Z95 * se), ratio * np.exp(Z95 * se)


def comparison_sentence(a, b):
    ratio = rate_ratio(*a, *b)
    if ratio is None:
        return "One of the profiles has no hospitalized cases (or no cases at all), so a ratio cannot be computed."
    value, lo, hi = ratio
    if abs(value - 1) < 1e-9:
        return "Both profiles have the **same** hospitalization rate."
    higher, lower = ("B", "A") if value > 1 else ("A", "B")
    if value < 1:
        value, lo, hi = 1 / value, 1 / hi, 1 / lo
    text = f"Profile **{higher}** is hospitalized **{value:.1f}×** as often as Profile **{lower}** (95% interval {lo:.1f}–{hi:.1f})."
    return text + (" The interval includes 1, so this difference could be due to chance." if lo <= 1 else "")


def profiles_overlap(picks_a, picks_b):
    """True when some case could belong to both profiles ('All' matches anything)."""
    return all(a == "All" or b == "All" or a == b for a, b in zip(picks_a, picks_b))


def show_profile(prefix, label):
    """Pickers + waffle chart for one observed profile. Returns ((hospitalized, cases), picks)."""
    with st.container(border=True):
        st.markdown(f"**{label}**")
        columns = st.columns(2)
        picks = [
            columns[i % 2].selectbox(title, ["All"] + options, key=f"wf_{prefix}_{key}", format_func=any_label)
            for i, (key, title, _, options) in enumerate(PROFILE_FACTORS)
        ]
        k, n = profile_counts(cases, picks)
        st.plotly_chart(observed_waffle(k, n, f"{label}: {describe_profile(picks)}"), key=f"waffle_{prefix}", width="stretch", config={"displayModeBar": False})
        if n == 0:
            st.info("No recorded cases match this profile.")
        else:
            lo, hi = (float(v[0]) for v in wilson_interval([k], [n]))
            st.markdown(
                f"**{k / n * 100:.0f} of every 100** cases end in hospital  \n"
                f":gray[{k:,} of {n:,} cases ({k / n * 100:.1f}%) · 95% interval {lo:.1f}–{hi:.1f}%]"
            )
            if n < SMALL_GROUP:
                st.caption(f":orange[Small group ({n} cases): the pale band is wide, treat this rate as rough.]")
    return (k, n), picks


def profile_state(first, second):
    """Session-state values that load two profiles into the pickers."""
    values = {}
    for prefix, picks in (("a", first), ("b", second)):
        for (key, *_), pick in zip(PROFILE_FACTORS, picks):
            values[f"wf_{prefix}_{key}"] = pick
    return values


WF_VIEWS = {
    "Youngest vs oldest": (("0–17", "All", "All", "All"), ("65+", "All", "All", "All")),
    "Female vs male": (("All", "Female", "All", "All"), ("All", "Male", "All", "All")),
    "Symptomatic vs not": (("All", "All", "Symptomatic", "All"), ("All", "All", "Asymptomatic", "All")),
    "Confirmed vs probable": (("All", "All", "All", "Confirmed"), ("All", "All", "All", "Probable")),
}


def show_compare():
    st.caption("Quick comparisons")
    view_cols = st.columns(len(WF_VIEWS))
    for col, (name, (first, second)) in zip(view_cols, WF_VIEWS.items()):
        col.button(name, key=f"wf_view_{name}", on_click=set_state, kwargs=profile_state(first, second), width="stretch")

    summary = st.container()
    col_a, col_b = st.columns(2)
    with col_a:
        counts_a, picks_a = show_profile("a", "Profile A")
    with col_b:
        counts_b, picks_b = show_profile("b", "Profile B")
    summary.markdown(comparison_sentence(counts_a, counts_b))
    if profiles_overlap(picks_a, picks_b):
        summary.caption("These profiles overlap (some cases belong to both), so the interval above is wider than it needs to be.")


# ---- What if? -----------------------------------------------------------------------------
WI_KEYS = {"Age group": "wi_age", "Sex": "wi_sex", "Symptoms": "wi_sym", "Case type": "wi_case", "Wave": "wi_wave"}
WI_COLUMNS = {label: col for label, col, _, _ in MODEL_FACTORS}
WI_LEVELS = {"Age group": AGE_ORDER, "Sex": SEXES, "Symptoms": SYMPTOMS, "Case type": CASE_TYPES, "Wave": WAVES}


def baseline_profile():
    return {WI_COLUMNS[label]: st.session_state[key] for label, key in WI_KEYS.items()}


def describe_person(profile):
    wave = profile["wave"].split(" (")[0]
    return f"{profile['age_group']} yrs · {profile['sex']} · {profile['symptom_status']} · {profile['current_status']} · {wave}"


def exact_counts(data, profile):
    """(hospitalized, cases) observed for exactly this profile."""
    for col, value in profile.items():
        data = data[data[col] == value]
    return int(data["k"].sum()), int(data["n"].sum())


def single_changes(model, base):
    """Model estimate after changing exactly one factor of the baseline, biggest move first."""
    options = [(label, level, {**base, WI_COLUMNS[label]: level}) for label in WI_KEYS for level in WI_LEVELS[label] if level != base[WI_COLUMNS[label]]]
    risks = predict_risk(model, [profile for _, _, profile in options])
    start = predict_risk(model, [base])[0]
    table = pd.DataFrame(
        {
            "Change": [f"{label} → {level}" for label, level, _ in options],
            "Model estimate (%)": risks,
            "Change (points)": risks - start,
            "Relative (×)": risks / start,
        }
    )
    return table.reindex(table["Change (points)"].abs().sort_values(ascending=False).index)


def set_change(factor, value):
    st.session_state["wi_factor"], st.session_state["wi_value"] = factor, value


def change_older():
    index = AGE_ORDER.index(st.session_state["wi_age"])
    set_change("Age group", AGE_ORDER[index + 1] if index + 1 < len(AGE_ORDER) else AGE_ORDER[index - 1])


def change_other(label):
    current = st.session_state[WI_KEYS[label]]
    set_change(label, next(level for level in WI_LEVELS[label] if level != current))


def change_omicron():
    set_change("Wave", WAVES[2] if st.session_state["wi_wave"] != WAVES[2] else WAVES[1])


def model_quality(fit):
    """Plain-language report on how far the model can be trusted."""
    report, calibration = fit["report"], fit["calibration"]
    full = report[report["Factors in the model"] == "All five factors"].iloc[0]
    age_only = report[report["Factors in the model"] == "Age only"].iloc[0]
    st.markdown(
        f"The model is a **logistic regression** (scikit-learn) fitted on **{fit['cases']:,}** cases, **{fit['hospitalized']:,}** of them hospitalized. "
        "Every figure below is cross-validated: five times it is fitted on 80% of the cases and scored on the 20% it has never seen."
    )
    q1, q2, q3 = st.columns(3)
    q1.metric("AUC, all five factors", f"{full['AUC']:.2f}", help="0.5 = coin flip, 1.0 = perfect. It is the chance that the model gives a higher risk to a random hospitalized case than to a random non-hospitalized one.")
    q2.metric("AUC, age alone", f"{age_only['AUC']:.2f}", help="What the age group alone achieves.")
    q3.metric(
        "Brier score (lower is better)",
        f"{fit['brier']:.4f}",
        help=f"Average squared error of the predicted probabilities. A model that always predicts the overall rate scores {fit['brier_baseline']:.4f}.",
    )
    st.markdown("**How much does each factor add?**")
    st.dataframe(
        report,
        hide_index=True,
        width="stretch",
        column_config={
            "AUC": st.column_config.ProgressColumn("AUC", format="%.3f", min_value=0.5, max_value=1.0),
            "Spread across folds (±)": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.markdown("**Do the predicted rates match reality?** Cases grouped into five risk levels, from lowest to highest predicted risk:")
    out = calibration.rename(columns={"predicted": "Predicted (%)", "observed": "Observed (%)", "cases": "Cases"})
    out.index = [f"Level {i + 1}" for i in range(len(out))]
    st.dataframe(
        out,
        width="stretch",
        column_config={
            "Predicted (%)": st.column_config.NumberColumn(format="%.1f"),
            "Observed (%)": st.column_config.NumberColumn(format="%.1f"),
            "Cases": st.column_config.NumberColumn(format="%d"),
        },
    )
    st.caption(
        "Reading: the model is well calibrated for groups of cases (predicted and observed rates are close), but an AUC around "
        f"{full['AUC']:.2f} means it cannot pick out individual patients reliably. Age does most of the work. "
        "It has no interaction terms, so every factor multiplies the odds by the same amount for everyone."
    )


def show_what_if():
    fit = fit_risk_model(cases)
    model = fit["model"]

    st.markdown("**1 · Describe a person**")
    pick_cols = st.columns(3) + st.columns(3)
    for column, (label, key) in zip(pick_cols, WI_KEYS.items()):
        column.selectbox(label, WI_LEVELS[label], key=key)
    base = baseline_profile()

    st.markdown("**2 · Change one thing**")
    quick = st.columns(5)
    quick[0].button("One age step older", key="wi_q_age", on_click=change_older, width="stretch")
    quick[1].button("Other sex", key="wi_q_sex", on_click=change_other, args=("Sex",), width="stretch")
    quick[2].button("Other symptom status", key="wi_q_sym", on_click=change_other, args=("Symptoms",), width="stretch")
    quick[3].button("Other case type", key="wi_q_case", on_click=change_other, args=("Case type",), width="stretch")
    quick[4].button("Omicron wave", key="wi_q_wave", on_click=change_omicron, width="stretch")
    c1, c2 = st.columns(2)
    factor = c1.selectbox("What changes", list(WI_KEYS), key="wi_factor")
    levels = WI_LEVELS[factor]
    if st.session_state["wi_value"] not in levels:  # the factor changed under an old value
        st.session_state["wi_value"] = next((level for level in levels if level != base[WI_COLUMNS[factor]]), levels[0])
    value = c2.selectbox("…to", levels, key="wi_value")

    changed = {**base, WI_COLUMNS[factor]: value}
    same = value == base[WI_COLUMNS[factor]]
    start, after = predict_risk(model, [base, changed])
    if same:
        st.info("Pick a value that differs from the person above to see a change.")
    else:
        st.markdown(
            f"Changing **{factor}** from **{base[WI_COLUMNS[factor]]}** to **{value}** moves the model estimate from "
            f"**{start:.1f}%** to **{after:.1f}%** ({after - start:+.1f} points, **{after / start:.1f}×**)."
        )

    left, right = st.columns(2)
    for column, label, profile, risk, key in ((left, "As is", base, start, "wi_a"), (right, "What if", changed, after, "wi_b")):
        with column, st.container(border=True):
            st.plotly_chart(model_waffle(risk, f"{label}: {describe_person(profile)}"), key=key, width="stretch", config={"displayModeBar": False})
            st.markdown(f"**{risk:.0f} of every 100** cases like this end in hospital  \n:gray[model estimate: {risk:.1f}%]")
            k, n = exact_counts(cases, profile)
            if n == 0:
                st.caption(":orange[No observed cases with exactly this profile: the estimate rests on the model alone.]")
            else:
                st.caption(f"Observed for exactly this profile: {k / n * 100:.1f}% ({k:,} of {n:,} cases).")
                if n < SMALL_GROUP:
                    st.caption(f":orange[Only {n} cases, so the observed rate is shaky; the model estimate is steadier.]")

    st.markdown("**3 · What moves this person's risk the most?**")
    changes = single_changes(model, base)
    st.dataframe(
        changes,
        hide_index=True,
        width="stretch",
        column_config={
            "Model estimate (%)": st.column_config.NumberColumn(format="%.1f"),
            "Change (points)": st.column_config.NumberColumn(format="%+.1f"),
            "Relative (×)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(
        "This describes cases *like this* in the data, not what would happen to one patient if something changed: "
        "the model finds associations, not causes."
    )
    with st.expander("How reliable is the model?"):
        model_quality(fit)


st.subheader("Hospitalization per 100 cases")
lowest, highest = age_rates["rate"].iloc[0], age_rates["rate"].iloc[-1]
st.markdown(
    f"> **Key finding:** out of every 100 cases aged {AGE_ORDER[0]}, about **{lowest:.0f}** end up in hospital; "
    f"out of every 100 aged {AGE_ORDER[-1]}, about **{highest:.0f}**."
)

with st.container(border=True):
    mode = st.segmented_control("Mode", WF_MODES, required=True, key="wf_mode", help="Compare the observed rates of two groups, or ask a what-if question of a logistic regression model.")
    if mode == WF_MODES[0]:
        show_compare()
    else:
        show_what_if()

    with st.expander("How to read this chart"):
        st.markdown(
            """
- This is a **waffle chart** (a unit chart): every square is one case out of 100, filled from the bottom left. The axis on the left counts cases, so you can read the rate straight off it.
- **Compare two profiles** shows observed rates. **Dark red** squares are the rate, rounded to whole cases; **pale red** squares show how much higher the true rate could plausibly be (the upper end of the 95% interval): a wide pale band means few cases behind the rate. The ratio compares the two rates; if its interval includes 1, the difference could be chance. It is a plain comparison and does not adjust for other differences between the groups (for example their age mix).
- **What if?** uses a logistic regression to estimate the risk of *cases like this*. Describe a person, change one thing, and see how the estimate moves. The table ranks every single change by how much it moves the estimate.
"""
        )


# =============================================================================
# 2. PARALLEL CATEGORIES: HOW RISK FACTORS COMBINE
# =============================================================================
def build_parcats(data, dims, color_by, min_cases, hover_on):
    cols = [DIM_COL[d] for d in dims]
    if "symptom_status" in cols:
        data = data[data["symptom_status"] != "Unknown"]

    # Hide thin combinations of the chosen factors (the outcome itself never counts as a factor).
    factor_cols = [c for c in cols if c != "outcome"]
    totals = data.groupby(factor_cols)["n"].transform("sum")
    shown = data[totals >= min_cases]
    if shown.empty:
        return None, None, data["n"].sum(), 0

    keys = list(dict.fromkeys(cols + ["outcome", "age_group"] if color_by == "Age group" else cols + ["outcome"]))
    grouped = shown.groupby(keys, as_index=False).agg(n=("n", "sum"), k=("k", "sum"))

    if color_by == "Age group":
        color = grouped["age_group"].map({a: i for i, a in enumerate(AGE_ORDER)})
        colorscale = [[0, "#d9d9d9"], [0.34, "#a8a8a8"], [0.67, "#e07a8c"], [1, PRIMARY]]
        cmin, cmax = 0, len(AGE_ORDER) - 1
    else:
        color = (grouped["outcome"] == OUTCOMES[0]).astype(int)
        colorscale = [[0, "rgba(170, 170, 170, 0.5)"], [1, PRIMARY]]
        cmin, cmax = 0, 1

    fig = go.Figure(
        go.Parcats(
            dimensions=[
                go.parcats.Dimension(
                    values=grouped[DIM_COL[d]],
                    label="Outcome" if d == "Hospitalized" else d,  # avoids a "Hospitalized" title above a "Hospitalized" block
                    categoryorder="array",
                    categoryarray=ORDER[DIM_COL[d]],
                )
                for d in dims
            ],
            counts=grouped["n"],
            line=dict(color=color, colorscale=colorscale, cmin=cmin, cmax=cmax, shape="hspline"),
            hoveron=hover_on,
            hoverinfo="count+probability",
            arrangement="freeform",
            labelfont=dict(size=14),
            tickfont=dict(size=12),
        )
    )
    fig.update_layout(
        title=dict(text="How " + ", ".join(d.lower() for d in dims) + " combine, coloured by " + color_by.lower(), x=0),
        height=560,
        margin=dict(t=70, b=30, l=60, r=120),
    )
    return fig, shown, data["n"].sum(), shown["n"].sum()


def combination_rates(shown, dims, min_cases):
    """Hospitalization rate of every combination of the chosen factors (outcome excluded)."""
    factor_cols = [DIM_COL[d] for d in dims if d != "Hospitalized"]
    if not factor_cols:
        return pd.DataFrame()
    table = rate_table(shown, factor_cols)
    return table[table["n"] >= min_cases].sort_values("rate", ascending=False)


PC_VIEWS = {
    "Age and outcome": ["Age group", "Hospitalized"],
    "Who is at risk": ["Age group", "Sex", "Symptoms", "Hospitalized"],
    "Case profile": ["Case type", "Symptoms", "Hospitalized"],
    "Everything": ["Age group", "Sex", "Symptoms", "Case type", "Hospitalized"],
}

st.subheader("Risk factors stack up")
st.markdown(
    "> **Key finding:** no single factor tells the whole story. Age, symptoms and case type "
    "each shift the odds, and the red ribbons concentrate where several of them line up."
)

with st.container(border=True):
    st.caption("Quick views")
    view_cols = st.columns(len(PC_VIEWS))
    for col, (name, view_dims) in zip(view_cols, PC_VIEWS.items()):
        col.button(name, key=f"pc_view_{name}", on_click=set_state, kwargs=dict(pc_dims=view_dims), width="stretch")

    p1, p2, p3 = st.columns([3, 1.6, 1.4])
    dims = p1.multiselect(
        "Factors to connect (in the order you pick them)",
        list(DIM_COL),
        key="pc_dims",
        help="You can also drag the columns and the categories inside the chart.",
    )
    color_by = p2.segmented_control("Colour ribbons by", ["Outcome", "Age group"], required=True, key="pc_color")
    min_cases = p3.slider("Hide combinations under (cases)", 0, 300, step=5, key="pc_min", help="Removes thin ribbons so the main routes stay readable.")
    hover_label = st.segmented_control(
        "Hovering highlights",
        ["Hover a block", "Hover a ribbon"],
        required=True,
        key="pc_hover",
        help="Block: every ribbon passing through the block you point at, with that block's total. Ribbon: only the ribbons of the colour you point at (with Outcome colours, red = hospitalized, grey = not), so you can count each colour separately.",
    )

    if len(dims) < 2:
        st.info("Pick at least two factors to draw the diagram.")
    else:
        fig_pc, shown, total_n, shown_n = build_parcats(cases, dims, color_by, min_cases, "category" if hover_label == "Hover a block" else "color")
        if fig_pc is None:
            st.info("No combination has that many cases. Lower the threshold.")
        else:
            st.plotly_chart(fig_pc, width="stretch")
            ranked = combination_rates(shown, dims, max(min_cases, 1))
            solid = ranked[ranked["n"] >= SMALL_GROUP]  # a rate from a handful of cases should not be called "highest" or "lowest"
            if len(solid) >= 2:
                label = lambda row: " · ".join(str(row[DIM_COL[d]]) for d in dims if d != "Hospitalized")  # noqa: E731
                top_row, bottom_row = solid.iloc[0], solid.iloc[-1]
                st.markdown(
                    f"Highest risk: **{label(top_row)}** with **{top_row['rate']:.1f}%** hospitalized (n={int(top_row['n']):,}). "
                    f"Lowest: **{label(bottom_row)}** with **{bottom_row['rate']:.1f}%** (n={int(bottom_row['n']):,})."
                )
            st.caption(
                f"Showing {shown_n:,} of {total_n:,} cases with known values for the chosen factors "
                f"({shown_n / total_n * 100:.0f}%). Ribbon thickness is the number of cases; in a tooltip, P is the share of all cases shown."
            )
            if len(ranked):
                with st.expander("Rates behind the ribbons"):
                    out = ranked.rename(columns={"n": "Cases", "k": "Hospitalized", "rate": "Hospitalized (%)", "lo": "Lower 95%", "hi": "Upper 95%"})
                    out = out.rename(columns={DIM_COL[d]: d for d in dims})
                    st.dataframe(
                        out,
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "Hospitalized (%)": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=float(max(out["Hospitalized (%)"].max(), 5))),
                            "Lower 95%": st.column_config.NumberColumn(format="%.1f%%"),
                            "Upper 95%": st.column_config.NumberColumn(format="%.1f%%"),
                        },
                    )

    with st.expander("How to read this chart"):
        st.markdown(
            """
- Every column is a factor; every block in it is a category (e.g. a sex, an age group).
- A ribbon is a group of cases sharing the same combination; its thickness is the number of cases. **Red ribbons ended in hospital.**
- Hover a block to light up every ribbon passing through it. Drag blocks to reorder them.
- Thin ribbons are hidden below the threshold so the main routes stay readable.
"""
        )


# =============================================================================
# 3. MOSAIC (MARIMEKKO): WHO FILLS THE HOSPITAL BEDS?
# =============================================================================
FRAMES = ["All waves"] + WAVES
FADED_OPACITY = 0.25
BURDEN_MIN_CASES = 250  # a wave needs at least this many cases in the group before its share is quoted


def mosaic_table(data, wave):
    """Per age group: cases, hospitalized, rate, share of all cases and share of all hospitalizations."""
    part = data if wave == "All waves" else data[data["wave"] == wave]
    table = part.groupby("age_group").agg(n=("n", "sum"), k=("k", "sum")).reindex(AGE_ORDER).fillna(0)
    total_n, total_k = table["n"].sum(), table["k"].sum()
    table["rate"] = (table["k"] / table["n"] * 100).where(table["n"] > 0, 0.0)
    table["share_cases"] = table["n"] / total_n * 100 if total_n else 0.0
    table["share_hosp"] = table["k"] / total_k * 100 if total_k else 0.0
    return table


def mosaic_frame(table, equal_width, spotlight):
    """Bars and annotations for one wave. Column width = share of cases, red height = hospitalization rate."""
    widths = np.full(len(table), 100 / len(table)) if equal_width else table["share_cases"].to_numpy()
    edges = np.concatenate([[0], np.cumsum(widths)])
    centers = (edges[:-1] + edges[1:]) / 2
    opacity = [1.0 if spotlight in ("All", age) else FADED_OPACITY for age in table.index]

    hover_hosp, hover_rest, notes = [], [], []
    for (age, row), center in zip(table.iterrows(), centers):
        n, k = int(row["n"]), int(row["k"])
        where = f"<b>Age {age}</b><br>{row['share_cases']:.1f}% of all cases, {row['share_hosp']:.1f}% of all hospitalizations"
        hover_hosp.append(f"{where}<br>Hospitalized: {k:,} of {n:,} ({row['rate']:.1f}%)")
        hover_rest.append(f"{where}<br>Not hospitalized: {n - k:,} of {n:,} ({100 - row['rate']:.1f}%)")
        if n == 0:
            continue
        color = "#1a1a1a" if spotlight in ("All", age) else "#a0a0a0"
        notes += [
            dict(x=center, y=1, xref="x", yref="paper", yanchor="bottom", showarrow=False, font=dict(size=12, color=color),
                 text=f"<b>{age}</b><br>{n:,} cases"),
            dict(x=center, y=row["rate"], xref="x", yref="y", yanchor="bottom", yshift=2, showarrow=False, font=dict(size=12, color=color),
                 text=f"<b>{row['rate']:.1f}%</b>"),
            dict(x=center, y=0, xref="x", yref="paper", yanchor="top", yshift=-6, showarrow=False, font=dict(size=12, color=color),
                 text=f"<b>{row['share_hosp']:.0f}%</b> of<br>hosp."),
        ]

    bar = dict(x=centers, width=widths, hoverinfo="text")
    traces = [
        go.Bar(y=table["rate"], name=OUTCOMES[0], marker=dict(color=PRIMARY, opacity=opacity, line=dict(color="white", width=1.5)), hovertext=hover_hosp, **bar),
        go.Bar(y=100 - table["rate"], name=OUTCOMES[1], marker=dict(color=LIGHT, opacity=opacity, line=dict(color="white", width=1.5)), hovertext=hover_rest, **bar),
    ]
    return traces, notes


def build_mosaic(data, equal_width, spotlight):
    frames, first = [], None
    for name in FRAMES:
        traces, notes = mosaic_frame(mosaic_table(data, name), equal_width, spotlight)
        frames.append(go.Frame(name=name, data=traces, layout=go.Layout(annotations=notes)))
        first = first or (traces, notes)

    play = dict(frame=dict(duration=1600, redraw=True), transition=dict(duration=700, easing="cubic-in-out"), fromcurrent=True)
    stop = dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))
    fig = go.Figure(data=first[0], frames=frames)
    fig.update_layout(
        title=dict(text="Share of cases and of hospitalizations, by age group", x=0, y=0.97),
        barmode="stack",
        bargap=0,
        height=680,
        margin=dict(t=125, b=215, l=60, r=20),
        annotations=first[1],
        legend=dict(orientation="h", x=1, xanchor="right", y=-0.30, title_text=""),
        updatemenus=[
            dict(
                type="buttons", direction="left", x=0, y=-0.30, xanchor="left", yanchor="top", showactive=False,
                buttons=[dict(label="▶ Play waves", method="animate", args=[None, play]), dict(label="Pause", method="animate", args=[[None], stop])],
            )
        ],
        sliders=[
            dict(
                active=0, x=0.0, len=1.0, y=-0.43, yanchor="top", currentvalue=dict(prefix="Wave: ", font=dict(size=14)),
                steps=[
                    dict(label=name, method="animate", args=[[name], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=500))])
                    for name in FRAMES
                ],
            )
        ],
    )
    fig.update_xaxes(range=[0, 100], showticklabels=False, showgrid=False, zeroline=False, title="Column width = share of all cases" if not equal_width else "Columns drawn at equal width", title_standoff=50)
    fig.update_yaxes(range=[0, 100], ticksuffix="%", title="Share of the age group's cases")
    return fig


def burden_finding(data):
    """Sentence about how much of the hospital burden the oldest group carries."""
    old = AGE_ORDER[-1]
    overall = mosaic_table(data, "All waves").loc[old]
    text = (
        f"people aged {old} are only **{overall['share_cases']:.0f}%** of cases but **{overall['share_hosp']:.0f}%** of hospitalizations. "
        "Press play to watch the columns change from wave to wave."
    )
    # Only waves where the group has enough cases to say anything (the 2023+ wave does not).
    by_wave = [(w.split(" (")[0], mosaic_table(data, w).loc[old]) for w in WAVES]
    by_wave = [(w, r) for w, r in by_wave if r["n"] >= BURDEN_MIN_CASES]
    if len(by_wave) >= 2:
        shares = [r["share_hosp"] for _, r in by_wave]
        names = ", ".join(w for w, _ in by_wave)
        text += f" In the waves with enough cases ({names}) they account for {min(shares):.0f}–{max(shares):.0f}% of hospitalizations."
    return text


def mosaic_numbers(data):
    rows = []
    for wave in FRAMES:
        for age, row in mosaic_table(data, wave).iterrows():
            rows.append(
                {"Wave": wave, "Age group": age, "Cases": int(row["n"]), "Share of cases": row["share_cases"],
                 "Hospitalized": int(row["k"]), "Share of hospitalizations": row["share_hosp"], "Rate": row["rate"]}
            )
    return pd.DataFrame(rows)


st.subheader("Who fills the hospital beds?")
st.markdown(f"> **Key finding:** {burden_finding(cases)}")

with st.container(border=True):
    mo1, mo2 = st.columns([3, 2])
    spotlight = mo1.segmented_control(
        "Spotlight an age group",
        ["All"] + AGE_ORDER,
        required=True,
        key="mo_spot",
        format_func=lambda v: "Everyone" if v == "All" else v,
    )
    equal_width = mo2.toggle("Equal-width columns", key="mo_equal", help="Draw every age group at the same width. The share of cases is still printed above each column.")

    st.plotly_chart(build_mosaic(cases, equal_width, spotlight), key=f"mosaic_{st.session_state['reset_count']}", width="stretch")

    if spotlight != "All":
        row = mosaic_table(cases, "All waves").loc[spotlight]
        st.markdown(
            f"Across all waves, age **{spotlight}** is **{row['share_cases']:.1f}%** of cases but **{row['share_hosp']:.1f}%** of hospitalizations "
            f"({row['rate']:.1f}% of them were hospitalized)."
        )
    st.caption(
        "Column width is the share of all cases, the red part is the share hospitalized, and \"% of hosp.\" under each column is its share of all hospitalizations. "
        "Waves are calendar periods, not variant sequencing; 2023+ rests on far fewer cases and recording practices changed."
    )

    with st.expander("Numbers behind the chart"):
        st.dataframe(
            mosaic_numbers(cases),
            hide_index=True,
            width="stretch",
            column_config={
                "Share of cases": st.column_config.NumberColumn(format="%.1f%%"),
                "Share of hospitalizations": st.column_config.NumberColumn(format="%.1f%%"),
                "Rate": st.column_config.ProgressColumn("Hospitalized (%)", format="%.1f%%", min_value=0, max_value=100),
                "Cases": st.column_config.NumberColumn(format="%d"),
                "Hospitalized": st.column_config.NumberColumn(format="%d"),
            },
        )

    with st.expander("How to read this chart"):
        st.markdown(
            """
- Each column is an age group. **Width** is its share of all cases; **height of the red part** is the share of its cases that ended in hospital.
- So the **area** of a block is a number of people: a wide column with little red is many cases but few hospitalizations; a narrow column with a lot of red is the opposite.
- The figure under each column is that group's share of *all* hospitalizations: the hospital burden.
- Use the slider or press play to move through the pandemic waves; spotlight an age group to follow one column.
"""
        )


# =============================================================================
# ABOUT THE DATA
# =============================================================================
with st.expander("About this data"):
    st.markdown(
        f"""
- **Source:** CDC COVID-19 case surveillance, a {total_rows:,}-case sample spread over the states in proportion to their case counts.
- **Missing values:** only the **{n_known:,}** cases where hospitalization is recorded as Yes or No are used. Cases with a missing or unknown status are left out, never filled in. Where a chart needs symptom status, cases without it are left out of that chart only.
- **ICU admission and death** are recorded for too few cases in this sample to analyse reliably, so they are not shown.
- **Intervals:** the 95% interval is the Wilson score interval for a proportion; it widens as the number of cases shrinks.
- **Model:** the "What if?" mode uses a logistic regression (scikit-learn) on age group, sex, symptom status, case type and wave. Its quality is cross-validated (5 folds); it finds associations, not causes, and has no interaction terms.
- **Waves:** cases are grouped by calendar month into Early (to Jun 2021), Delta (Jul–Nov 2021), Omicron (Dec 2021–2022) and Late (2023+). These cut-offs are approximate.
- **Not a national estimate:** the sample takes the first records of each state, not a random draw, and hospitalization is recorded more often in some states than others. Read the rates as a comparison between groups, not as true national risks.
"""
    )
