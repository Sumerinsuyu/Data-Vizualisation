# COVID-19 in the United States, 2020–2024

An interactive Streamlit dashboard about COVID-19 cases in the US.
It looks at the same cases from three angles: where and when they happened, who they affected, and how serious they were.

Made by Paul, Ali and Selcuk for the CEN445 Data Visualization course.

## Dataset

- **Source:** [COVID-19 Case Surveillance Public Use Data with Geography](https://data.cdc.gov/Case-Surveillance/COVID-19-Case-Surveillance-Public-Use-Data-with-Ge/n8mc-b4w4) (CDC, data.cdc.gov).
- **File:** `data/covid_us_sample.csv`, included in this repository.
- **Size:** about 88,000 cases and 19 columns.
- **Period:** January 2020 to May 2024.
- **Coverage:** the 50 states and Washington DC.
- **Main columns:** month, state, county, age group, sex, race, ethnicity, hospitalization, ICU admission, death.

The full CDC table has more than 100 million rows.
`scripts/create_dataset.py` downloads a sample where each state gets a share that matches its real number of cases.
It replaces "Missing" and "Unknown" with empty values and drops rows without a month, state, age group or sex.

## Pages

- **Home:** project intro and links to each page.
- **Geography and time (Paul):** animated bar chart of the top 10 states, choropleth map with a month slider, heatmap of each state's waves with a state picker.
- **Demography (Ali):** line chart of cases by age group, sunburst of age, sex and death, treemap of race, ethnicity and hospitalization.
- **Outcomes (Selcuk):** waffle chart of hospitalizations per 100 cases (compare two profiles, or a what-if mode backed by a logistic regression), parallel categories chart of risk factors, mosaic chart of who fills the hospital beds, wave by wave.

## Setup

Create a virtual environment and install the dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The dataset is already in `data/`.
To download a fresh sample instead (needs internet):

```bash
python scripts/create_dataset.py
```

Run the app:

```bash
streamlit run app.py
```

## Team contributions

- **Paul:** dataset script and cleaning, home page, Geography and time page (bar chart, map, heatmap).
- **Ali:** Demography page (line chart, sunburst, treemap, page filters).
- **Selcuk:** Outcomes page: waffle chart with a what-if mode (logistic regression with scikit-learn), parallel categories chart and mosaic chart; hospitalization analysis with confidence intervals and a cross-validated risk model.
