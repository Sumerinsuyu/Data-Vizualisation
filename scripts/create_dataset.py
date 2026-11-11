import pandas as pd

url = "https://data.cdc.gov/resource/n8mc-b4w4.csv?$limit=100000"
df = pd.read_csv(url)
df.to_csv("data/covid_us_sample.csv", index=False)
