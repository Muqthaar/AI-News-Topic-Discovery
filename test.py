import pandas as pd

df = pd.read_csv("data/news.csv")

print(df.head())
print(df.shape)
print(df.columns)