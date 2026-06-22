import pandas as pd

df = pd.read_csv("data/german_credit_data.csv")

print(df.head())
print("\n")
print(df.columns)
print("\n")
print(df.info())
print("\n")
print(df.isnull().sum())