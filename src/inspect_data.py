
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/Online Retail.xlsx")

print("Loading dataset...")

df = pd.read_excel(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DATA QUALITY ==========")
print("Cancelled transactions:",
      df["InvoiceNo"].astype(str).str.startswith("C").sum())

print("Negative quantities:", (df["Quantity"] < 0).sum())
print("Zero or negative prices:", (df["UnitPrice"] <= 0).sum())

print("\n========== UNIQUE VALUES ==========")
print("Unique customers:", df["CustomerID"].nunique())
print("Unique products:", df["StockCode"].nunique())
print("Unique invoices:", df["InvoiceNo"].nunique())
print("Countries:", df["Country"].nunique())

print("\n========== TOP 10 PRODUCTS ==========")
print(df["Description"].value_counts().head(10))

print("\n========== CUSTOMER SAMPLE ==========")
print(df[["CustomerID", "StockCode", "Description"]].head(10))

print("\nDataset inspection completed.")
