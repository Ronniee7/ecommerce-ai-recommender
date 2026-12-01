
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

RAW_PATH = Path("data/raw/Online Retail.xlsx")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading original dataset...")
df = pd.read_excel(RAW_PATH)

original_count = len(df)

print(f"Original records: {original_count:,}")

# --------------------------------------------------
# STANDARDIZE DATA
# --------------------------------------------------

df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
df["StockCode"] = df["StockCode"].astype(str).str.strip()
df["Description"] = df["Description"].astype("string").str.strip()

# Remove empty descriptions and invalid product IDs
df = df[
    df["StockCode"].notna()
    & (df["StockCode"] != "")
    & df["Description"].notna()
    & (df["Description"] != "")
].copy()

# --------------------------------------------------
# BUILD PRODUCT CATALOGUE
# --------------------------------------------------

# Use the most frequently occurring description for each
# product code to handle inconsistent product descriptions.

product_catalog = (
    df.groupby("StockCode")["Description"]
    .agg(lambda descriptions: descriptions.mode().iloc[0])
    .reset_index()
)

product_catalog.columns = ["StockCode", "Description"]

# --------------------------------------------------
# CLEAN PURCHASE TRANSACTIONS
# --------------------------------------------------

# Remove cancelled invoices
df = df[
    ~df["InvoiceNo"].str.upper().str.startswith("C")
].copy()

# Keep genuine purchases only
df = df[
    (df["Quantity"] > 0)
    & (df["UnitPrice"] > 0)
].copy()

# --------------------------------------------------
# CREATE TRANSACTION DATA
# --------------------------------------------------

# Keep records with customer IDs for personalization.
transactions = df[df["CustomerID"].notna()].copy()

# Convert customer IDs into clean integer identifiers.
transactions["CustomerID"] = (
    transactions["CustomerID"].astype("int64").astype(str)
)

transactions["TotalPrice"] = (
    transactions["Quantity"] * transactions["UnitPrice"]
)

transactions = transactions.sort_values("InvoiceDate")

# --------------------------------------------------
# CREATE CUSTOMER-PRODUCT INTERACTIONS
# --------------------------------------------------

interactions = (
    transactions.groupby(["CustomerID", "StockCode"])
    .agg(
        purchase_quantity=("Quantity", "sum"),
        purchase_count=("InvoiceNo", "nunique"),
        total_spend=("TotalPrice", "sum"),
        first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"),
    )
    .reset_index()
)

# --------------------------------------------------
# SAVE PROCESSED DATA
# --------------------------------------------------

catalog_path = PROCESSED_DIR / "product_catalog.csv"
transactions_path = PROCESSED_DIR / "cleaned_transactions.csv"
interactions_path = PROCESSED_DIR / "interactions.csv"

product_catalog.to_csv(catalog_path, index=False)
transactions.to_csv(transactions_path, index=False)
interactions.to_csv(interactions_path, index=False)

# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("\n========== PREPROCESSING RESULTS ==========")

print(f"Original records: {original_count:,}")
print(f"Product catalogue entries: {len(product_catalog):,}")
print(f"Clean transaction records: {len(transactions):,}")
print(f"Customer-product interactions: {len(interactions):,}")

print(
    "Unique customers:",
    transactions["CustomerID"].nunique()
)

print(
    "Unique products in transactions:",
    transactions["StockCode"].nunique()
)

print(
    "Unique invoices:",
    transactions["InvoiceNo"].nunique()
)

print("\n========== OUTPUT FILES ==========")

print(catalog_path)
print(transactions_path)
print(interactions_path)

print("\n========== SAMPLE INTERACTIONS ==========")
print(interactions.head(10).to_string(index=False))

print("\nPreprocessing completed successfully.")
