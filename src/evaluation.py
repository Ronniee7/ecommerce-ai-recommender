
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


TRANSACTIONS_PATH = Path("data/processed/cleaned_transactions.csv")
CATALOG_PATH = Path("data/processed/product_catalog.csv")
RESULTS_DIR = Path("results")

K = 5
TRAIN_RATIO = 0.80


def load_and_split_data():
    print("Loading transaction data...")

    df = pd.read_csv(
        TRANSACTIONS_PATH,
        parse_dates=["InvoiceDate"],
        dtype={"StockCode": str},
    )

    df["StockCode"] = df["StockCode"].str.strip().str.upper()
    df["CustomerID"] = pd.to_numeric(
        df["CustomerID"], errors="coerce"
    )

    df = df.dropna(
        subset=["CustomerID", "StockCode", "InvoiceDate"]
    )

    df = df[
        (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
        & (~df["InvoiceNo"].astype(str).str.startswith("C"))
    ].copy()

    df["CustomerID"] = df["CustomerID"].astype(int)

    cutoff = df["InvoiceDate"].quantile(TRAIN_RATIO)

    train = df[df["InvoiceDate"] <= cutoff].copy()
    test = df[df["InvoiceDate"] > cutoff].copy()

    print("Training records:", len(train))
    print("Testing records:", len(test))
    print("Training cutoff:", cutoff)

    return train, test


def build_customer_history(train):
    return (
        train.groupby("CustomerID")["StockCode"]
        .apply(set)
        .to_dict()
    )


def build_test_ground_truth(test):
    return (
        test.groupby("CustomerID")["StockCode"]
        .apply(set)
        .to_dict()
    )


def train_popularity(train):
    return (
        train.groupby("StockCode")["CustomerID"]
        .nunique()
        .sort_values(ascending=False)
    )


def train_content_model(catalog):
    catalog = catalog.copy()

    catalog["StockCode"] = (
        catalog["StockCode"].astype(str).str.strip().str.upper()
    )
    catalog["Description"] = (
        catalog["Description"].fillna("").astype(str)
    )

    catalog = (
        catalog[catalog["Description"].str.strip() != ""]
        .drop_duplicates("StockCode")
        .reset_index(drop=True)
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
    )

    matrix = vectorizer.fit_transform(catalog["Description"])

    return catalog, matrix


def train_collaborative_model(train):
    interactions = (
        train.groupby(["CustomerID", "StockCode"])
        .size()
        .reset_index(name="purchase_count")
    )

    matrix = interactions.pivot(
        index="CustomerID",
        columns="StockCode",
        values="purchase_count",
    ).fillna(0)

    matrix = np.log1p(matrix)

    similarities = cosine_similarity(matrix.T)

    return matrix, pd.DataFrame(
        similarities,
        index=matrix.columns,
        columns=matrix.columns,
    )


def recommend_popular(popularity, seen, n=K):
    candidates = popularity[~popularity.index.isin(seen)]
    return candidates.head(n).index.tolist()



def recommend_content(
    customer_id,
    history,
    catalog,
    tfidf_matrix,
    product_codes,
    product_indices,
    n=K,
):
    known_indices = [
        product_indices[code]
        for code in history
        if code in product_indices
    ]

    if not known_indices:
        return []

    # Build the customer's average product-description profile.
    user_profile = np.asarray(
        tfidf_matrix[known_indices].mean(axis=0)
    )

    scores = cosine_similarity(
        user_profile,
        tfidf_matrix,
    ).ravel()

    scores[known_indices] = -1

    # Rank products without repeatedly accessing Pandas rows.
    top_indices = np.argsort(scores)[::-1]

    recommendations = []

    for index in top_indices:
        code = product_codes[index]

        if code not in history:
            recommendations.append(code)

        if len(recommendations) == n:
            break

    return recommendations


def recommend_collaborative(
    customer_id,
    history,
    user_item_matrix,
    item_similarity,
    n=K,
):
    if customer_id not in user_item_matrix.index:
        return []

    customer_vector = user_item_matrix.loc[customer_id]
    purchased = customer_vector[customer_vector > 0]

    if purchased.empty:
        return []

    scores = item_similarity[purchased.index].dot(purchased)

    scores = scores.drop(
        labels=list(history),
        errors="ignore",
    )

    return scores.nlargest(n).index.tolist()


def evaluate_model(name, recommend_function, customers, truth, catalog_size):
    precisions = []
    recalls = []
    recommended_items = set()
    durations = []

    evaluated = 0

    for index, customer_id in enumerate(customers, start=1):
        if index % 100 == 0:
            print(
                f"{name}: evaluated {index}/{len(customers)} customers"
            )
        actual = truth.get(customer_id, set())

        if not actual:
            continue

        start = time.perf_counter()
        recommendations = recommend_function(customer_id)
        elapsed = time.perf_counter() - start

        durations.append(elapsed)

        recommended = list(recommendations)[:K]
        recommended_items.update(recommended)

        hits = len(set(recommended) & actual)

        precisions.append(hits / K)
        recalls.append(hits / len(actual))

        evaluated += 1

    return {
        "Algorithm": name,
        "Customers Evaluated": evaluated,
        "Precision@5": np.mean(precisions) if precisions else 0,
        "Recall@5": np.mean(recalls) if recalls else 0,
        "Catalog Coverage": (
            len(recommended_items) / catalog_size
            if catalog_size else 0
        ),
        "Average Response Time (ms)": (
            np.mean(durations) * 1000 if durations else 0
        ),
    }



def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train, test = load_and_split_data()

    histories = build_customer_history(train)
    truth = build_test_ground_truth(test)

    # Evaluate customers with both training history and future purchases.
    customers = sorted(set(histories) & set(truth))

    # Exclude products already purchased during training.
    truth = {
        customer: truth[customer] - histories[customer]
        for customer in customers
    }

    customers = [
        customer for customer in customers
        if truth[customer]
    ]

    print("\nCustomers evaluated:", len(customers))

    # 1. Popularity model
    print("\nTraining popularity model...")
    popularity = train_popularity(train)

    # 2. Content-based model
    print("Training content-based model...")

    catalog = pd.read_csv(
        CATALOG_PATH,
        dtype={"StockCode": str},
    )

    catalog, tfidf_matrix = train_content_model(catalog)

    # Precompute product mappings.
    product_codes = catalog["StockCode"].to_numpy()

    product_indices = {
        code: index
        for index, code in enumerate(product_codes)
    }

    # 3. Collaborative filtering model
    print("Training collaborative model...")

    user_item_matrix, item_similarity = train_collaborative_model(
        train
    )

    catalog_size = len(catalog)

    results = []

    print("\nEvaluating algorithms...")

    # Evaluate popularity-based recommendations.
    results.append(
        evaluate_model(
            "Popularity-based",
            lambda customer: recommend_popular(
                popularity,
                histories[customer],
            ),
            customers,
            truth,
            catalog_size,
        )
    )

    # Evaluate content-based recommendations.
    results.append(
        evaluate_model(
            "Content-based",
            lambda customer: recommend_content(
                customer,
                histories[customer],
                catalog,
                tfidf_matrix,
                product_codes,
                product_indices,
            ),
            customers,
            truth,
            catalog_size,
        )
    )

    # Evaluate collaborative filtering recommendations.
    results.append(
        evaluate_model(
            "Collaborative filtering",
            lambda customer: recommend_collaborative(
                customer,
                histories[customer],
                user_item_matrix,
                item_similarity,
            ),
            customers,
            truth,
            catalog_size,
        )
    )

    results_df = pd.DataFrame(results)

    output_path = RESULTS_DIR / "metrics.csv"
    results_df.to_csv(output_path, index=False)

    print("\n========== FINAL EVALUATION RESULTS ==========")
    print(results_df.to_string(index=False))

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
