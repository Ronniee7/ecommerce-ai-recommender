
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CATALOG_PATH = Path("data/processed/product_catalog.csv")


class ContentBasedRecommender:
    def __init__(self, catalog_path=CATALOG_PATH):
        self.catalog_path = Path(catalog_path)
        self.catalog = None
        self.tfidf_matrix = None
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            max_features=10000,
        )
        self.product_indices = {}

    def fit(self):
        self.catalog = pd.read_csv(
            self.catalog_path,
            dtype={"StockCode": str},
        )

        self.catalog["StockCode"] = (
            self.catalog["StockCode"]
            .astype(str)
            .str.strip()
            .str.upper()
        )
        self.catalog["Description"] = (
            self.catalog["Description"].fillna("").astype(str).str.strip()
        )

        self.catalog = self.catalog[
            (self.catalog["Description"] != "")
            & (self.catalog["StockCode"] != "")
        ]

        # Keep one description per product code.
        self.catalog = (
            self.catalog.drop_duplicates("StockCode")
            .reset_index(drop=True)
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.catalog["Description"]
        )

        self.product_indices = {
            code: index
            for index, code in enumerate(self.catalog["StockCode"])
        }

        return self

    def recommend(self, product_code, n=5):
        if self.tfidf_matrix is None:
            raise RuntimeError("Call fit() before recommend().")

        product_code = str(product_code).strip()

        if product_code not in self.product_indices:
            raise ValueError(f"Product {product_code} was not found.")

        product_index = self.product_indices[product_code]

        similarities = cosine_similarity(
            self.tfidf_matrix[product_index],
            self.tfidf_matrix,
        ).flatten()

        # Exclude the selected product itself.
        similarities[product_index] = -1

        top_indices = similarities.argsort()[::-1][:n]

        results = self.catalog.iloc[top_indices][
            ["StockCode", "Description"]
        ].copy()

        results["similarity"] = similarities[top_indices]

        return results.reset_index(drop=True)


if __name__ == "__main__":
    recommender = ContentBasedRecommender()
    recommender.fit()

    print("Content-based model trained successfully.")
    print("Products indexed:", len(recommender.catalog))
    print("TF-IDF matrix shape:", recommender.tfidf_matrix.shape)

    sample_product = "85123A"
    

    print(f"\n========== PRODUCTS SIMILAR TO {sample_product} ==========")

    product = recommender.catalog[
        recommender.catalog["StockCode"] == sample_product
    ]

    if not product.empty:
        print("Selected product:", product.iloc[0]["Description"])

        recommendations = recommender.recommend(
            product_code=sample_product,
            n=10,
        )

        print("\nRecommended products:")
        print(recommendations.to_string(index=False))
    else:
        print("Sample product not found in catalogue.")
