
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


INTERACTIONS_PATH = Path("data/processed/interactions.csv")


class ItemBasedCollaborativeRecommender:
    def __init__(self, interactions_path=INTERACTIONS_PATH):
        self.interactions_path = Path(interactions_path)
        self.interactions = None
        self.user_item_matrix = None
        self.item_similarity = None
        self.product_codes = []

    def fit(self):
        self.interactions = pd.read_csv(
            self.interactions_path,
            dtype={"StockCode": str},
        )

        self.interactions["StockCode"] = (
            self.interactions["StockCode"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        # Purchase count represents interaction strength.
        self.user_item_matrix = self.interactions.pivot_table(
            index="CustomerID",
            columns="StockCode",
            values="purchase_count",
            aggfunc="sum",
            fill_value=0,
        )

        # Log transformation reduces the influence of extreme purchases.
        self.user_item_matrix = np.log1p(self.user_item_matrix)

        self.product_codes = self.user_item_matrix.columns.tolist()

        # Calculate product-to-product similarity.
        self.item_similarity = cosine_similarity(
            self.user_item_matrix.T
        )

        self.item_similarity = pd.DataFrame(
            self.item_similarity,
            index=self.product_codes,
            columns=self.product_codes,
        )

        return self

    def recommend(self, customer_id, n=5):
        if self.item_similarity is None:
            raise RuntimeError("Call fit() before recommend().")

        customer_id = float(customer_id)

        if customer_id not in self.user_item_matrix.index:
            raise ValueError(f"Customer {customer_id} was not found.")

        customer_history = self.user_item_matrix.loc[customer_id]

        purchased_products = customer_history[
            customer_history > 0
        ]

        if purchased_products.empty:
            return pd.DataFrame(
                columns=["StockCode", "score"]
            )

        # Calculate weighted recommendation scores.
        scores = self.item_similarity[
            purchased_products.index
        ].dot(purchased_products)

        # Exclude products already purchased.
        scores = scores.drop(
            labels=purchased_products.index,
            errors="ignore",
        )

        recommendations = (
            scores.sort_values(ascending=False)
            .head(n)
            .reset_index()
        )

        recommendations.columns = ["StockCode", "score"]

        return recommendations

    def recommend_similar_items(self, product_code, n=5):
        if self.item_similarity is None:
            raise RuntimeError("Call fit() before recommending.")

        product_code = str(product_code).strip().upper()

        if product_code not in self.item_similarity.index:
            raise ValueError(f"Product {product_code} was not found.")

        similarities = self.item_similarity[product_code].drop(
            labels=[product_code]
        )

        return (
            similarities.sort_values(ascending=False)
            .head(n)
            .rename("similarity")
            .reset_index()
            .rename(columns={"index": "StockCode"})
        )


if __name__ == "__main__":
    recommender = ItemBasedCollaborativeRecommender()
    recommender.fit()

    print("Collaborative filtering model trained successfully.")
    print("Customer-product matrix:", recommender.user_item_matrix.shape)
    print("Item similarity matrix:", recommender.item_similarity.shape)

    sample_customer = 12347.0

    print(f"\n========== RECOMMENDATIONS FOR CUSTOMER {sample_customer} ==========")

    recommendations = recommender.recommend(
        customer_id=sample_customer,
        n=10,
    )

    print(recommendations.to_string(index=False))

    print("\n========== PRODUCTS SIMILAR TO 85123A ==========")

    similar_items = recommender.recommend_similar_items(
        product_code="85123A",
        n=10,
    )

    print(similar_items.to_string(index=False))
