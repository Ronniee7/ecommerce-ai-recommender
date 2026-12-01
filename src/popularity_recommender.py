from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/processed/interactions.csv")


class PopularityRecommender:
    def __init__(self, data_path=DATA_PATH):
        self.data_path = Path(data_path)
        self.popular_products = None

    def fit(self):
        interactions = pd.read_csv(self.data_path)

        popularity = (
            interactions.groupby("StockCode")
            .agg(
                total_purchases=("purchase_count", "sum"),
                unique_customers=("CustomerID", "nunique"),
                total_quantity=("purchase_quantity", "sum"),
            )
            .reset_index()
        )

        popularity = popularity.sort_values(
            by=["unique_customers", "total_purchases"],
            ascending=False,
        )

        self.popular_products = popularity.reset_index(drop=True)

        return self

    def recommend(self, n=5, exclude_items=None):
        if self.popular_products is None:
            raise RuntimeError("Call fit() before recommend().")

        exclude_items = set(exclude_items or [])

        recommendations = self.popular_products[
            ~self.popular_products["StockCode"].isin(exclude_items)
        ]

        return recommendations.head(n).reset_index(drop=True)


if __name__ == "__main__":
    recommender = PopularityRecommender()
    recommender.fit()

    print("\n========== TOP 10 POPULAR PRODUCTS ==========")
    print(recommender.recommend(n=10).to_string(index=False))