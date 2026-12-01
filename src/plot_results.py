
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT_DIR / "results" / "metrics.csv"
FIGURES_DIR = ROOT_DIR / "results" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(METRICS_PATH)

# Consistent academic figure formatting.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


# Figure 1: Precision@5 and Recall@5.
ax = df.set_index("Algorithm")[
    ["Precision@5", "Recall@5"]
].plot(
    kind="bar",
    figsize=(9, 5),
    width=0.75,
)

ax.set_title("Recommendation Accuracy Comparison")
ax.set_xlabel("Recommendation Algorithm")
ax.set_ylabel("Score")
ax.set_ylim(0, 0.10)
ax.legend(["Precision@5", "Recall@5"])
ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "accuracy_comparison.png")
plt.close()


# Figure 2: Catalogue coverage.
fig, ax = plt.subplots(figsize=(8, 5))

coverage = df["Catalog Coverage"] * 100

bars = ax.bar(df["Algorithm"], coverage)

ax.set_title("Catalogue Coverage Comparison")
ax.set_xlabel("Recommendation Algorithm")
ax.set_ylabel("Catalogue Coverage (%)")
ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

for bar, value in zip(bars, coverage):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}%",
        ha="center",
        va="bottom",
    )

plt.tight_layout()
plt.savefig(FIGURES_DIR / "catalog_coverage.png")
plt.close()


# Figure 3: Recommendation latency.
fig, ax = plt.subplots(figsize=(8, 5))

latency = df["Average Response Time (ms)"]

bars = ax.bar(df["Algorithm"], latency)

ax.set_title("Average Recommendation Generation Latency")
ax.set_xlabel("Recommendation Algorithm")
ax.set_ylabel("Average Response Time (ms)")
ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

for bar, value in zip(bars, latency):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f} ms",
        ha="center",
        va="bottom",
    )

plt.tight_layout()
plt.savefig(FIGURES_DIR / "response_latency.png")
plt.close()

print("Research figures generated successfully:")

for path in sorted(FIGURES_DIR.glob("*.png")):
    print(path)
