import json
import os

import matplotlib.pyplot as plt
import numpy as np

# Load the JSON results
with open('src/evaluation/evaluation_results.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

results = data["results"]
k_values = sorted({int(k) for k in data["config"]["k_values"]})
if not k_values or any(k <= 0 for k in k_values):
    raise ValueError(f"Expected non-empty positive k_values in results config, got {k_values!r}.")
ranking_k = k_values[-1]
methods = list(results.keys())
if not methods:
    raise ValueError("Expected at least one retrieval method in results.")

# Ensure output directory exists
os.makedirs("src/evaluation/charts", exist_ok=True)

# 1. Recall @ K grouped bar chart (K=1 equals Top-1 Accuracy for single-gold evaluation)
plt.figure(figsize=(10, 6))
bar_width = min(0.25, 0.8 / len(methods))
x = np.arange(len(k_values))

for i, method in enumerate(methods):
    method_data = results[method]
    scores = [method_data.get(f"Recall@{k}", 0) for k in k_values]

    plt.bar(x + i * bar_width, scores, width=bar_width, label=method.capitalize())

    for j, score in enumerate(scores):
        plt.text(
            x[j] + i * bar_width,
            score + 0.01,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=45,
        )

plt.xlabel("K values")
plt.ylabel("Recall")
plt.title("Recall @ K Comparison (K=1 = Top-1 Accuracy)", pad=28)
plt.xticks(
    x + bar_width * (len(methods) - 1) / 2,
    [f"K={k}\n(Top-1)" if k == 1 else f"K={k}" for k in k_values],
)
plt.ylim(0, 1.12)
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(methods), frameon=False)
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("src/evaluation/charts/recall_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

# 2. Single-cutoff ranking metric comparison charts at max(k_values) (default K=10)
colors = [plt.cm.tab10(i % 10) for i in range(len(methods))]
for metric in ("MRR", "NDCG"):
    metric_key = f"{metric}@{ranking_k}"
    scores = [results[method].get(metric_key, 0) for method in methods]
    x_methods = np.arange(len(methods))

    plt.figure(figsize=(8, 5))
    bars = plt.bar(x_methods, scores, width=0.5, color=colors)

    for bar, score in zip(bars, scores):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.008,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.xlabel("Retrieval Method")
    plt.ylabel(metric_key)
    plt.title(f"{metric_key} Comparison")
    plt.xticks(x_methods, [m.capitalize() for m in methods])
    plt.ylim(0, max(max(scores) * 1.15, 0.1))
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"src/evaluation/charts/{metric.lower()}_comparison.png", dpi=300)
    plt.close()

print("Charts successfully generated in src/evaluation/charts/")
