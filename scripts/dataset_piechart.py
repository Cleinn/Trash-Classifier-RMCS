import matplotlib.pyplot as plt
import os

categories = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
counts = []

for cat in categories:
    folder = f"data/trashnet/raw/{cat}"
    files = [f for f in os.listdir(folder)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    counts.append(len(files))

colors = ["#c8a97e", "#7ec8c8", "#a0a0a0", "#f0e68c", "#90c8a0", "#d98c8c"]

fig, ax = plt.subplots(figsize=(8, 8))
wedges, texts, autotexts = ax.pie(
    counts,
    labels=[f"{cat.capitalize()}\n({c})" for cat, c in zip(categories, counts)],
    autopct="%1.1f%%",
    colors=colors,
    startangle=140,
    pctdistance=0.75,
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)

for text in texts:
    text.set_fontsize(16)
for autotext in autotexts:
    autotext.set_fontsize(15)

ax.set_title("Dataset Distribution per Class", fontsize=22, pad=20)

os.makedirs("metrics", exist_ok=True)
plt.tight_layout()
plt.savefig("metrics/dataset_piechart.png", dpi=150, bbox_inches="tight")
print("Saved: metrics/dataset_piechart.png")
plt.show()