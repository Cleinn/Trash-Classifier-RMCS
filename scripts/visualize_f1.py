import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.size'] = 18        # base font size
plt.rcParams['axes.titlesize'] = 18   # chart title
plt.rcParams['axes.labelsize'] = 16   # x/y axis labels
plt.rcParams['xtick.labelsize'] = 16  # x tick labels
plt.rcParams['ytick.labelsize'] = 16  # y tick labels
plt.rcParams['legend.fontsize'] = 14  # legend

classes = ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"]
f1      = [0.975, 0.942, 0.883, 0.940, 0.911, 0.963]

colors = ["#2196F3" if v >= 0.93 else
          "#FF9800" if v >= 0.88 else
          "#F44336" for v in f1]

x = np.arange(len(classes))
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(x, f1, color=colors, width=0.5, edgecolor="white")

ax.set_ylim(0.80, 1.02)
ax.set_xticks(x)
ax.set_xticklabels(classes)
ax.set_ylabel("F1-Score")
ax.set_title("Per-Class F1-Score (EfficientNet-B0 on TrashNet Test Set)")
ax.axhline(0.93, color="gray", linestyle="--", linewidth=0.8,
           label="Weighted Avg (0.93)")
ax.legend()

for bar, val in zip(bars, f1):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.003,
            f"{val:.3f}", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig("metrics/f1_barchart.png", dpi=150)
print("Saved: metrics/f1_barchart.png")