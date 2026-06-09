import matplotlib.pyplot as plt
import csv
import os

plt.rcParams['font.size'] = 18        # base font size
plt.rcParams['axes.titlesize'] = 18   # chart title
plt.rcParams['axes.labelsize'] = 16   # x/y axis labels
plt.rcParams['xtick.labelsize'] = 16  # x tick labels
plt.rcParams['ytick.labelsize'] = 16  # y tick labels
plt.rcParams['legend.fontsize'] = 14  # legend

log_path = "metrics/train_log.csv"

if not os.path.exists(log_path):
    print("No training log found. Run: python -m src.ml.train first.")
    exit()

epochs, train_acc, val_acc = [], [], []

with open(log_path, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        epochs.append(int(row["epoch"]))
        train_acc.append(float(row["train_acc"]))
        val_acc.append(float(row["val_acc"]))

best_val = max(val_acc)
best_epoch = epochs[val_acc.index(best_val)]

plt.figure(figsize=(8, 4))
plt.plot(epochs, train_acc, label="Train Accuracy", marker="o", markersize=4)
plt.plot(epochs, val_acc,   label="Val Accuracy",   marker="s", markersize=4)
plt.axvline(best_epoch, color="gray", linestyle="--", linewidth=0.8,
            label=f"Best Val Acc = {best_val:.3f} (epoch {best_epoch})")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy (EfficientNet-B0)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

os.makedirs("metrics", exist_ok=True)
plt.savefig("metrics/training_curve.png", dpi=150, bbox_inches="tight")
print(f"Saved: metrics/training_curve.png")
print(f"Best val_acc: {best_val:.4f} at epoch {best_epoch}")