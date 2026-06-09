import matplotlib.pyplot as plt
from PIL import Image
import os

categories = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
fig, axes = plt.subplots(3, 2, figsize=(8, 12))
axes = axes.flatten()

for ax, cat in zip(axes, categories):
    folder = f"data/trashnet/raw/{cat}"
    if not os.path.exists(folder):
        print(f"Folder not found: {folder}")
        continue
    files = [f for f in os.listdir(folder)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not files:
        print(f"No images in: {folder}")
        continue
    img = Image.open(os.path.join(folder, files[0])).resize((224, 224))
    ax.imshow(img)
    ax.set_title(cat.capitalize(), fontsize=16)
    ax.axis("off")

plt.suptitle("Sample images per class (resized to 224×224)", fontsize=18)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.subplots_adjust(hspace=0.4)
os.makedirs("metrics", exist_ok=True)
plt.savefig("metrics/sample_classes.png", dpi=150, bbox_inches="tight")
print("Saved: metrics/sample_classes.png")
plt.show()