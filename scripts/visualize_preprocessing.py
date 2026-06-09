import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms
import os

plt.rcParams['font.size'] = 16        # base font size
plt.rcParams['axes.titlesize'] = 18   # chart title
plt.rcParams['axes.labelsize'] = 16   # x/y axis labels
plt.rcParams['xtick.labelsize'] = 16  # x tick labels
plt.rcParams['ytick.labelsize'] = 16  # y tick labels
plt.rcParams['legend.fontsize'] = 14  # legend

# grab any sample image from the dataset
sample_path = None
for cat in ["cardboard", "glass", "metal", "paper", "plastic", "trash"]:
    folder = f"data/trashnet/raw/{cat}"
    if os.path.exists(folder):
        files = os.listdir(folder)
        if files:
            sample_path = os.path.join(folder, files[0])
            break

if sample_path is None:
    raise FileNotFoundError("No images found in data/trashnet/raw/")

img = Image.open(sample_path).convert("RGB")

resized = img.resize((224, 224))

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
tensor = tf(img)

denorm = tensor.clone()
for t, m, s in zip(denorm, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]):
    t.mul_(s).add_(m)
normalized_vis = np.clip(denorm.permute(1, 2, 0).numpy(), 0, 1)

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
axes[0].imshow(img)
axes[0].set_title("Original")
axes[1].imshow(resized)
axes[1].set_title("Resized 224×224")
axes[2].imshow(normalized_vis)
axes[2].set_title("Normalized (ImageNet)")
for ax in axes:
    ax.axis("off")

plt.tight_layout()
os.makedirs("metrics", exist_ok=True)
plt.savefig("metrics/preprocessing_pipeline.png", dpi=150, bbox_inches="tight")
print("Saved: metrics/preprocessing_pipeline.png")
plt.show()