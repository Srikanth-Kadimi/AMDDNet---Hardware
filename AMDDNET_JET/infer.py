import os
import time
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
import torch.nn.functional as F

from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image import StructuralSimilarityIndexMeasure

from model import AMDDNet

# -------------------------
# Paths
# -------------------------
MODEL_PATH = "amddnet_weights.pth"
INPUT_PATH = "input/test1.jpg"
OUTPUT_PATH = "output/derained.png"
GT_PATH = "gt/test1.jpg"

os.makedirs("output", exist_ok=True)

# -------------------------
# Device
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------------------------
# Load model
# -------------------------
model = AMDDNet(channels=128).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print("Model loaded successfully!")

# -------------------------
# Load image
# -------------------------
img = Image.open(INPUT_PATH).convert("RGB")
to_tensor = transforms.ToTensor()

img = to_tensor(img)   # [3, H, W]

gt = Image.open(GT_PATH).convert("RGB")
gt = to_tensor(gt)

_, H, W = img.shape

tile = 128
stride = 64

# Output containers
output   = torch.zeros_like(img)
count    = torch.zeros_like(img)

scale_list = []
direction_list = []
density_list = []

# -------------------------
# Tile inference
# -------------------------
start = time.time()

with torch.no_grad():
    for y in range(0, H, stride):
        for x in range(0, W, stride):

            patch = img[:, y:y+tile, x:x+tile]

            ph, pw = patch.shape[1], patch.shape[2]

            # pad if needed
            if ph < tile or pw < tile:
                patch = F.pad(
                    patch,
                    (0, tile - pw, 0, tile - ph),
                    mode="replicate"
                )

            patch = patch.unsqueeze(0).to(device)

            pred = model(patch)

            out = pred["derained"].cpu().squeeze(0)
            scale = pred["scale"].item()
            direction = pred["direction"].item()
            density = pred["density"].item()

            # remove padding
            out = out[:, :ph, :pw]

            output[:, y:y+ph, x:x+pw] += out
            count[:, y:y+ph, x:x+pw] += 1

            scale_list.append(scale)
            direction_list.append(direction)
            density_list.append(density)

# -------------------------
# Normalize overlap
# -------------------------
output = output / count

scale_value = sum(scale_list) / len(scale_list)
direction_value = sum(direction_list) / len(direction_list)
density_value = sum(density_list) / len(density_list)

# -------------------------
# Save result
# -------------------------
save_image(output, OUTPUT_PATH)

end = time.time()
elapsed = end - start
fps = 1.0 / elapsed

pred = output.unsqueeze(0)
gt = gt.unsqueeze(0)

psnr = PeakSignalNoiseRatio(data_range=1.0)
ssim = StructuralSimilarityIndexMeasure(data_range=1.0)

with torch.no_grad():
    psnr_value = psnr(pred, gt).item()
    ssim_value = ssim(pred, gt).item()

print(f"Inference Time : {elapsed:.4f} sec")
print(f"FPS            : {fps:.2f}")
print(f"PSNR           : {psnr_value:.4f} dB")
print(f"SSIM           : {ssim_value:.4f}")
print(f"Scale          : {scale_value:.4f}")
print(f"Direction      : {direction_value:.4f}")
print(f"Density        : {density_value:.4f}")

print("Saved output at:", OUTPUT_PATH)