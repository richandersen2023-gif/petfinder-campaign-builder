"""Extract image embeddings for Pawpularity photos with MobileNetV3-Large (small enough to run in a browser)."""
import sys, numpy as np, pandas as pd, torch, torchvision
from PIL import Image
img_dir, csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
torch.set_num_threads(4)
w = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
m = torchvision.models.mobilenet_v3_large(weights=w).eval()
m.classifier = m.classifier[:1]   # keep Linear(960->1280), drop the ImageNet head -> 1280-d embedding
tf = w.transforms()
ids = pd.read_csv(csv).Id.tolist(); feats = []
with torch.no_grad():
    for i in range(0, len(ids), 64):
        x = torch.stack([tf(Image.open(f"{img_dir}/{j}.jpg").convert("RGB")) for j in ids[i:i+64]])
        feats.append(m(x).numpy())
        if i % 1920 == 0: print(i, flush=True)
F = np.concatenate(feats); np.save(out, F); print("done", F.shape)
