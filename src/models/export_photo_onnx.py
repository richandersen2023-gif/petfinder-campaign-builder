"""Fit the photo-appeal head on all data and export backbone+head as one ONNX model for in-browser use.
Uses a ridge head (a single linear layer) so the whole model is one graph; ridge CV RMSE 18.70 vs SVR 18.47."""
import sys, numpy as np, pandas as pd, torch, torchvision
from sklearn.linear_model import Ridge
df = pd.read_csv(sys.argv[1]); E = np.load(sys.argv[2]); out = sys.argv[3]
En = E / np.linalg.norm(E, axis=1, keepdims=True)
r = Ridge(alpha=30).fit(En, df.Pawpularity.values)
w = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
bb = torchvision.models.mobilenet_v3_large(weights=w).eval(); bb.classifier = bb.classifier[:1]
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.bb = bb; s.head = torch.nn.Linear(1280, 1)
        s.head.weight.data = torch.tensor(r.coef_[None], dtype=torch.float32); s.head.bias.data = torch.tensor([r.intercept_], dtype=torch.float32)
        s.register_buffer("mean", torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)); s.register_buffer("std", torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
    def forward(s, x):  # x: (N,3,224,224) RGB in [0,1]
        f = s.bb((x - s.mean) / s.std); f = f / f.norm(dim=1, keepdim=True); return s.head(f)
m = M().eval()
torch.onnx.export(m, torch.rand(1,3,224,224), out, input_names=["image"], output_names=["appeal"],
                  dynamic_axes={"image":{0:"n"},"appeal":{0:"n"}}, opset_version=17, dynamo=False)
import onnxruntime as ort; x = torch.rand(2,3,224,224)
d = abs(ort.InferenceSession(out).run(None, {"image": x.numpy()})[0] - m(x).detach().numpy()).max(); print("max diff torch vs onnx:", d)
