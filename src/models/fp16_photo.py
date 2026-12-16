"""Convert the ONNX photo model to fp16 weights (half the download) and check it ranks photos like fp32.
int8 dynamic quantization was tried and rejected: Spearman vs fp32 only 0.72 on 400 real photos."""
import sys, numpy as np, pandas as pd, onnx, onnxruntime as ort
from onnxconverter_common import float16
from scipy.stats import spearmanr
from PIL import Image
src, dst, img_dir, csv = sys.argv[1:5]
onnx.save(float16.convert_float_to_float16(onnx.load(src), keep_io_types=True), dst)
ids = pd.read_csv(csv).Id.sample(400, random_state=1).tolist()
def load(i):
    im = Image.open(f"{img_dir}/{i}.jpg").convert("RGB"); w,h = im.size; s = 256/min(w,h)
    im = im.resize((round(w*s), round(h*s))); w,h = im.size; l,t = (w-224)//2,(h-224)//2
    return np.asarray(im.crop((l,t,l+224,t+224)), dtype=np.float32).transpose(2,0,1)/255
X = np.stack([load(i) for i in ids])
a = ort.InferenceSession(src).run(None,{"image":X})[0].ravel(); b = ort.InferenceSession(dst).run(None,{"image":X})[0].ravel()
print("mean abs diff", np.abs(a-b).mean(), "spearman", spearmanr(a,b)[0])
