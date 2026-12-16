"""Write web/models/photo_appeal_fp16.b64.js (ONNX bytes as a base64 JS module) for hosts that can't serve .onnx files."""
import base64, sys
src = sys.argv[1] if len(sys.argv) > 1 else "web/models/photo_appeal_fp16.onnx"
open(src.replace(".onnx", ".b64.js"), "w").write('export default "' + base64.b64encode(open(src, "rb").read()).decode() + '";\n')
