"""
One-time conversion: makes the Colab-trained MobileNetV2 (.keras, Keras 3.13.2)
loadable in local Keras 3.12.4 (Python 3.10) by removing the unused
'quantization_config' field (always None) from config.json.
Weights (model.weights.h5) are copied byte-for-byte; the original is untouched.
"""
import json
import sys
import zipfile

src = sys.argv[1]
dst = sys.argv[2]

removed = 0

def strip(obj):
    """Recursively delete every 'quantization_config' key from the config."""
    global removed
    if isinstance(obj, dict):
        if "quantization_config" in obj:
            del obj["quantization_config"]
            removed += 1
        for v in obj.values():
            strip(v)
    elif isinstance(obj, list):
        for v in obj:
            strip(v)

with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w") as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "config.json":
            cfg = json.loads(data)
            strip(cfg)
            data = json.dumps(cfg).encode("utf-8")
        zout.writestr(item, data)   # preserves each entry's compression setting

print(f"Removed {removed} 'quantization_config' field(s).")
print(f"Wrote: {dst}")