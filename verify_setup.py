"""
DakhlaWatch AI — Environment Verification Script
=================================================
Run this FIRST to confirm your setup is correct before starting.

    python verify_setup.py
"""

import sys
import subprocess


def check(name, fn):
    try:
        result = fn()
        print(f"  \033[92m✓\033[0m  {name}: {result}")
        return True
    except Exception as e:
        print(f"  \033[91m✗\033[0m  {name}: FAILED — {e}")
        return False


print()
print("\033[1mDakhlaWatch AI — Environment Check\033[0m")
print("=" * 42)

passed = 0
total  = 0

checks = [
    ("Python version",
     lambda: sys.version.split()[0]),

    ("NumPy",
     lambda: __import__('numpy').__version__),

    ("PyTorch",
     lambda: __import__('torch').__version__),

    ("CUDA available",
     lambda: str(__import__('torch').cuda.is_available())),

    ("GPU name",
     lambda: __import__('torch').cuda.get_device_name(0)
             if __import__('torch').cuda.is_available()
             else "No GPU (will use CPU)"),

    ("Rasterio",
     lambda: __import__('rasterio').__version__),

    ("GeoPandas",
     lambda: __import__('geopandas').__version__),

    ("Streamlit",
     lambda: __import__('streamlit').__version__),

    ("Folium",
     lambda: __import__('folium').__version__),

    ("SHAP",
     lambda: __import__('shap').__version__),

    ("Plotly",
     lambda: __import__('plotly').__version__),

    ("OpenCV",
     lambda: __import__('cv2').__version__),
]

print()
for name, fn in checks:
    total += 1
    if check(name, fn):
        passed += 1

print()
print("=" * 42)
print(f"  Result: {passed}/{total} checks passed")

if passed == total:
    print("  \033[92m\033[1m✓ Environment ready. You can start the project.\033[0m")
elif passed >= total - 2:
    print("  \033[93m⚠ Almost ready. Install missing packages with pip.\033[0m")
else:
    print("  \033[91m✗ Several packages missing. Run: pip install -r requirements.txt\033[0m")

print()

# GPU details
try:
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram  = props.total_memory / (1024 ** 3)
        print(f"  GPU:  {props.name}")
        print(f"  VRAM: {vram:.1f} GB")
        if vram >= 8:
            est = "6–10 minutes"
        elif vram >= 6:
            est = "12–18 minutes"
        elif vram >= 4:
            est = "25–35 minutes"
        else:
            est = "40–60 minutes (consider reducing batch_size)"
        print(f"  Estimated training time (80 epochs): {est}")
        print()
except Exception:
    pass
