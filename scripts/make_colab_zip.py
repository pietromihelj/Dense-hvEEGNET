"""Zip the code needed by the Colab checks (no data, no checkpoints): dist/dense_hveegnet_colab.zip"""
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root / "dist" / "dense_hveegnet_colab.zip"
target.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
    for pattern in ("src/**/*.py", "scripts/colab/*.py"):
        for path in sorted(root.glob(pattern)):
            archive.write(path, path.relative_to(root))
print(target)
