# Remove orphaned images not referenced in the manifest.
# Script will download batches and stop processing once it hit its counts.
#
# Usage:
#   uv run 01_cleanup.py

import json
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BACKEND_ROOT / "data" / "postcards"
IMAGES_DIR = OUTPUT_DIR / "images"
MANIFEST_PATH = OUTPUT_DIR / "manifest.jsonl"

valid_files: set[str] = set()
with MANIFEST_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            row = json.loads(line)
            for p in row.get("local_image_paths", []):
                valid_files.add(Path(p).name)

removed = 0
for img_path in IMAGES_DIR.glob("*.webp"):
    if img_path.name not in valid_files:
        img_path.unlink()
        removed += 1

print(f"Manifest entries: {len(valid_files)} | Removed orphaned images: {removed}")
