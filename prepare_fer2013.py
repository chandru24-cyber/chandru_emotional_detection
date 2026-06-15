"""
prepare_fer2013.py
Converts FER-2013 folder structure into dataset/<emotion>/ format
for the emotion_detection_ml project.

Usage:
    python prepare_fer2013.py --source /path/to/fer2013 --max-per-class 800 --fresh
"""

import os
import shutil
import argparse
import random
from pathlib import Path

# FER-2013 has 7 emotion classes
FER_EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

def prepare_from_folders(source_path, output_path, max_per_class, fresh):
    source = Path(source_path)
    output = Path(output_path)

    if fresh and output.exists():
        print(f"[INFO] Removing existing dataset folder: {output}")
        shutil.rmtree(output)

    # Collect images from train/ and test/ subfolders
    for emotion in FER_EMOTIONS:
        images = []
        for split in ["train", "test"]:
            split_folder = source / split / emotion
            if split_folder.exists():
                imgs = list(split_folder.glob("*.png")) + list(split_folder.glob("*.jpg"))
                images.extend(imgs)
                print(f"  Found {len(imgs)} images in {split}/{emotion}/")
            else:
                print(f"  [WARN] Folder not found: {split_folder}")

        if not images:
            print(f"[SKIP] No images found for emotion: {emotion}")
            continue

        random.shuffle(images)
        images = images[:max_per_class]

        dest_folder = output / emotion
        dest_folder.mkdir(parents=True, exist_ok=True)

        for i, img_path in enumerate(images):
            ext = img_path.suffix
            dest_file = dest_folder / f"{emotion}_{i:04d}{ext}"
            shutil.copy2(img_path, dest_file)

        print(f"[OK] {emotion}: copied {len(images)} images -> dataset/{emotion}/")

    print("\n[DONE] Dataset prepared successfully!")
    print(f"Output folder: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Prepare FER-2013 dataset for emotion_detection_ml")
    parser.add_argument("--source", required=True, help="Path to extracted FER-2013 folder (contains train/ and test/)")
    parser.add_argument("--output", default="dataset", help="Output folder (default: dataset/)")
    parser.add_argument("--max-per-class", type=int, default=800, help="Max images per emotion class (default: 800)")
    parser.add_argument("--fresh", action="store_true", help="Delete and recreate output folder")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    random.seed(args.seed)

    print(f"\n=== FER-2013 Dataset Preparation ===")
    print(f"Source : {args.source}")
    print(f"Output : {args.output}")
    print(f"Max/class: {args.max_per_class}")
    print(f"Fresh  : {args.fresh}\n")

    prepare_from_folders(args.source, args.output, args.max_per_class, args.fresh)


if __name__ == "__main__":
    main()
