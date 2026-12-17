"""Build the images_dataset folder used by the sequential and parallel programs.

The Kaggle dataset is split into train, validation and test folders. This script
copies the images of all three into one folder per class. The name of the split is
added to each file name so that two images with the same name cannot overwrite
each other.

Run from the repository root:
    python src/prepare_dataset.py                  # splits are in the repository root
    python src/prepare_dataset.py --src archive    # splits are in another folder
"""
import argparse
import os
import shutil

SPLITS = ["train", "validation", "test"]
DST = "images_dataset"
IMAGE_TYPES = (".png", ".jpg", ".jpeg")


def prepare_dataset(src, dst=DST):
    for split in SPLITS:
        split_path = os.path.join(src, split)
        if not os.path.isdir(split_path):
            print(f"'{split}' folder not found in '{src}', skipped")
            continue

        for class_name in sorted(os.listdir(split_path)):
            class_path = os.path.join(split_path, class_name)
            if not os.path.isdir(class_path):
                continue

            os.makedirs(os.path.join(dst, class_name), exist_ok=True)
            for img_name in sorted(os.listdir(class_path)):
                if img_name.lower().endswith(IMAGE_TYPES):
                    shutil.copy2(os.path.join(class_path, img_name),
                                 os.path.join(dst, class_name, f"{split}_{img_name}"))

    if not os.path.isdir(dst):
        print("No images were copied. Check the --src path.")
        return

    total = sum(len(files) for _, _, files in os.walk(dst))
    print(total, "images in", len(os.listdir(dst)), "class folders")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=".", help="folder that contains train, validation and test")
    prepare_dataset(parser.parse_args().src)
