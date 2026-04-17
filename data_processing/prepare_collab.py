import os
import shutil

# ===============================
# CONFIG (IMPORTANT)
# ===============================

# You are running this script from inside: treeDisease/
# So source path is RELATIVE to this folder
SRC_ROOT = "data/voc_xml"

# New reduced project will be created here
DEST_ROOT = "treeDisease_colab/data/voc_xml"

# Number of training images to keep
MAX_TRAIN_IMAGES = 500   # change to 1000 later if needed


# ===============================
# CREATE REQUIRED FOLDERS
# ===============================
os.makedirs(os.path.join(DEST_ROOT, "JPEGImages"), exist_ok=True)
os.makedirs(os.path.join(DEST_ROOT, "Annotations"), exist_ok=True)
os.makedirs(os.path.join(DEST_ROOT, "ImageSets", "Main"), exist_ok=True)


# ===============================
# COPY ImageSets (train/val/test)
# ===============================
src_sets = os.path.join(SRC_ROOT, "ImageSets", "Main")
dst_sets = os.path.join(DEST_ROOT, "ImageSets", "Main")

for fname in ["train.txt", "val.txt", "test.txt"]:
    src_file = os.path.join(src_sets, fname)
    dst_file = os.path.join(dst_sets, fname)

    if not os.path.exists(src_file):
        raise FileNotFoundError(f"Missing file: {src_file}")

    shutil.copy(src_file, dst_file)


# ===============================
# READ TRAIN IDS (LIMITED)
# ===============================
with open(os.path.join(src_sets, "train.txt")) as f:
    train_ids = [line.strip() for line in f.readlines()[:MAX_TRAIN_IMAGES]]


# ===============================
# COPY TRAIN IMAGES + XML
# ===============================
for img_id in train_ids:
    img_src = os.path.join(SRC_ROOT, "JPEGImages", img_id + ".jpg")
    xml_src = os.path.join(SRC_ROOT, "Annotations", img_id + ".xml")

    if os.path.exists(img_src) and os.path.exists(xml_src):
        shutil.copy(
            img_src,
            os.path.join(DEST_ROOT, "JPEGImages", img_id + ".jpg")
        )
        shutil.copy(
            xml_src,
            os.path.join(DEST_ROOT, "Annotations", img_id + ".xml")
        )


# ===============================
# COPY VAL & TEST COMPLETELY
# ===============================
for split in ["val", "test"]:
    with open(os.path.join(src_sets, f"{split}.txt")) as f:
        ids = [line.strip() for line in f.readlines()]

    for img_id in ids:
        img_src = os.path.join(SRC_ROOT, "JPEGImages", img_id + ".jpg")
        xml_src = os.path.join(SRC_ROOT, "Annotations", img_id + ".xml")

        if os.path.exists(img_src) and os.path.exists(xml_src):
            shutil.copy(
                img_src,
                os.path.join(DEST_ROOT, "JPEGImages", img_id + ".jpg")
            )
            shutil.copy(
                xml_src,
                os.path.join(DEST_ROOT, "Annotations", img_id + ".xml")
            )


# ===============================
# DONE
# ===============================
print("✅ Reduced dataset prepared for Colab")
print(f"📸 Training images copied: {len(train_ids)}")
print("📁 Destination:", DEST_ROOT)
