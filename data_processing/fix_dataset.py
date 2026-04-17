import os

ROOT = "data/voc_xml"
IMG_DIR = os.path.join(ROOT, "JPEGImages")
ANN_DIR = os.path.join(ROOT, "Annotations")
SET_DIR = os.path.join(ROOT, "ImageSets", "Main")

splits = ["train", "val", "test"]

for split in splits:
    split_file = os.path.join(SET_DIR, f"{split}.txt")
    with open(split_file) as f:
        ids = [line.strip() for line in f.readlines()]

    valid_ids = []
    missing = 0

    for img_id in ids:
        img_path = os.path.join(IMG_DIR, img_id + ".jpg")
        ann_path = os.path.join(ANN_DIR, img_id + ".xml")

        if os.path.exists(img_path) and os.path.exists(ann_path):
            valid_ids.append(img_id)
        else:
            missing += 1

    # overwrite split file
    with open(split_file, "w") as f:
        for vid in valid_ids:
            f.write(vid + "\n")

    print(f"{split}: removed {missing} broken samples")
