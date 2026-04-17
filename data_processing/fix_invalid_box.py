import os
import xml.etree.ElementTree as ET

ROOT = "data/voc_xml"
ANN_DIR = os.path.join(ROOT, "Annotations")
SET_DIR = os.path.join(ROOT, "ImageSets", "Main")

splits = ["train", "val", "test"]

def has_valid_boxes(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        for obj in root.findall("object"):
            bndbox = obj.find("bndbox")
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)

            if xmax <= xmin or ymax <= ymin:
                return False

        return True
    except:
        return False


for split in splits:
    split_file = os.path.join(SET_DIR, f"{split}.txt")

    with open(split_file) as f:
        ids = [line.strip() for line in f.readlines()]

    valid_ids = []
    removed = 0

    for img_id in ids:
        xml_path = os.path.join(ANN_DIR, img_id + ".xml")

        if has_valid_boxes(xml_path):
            valid_ids.append(img_id)
        else:
            removed += 1

    with open(split_file, "w") as f:
        for vid in valid_ids:
            f.write(vid + "\n")

    print(f"{split}: removed {removed} images with invalid bounding boxes")
