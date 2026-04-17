from datasets.voc_dataset import VOCDataset
from utils.transforms import get_transforms

DATA_ROOT = "data/voc_xml"

dataset = VOCDataset(DATA_ROOT, split="train", transforms=get_transforms(train=True))

print("Total train samples:", len(dataset))

img, target = dataset[0]
print("Image shape:", img.shape)
print("Boxes:", target["boxes"].shape)
print("Labels:", target["labels"])
