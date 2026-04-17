import os
import sys
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

# ---------------- PATH SETUP ----------------
PROJECT_ROOT = "/content/drive/MyDrive/treeDisease_colab"
sys.path.insert(0, PROJECT_ROOT)

from custom_datasets.voc_dataset import VOCDataset
from utils.transforms import get_transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# ---------------- CONFIG ----------------
DATA_ROOT = "data/voc_xml"
MODEL_RESUME_PATH = "models/faster_rcnn_epoch_30.pth"

START_EPOCH = 30
END_EPOCH = 40

BATCH_SIZE = 2
LEARNING_RATE = 0.005
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAVE_DIR = "models"
LOG_FILE = "logs/train_log_2.csv"

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs("logs", exist_ok=True)

# ---------------- DATASET ----------------
train_dataset = VOCDataset(
    DATA_ROOT,
    split="train",
    transforms=get_transforms(train=True)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    collate_fn=lambda x: tuple(zip(*x))
)

print(f"📂 Training images: {len(train_dataset)}")

# ---------------- MODEL ----------------
model = fasterrcnn_resnet50_fpn(weights=None)

in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(
    in_features, num_classes=2
)

model.load_state_dict(torch.load(MODEL_RESUME_PATH, map_location=DEVICE))
model.to(DEVICE)

print(f"✅ Resumed model from {MODEL_RESUME_PATH}")

# ---------------- OPTIMIZER ----------------
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(
    params,
    lr=LEARNING_RATE,
    momentum=0.9,
    weight_decay=0.0005
)

# ---------------- LOG HEADER ----------------
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w") as f:
        f.write("epoch,avg_loss\n")

# ---------------- TRAINING LOOP ----------------
for epoch in range(START_EPOCH + 1, END_EPOCH + 1):
    model.train()
    epoch_loss = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{END_EPOCH}")

    for images, targets in pbar:
        images = [img.to(DEVICE) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        epoch_loss += losses.item()
        pbar.set_postfix(loss=f"{losses.item():.4f}")

    avg_loss = epoch_loss / len(train_loader)

    # -------- SAVE MODEL --------
    model_path = os.path.join(SAVE_DIR, f"faster_rcnn_epoch_{epoch}.pth")
    torch.save(model.state_dict(), model_path)

    # -------- LOG --------
    with open(LOG_FILE, "a") as f:
        f.write(f"{epoch},{avg_loss}\n")

    print(f" Epoch {epoch} completed | Avg Loss: {avg_loss:.4f}")

print("\n Training completed up to epoch 40")
