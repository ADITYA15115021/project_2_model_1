import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from datasets.voc_dataset import VOCDataset
from utils.transforms import get_transforms


# ===============================
# Configuration
# ===============================
DATA_ROOT = "data/voc_xml"
NUM_CLASSES = 2          # 1 unhealthy tree + background
NUM_EPOCHS = 5
BATCH_SIZE = 1
LEARNING_RATE = 0.005

DEVICE = torch.device("cpu")


# ===============================
# Model
# ===============================
def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn(pretrained=True)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, num_classes
    )
    return model


# ===============================
# Dataset & DataLoader
# ===============================
train_dataset = VOCDataset(
    DATA_ROOT, "train", transforms=get_transforms(train=True)
)


# Limit training data for fast experimentation
train_dataset.image_ids = train_dataset.image_ids[:500]







def collate_fn(batch):
    return tuple(zip(*batch))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)


# ===============================
# Model setup
# ===============================
model = get_model(NUM_CLASSES)
model.to(DEVICE)

# 🔒 Freeze backbone for CPU speed
for param in model.backbone.parameters():
    param.requires_grad = False

params = [p for p in model.parameters() if p.requires_grad]

optimizer = torch.optim.SGD(
    params,
    lr=LEARNING_RATE,
    momentum=0.9,
    weight_decay=0.0005
)


# ===============================
# Logging setup
# ===============================
os.makedirs("logs", exist_ok=True)
os.makedirs("models", exist_ok=True)

log_file = "logs/train_log.csv"
with open(log_file, "w") as f:
    f.write("epoch,avg_loss\n")


# ===============================
# Training loop (with tqdm)
# ===============================
print("🚀 Training started")
print(f"Train images: {len(train_dataset)}")
print(f"Epochs: {NUM_EPOCHS}, Batch size: {BATCH_SIZE}")
print("Backbone frozen: YES\n")

for epoch in range(NUM_EPOCHS):
    model.train()
    epoch_loss = 0.0

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch+1}/{NUM_EPOCHS}",
        leave=True
    )

    for images, targets in progress_bar:
        images = [img.to(DEVICE) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        epoch_loss += losses.item()

        # update progress bar with current loss
        progress_bar.set_postfix(
            loss=f"{losses.item():.4f}"
        )

    avg_loss = epoch_loss / len(train_loader)

    # console summary (epoch-level)
    print(f"✅ Epoch {epoch+1} completed — Avg Loss: {avg_loss:.4f}")

    # CSV log
    with open(log_file, "a") as f:
        f.write(f"{epoch+1},{avg_loss}\n")


# ===============================
# Save model
# ===============================
torch.save(model.state_dict(), "models/faster_rcnn_final.pth")

print("\n✅ Training complete")
print("📦 Model saved to models/faster_rcnn_final.pth")
print("📊 Logs saved to logs/train_log.csv")
