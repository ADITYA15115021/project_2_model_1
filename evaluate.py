import torch
import os
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont

# ---------------- PATH ----------------
PROJECT_ROOT = "/content/drive/MyDrive/treeDisease_colab"
sys.path.insert(0, PROJECT_ROOT)

from custom_datasets.voc_dataset import VOCDataset
from utils.transforms import get_transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# ---------------- CONFIG ----------------
DATA_ROOT = "data/voc_xml"
MODEL_PATH = "models/faster_rcnn_epoch_40.pth"

RESULTS_DIR = "results_epoch_40"
DETECTION_DIR = os.path.join(RESULTS_DIR, "detections")

CONF_THRESH = 0.6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DETECTION_DIR, exist_ok=True)

# ---------------- DATA ----------------
val_dataset = VOCDataset(DATA_ROOT, "val", get_transforms(False))
val_loader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    collate_fn=lambda x: tuple(zip(*x))
)

print("📂 Validation images:", len(val_dataset))

# ---------------- MODEL ----------------
model = fasterrcnn_resnet50_fpn(weights=None)
in_feat = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, 2)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

print("✅ Model loaded")

# ---------------- HELPERS ----------------
def iou(box1, box2):
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
    area2 = (box2[2]-box2[0])*(box2[3]-box2[1])
    union = area1 + area2 - inter
    return inter / union if union else 0

# ---------------- METRIC STORAGE ----------------
TP = FP = FN = 0
ious, scores = [], []
precision_curve, recall_curve = [], []

# ---------------- EVALUATION + VISUALIZATION ----------------
with torch.no_grad():
    for idx, (imgs, targets) in enumerate(tqdm(val_loader, desc="Evaluating")):
        img = imgs[0].to(DEVICE)
        target = targets[0]

        out = model([img])[0]
        gt_boxes = target["boxes"].cpu().numpy()

        matched = set()

        # --- metrics ---
        for pb, sc in zip(out["boxes"].cpu().numpy(), out["scores"].cpu().numpy()):
            if sc < CONF_THRESH:
                continue

            iou_vals = [iou(pb, g) for g in gt_boxes]
            best_iou = max(iou_vals) if iou_vals else 0

            scores.append(sc)
            ious.append(best_iou)

            if best_iou >= 0.5:
                TP += 1
                matched.add(np.argmax(iou_vals))
            else:
                FP += 1

        FN += len(gt_boxes) - len(matched)

        p = TP / (TP+FP) if TP+FP else 0
        r = TP / (TP+FN) if TP+FN else 0
        precision_curve.append(p)
        recall_curve.append(r)

        # --- SAVE VISUALIZATION (first 10 images only) ---
        if idx < 10:
            #img_pil = Image.open(val_dataset.images[idx]).convert("RGB")
            img_id = val_dataset.image_ids[idx]
            img_path = os.path.join(DATA_ROOT, "JPEGImages", img_id + ".jpg")
            img_pil = Image.open(img_path).convert("RGB")

            draw = ImageDraw.Draw(img_pil)

            for box, score in zip(out["boxes"], out["scores"]):
                if score < CONF_THRESH:
                    continue
                x1, y1, x2, y2 = box.cpu().numpy()
                draw.rectangle([x1,y1,x2,y2], outline="red", width=2)
                draw.text((x1, y1), f"{score:.2f}", fill="red")

            img_pil.save(f"{DETECTION_DIR}/det_{idx}.jpg")

# ---------------- FINAL METRICS ----------------
precision = TP / (TP+FP)
recall = TP / (TP+FN)
f1 = 2*precision*recall/(precision+recall)

ious = np.array(ious)
map50 = np.mean(ious >= 0.5)
map5095 = np.mean([(ious >= t).mean() for t in np.arange(0.5, 1.0, 0.05)])

# ---------------- SAVE METRICS ----------------
with open(f"{RESULTS_DIR}/metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Precision","Recall","F1","mAP50","mAP50-95"])
    w.writerow([precision, recall, f1, map50, map5095])

# ---------------- PLOTS ----------------
plt.figure()
plt.plot(recall_curve, precision_curve)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve")
plt.grid()
plt.savefig(f"{RESULTS_DIR}/pr_curve.png")
plt.close()

plt.figure()
plt.hist(ious, bins=30)
plt.xlabel("IoU")
plt.ylabel("Count")
plt.title("IoU Distribution")
plt.savefig(f"{RESULTS_DIR}/iou_hist.png")
plt.close()

plt.figure()
plt.scatter(scores, ious, alpha=0.4)
plt.xlabel("Confidence")
plt.ylabel("IoU")
plt.title("Confidence vs IoU")
plt.savefig(f"{RESULTS_DIR}/confidence_vs_iou.png")
plt.close()

print("\n📊 FINAL METRICS")
print("Precision:", precision)
print("Recall   :", recall)
print("F1       :", f1)
print("mAP@0.5  :", map50)
print("mAP@0.5:95:", map5095)

print(f"\n📁 Results saved in `{RESULTS_DIR}/`")
