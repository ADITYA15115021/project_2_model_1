import os
import torch
import cv2
from PIL import Image
import numpy as np

from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision import transforms

# ---------------- CONFIG ----------------
MODEL_PATH = "models/faster_rcnn_epoch_40.pth"   # or epoch_30.pth
IMAGE_DIR = "test/samples"   # input images
OUTPUT_DIR = "test_results/sample_detections"

CONF_THRESH = 0.4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.ToTensor()
])

# ---------------- LOAD MODEL ----------------
model = fasterrcnn_resnet50_fpn(weights=None)

in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(
    in_features, num_classes=2
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

print("✅ Model loaded")
print(f"📂 Reading images from: {IMAGE_DIR}")

# ---------------- INFERENCE ----------------
for img_name in os.listdir(IMAGE_DIR):
    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(IMAGE_DIR, img_name)
    img_pil = Image.open(img_path).convert("RGB")
    img_tensor = transform(img_pil).to(DEVICE)

    with torch.no_grad():
        outputs = model([img_tensor])[0]

    boxes = outputs["boxes"].cpu().numpy()
    scores = outputs["scores"].cpu().numpy()

    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    for box, score in zip(boxes, scores):
        if score < CONF_THRESH:
            continue

        x1, y1, x2, y2 = box.astype(int)

        # cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 0, 255), 2)
        # cv2.putText(
        #     img_cv,
        #     f"Unhealthy ({score:.2f})",
        #     (x1, y1 - 8),
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     0.5,
        #     (0, 0, 255),
        #     2
        # )

        cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 0, 255), 2)


    out_path = os.path.join(OUTPUT_DIR, img_name)
    cv2.imwrite(out_path, img_cv)

    print(f"🖼️ Processed: {img_name}")

print(f"\nResults saved to: {OUTPUT_DIR}")
