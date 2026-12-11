"""Shared helpers for the Soccer Vision notebooks.

Used by:
  01_crop.ipynb       -> detect_people, body_crop_box, face_crop_box
  02_train.ipynb      -> build_model, get_transforms, get_device
  03_evaluate.ipynb   -> load_checkpoint, get_transforms
  04_inference.ipynb  -> everything above
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

IMG_EXTS = {".jpg", ".jpeg"}

#keypoint indices used by YOLO pose models
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
HEAD_KPTS = [NOSE, L_EYE, R_EYE, L_EAR, R_EAR]

MODEL_IDS = {
    "resnet50": "resnet50.tv2_in1k",
    "vit": "vit_base_patch16_224.augreg_in21k",
}


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def get_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS)


# --------------------------------------------------------------------------- #
# Detection + cropping (YOLO pose gives person boxes AND head keypoints)
# --------------------------------------------------------------------------- #
def detect_people(pose_model, img_bgr: np.ndarray, conf: float = 0.4):
    """Run YOLO pose on one image.

    Returns a list of dicts sorted by box area (largest first):
      {"box": (x1, y1, x2, y2), "conf": float, "kpts": (17, 3) array [x, y, visibility]}
    """
    res = pose_model.predict(img_bgr, conf=conf, classes=[0], verbose=False)[0]
    people = []
    if res.boxes is None or len(res.boxes) == 0:
        return people
    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    if res.keypoints is not None and res.keypoints.data is not None:
        kpts = res.keypoints.data.cpu().numpy()  # (n, 17, 3)
    else:
        kpts = np.zeros((len(boxes), 17, 3), dtype=np.float32)
    for b, c, k in zip(boxes, confs, kpts):
        people.append({"box": tuple(float(v) for v in b), "conf": float(c), "kpts": k})
    people.sort(key=lambda p: (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]), reverse=True)
    return people


def _clip_box(x1, y1, x2, y2, w, h):
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, x2, y2


def face_crop_box(person, img_shape, kpt_conf: float = 0.5, scale: float = 2.2, min_size: int = 24):
    """Square box around the head, built from the nose/eye/ear keypoints.

    Falls back to the top of the person box when keypoints are weak.
    Returns None if no reasonable face region can be found.
    """
    h, w = img_shape[:2]
    k = person["kpts"]
    pts = np.array([k[i, :2] for i in HEAD_KPTS if k[i, 2] >= kpt_conf])
    x1, y1, x2, y2 = person["box"]
    bw, bh = x2 - x1, y2 - y1

    if len(pts) >= 2:
        cx, cy = pts.mean(axis=0)
        span = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
        size = max(span * scale, 0.12 * bh, min_size)
        cy -= 0.1 * size  # shift up a little: keypoints sit below the hairline
    elif len(pts) == 1:
        cx, cy = pts[0]
        size = max(0.5 * bw, min_size)
    else:
        return None  # e.g. player seen from behind -> no face to crop

    half = size / 2
    return _clip_box(cx - half, cy - half, cx + half, cy + half, w, h)


def crop(img: np.ndarray, box):
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def build_model(arch: str, num_classes: int, pretrained: bool = True, freeze_backbone: bool = False):
    import timm

    model = timm.create_model(MODEL_IDS[arch], pretrained=pretrained, num_classes=num_classes)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model


def get_transforms(model, train: bool):
    """Uses the model's own input size + normalisation (ViT and ResNet differ)."""
    from torchvision import transforms as T
    import timm

    cfg = timm.data.resolve_model_data_config(model)
    size = cfg["input_size"][-1]
    norm = T.Normalize(cfg["mean"], cfg["std"])
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.3, 0.3, 0.3, 0.05),
            T.RandomRotation(10),
            T.ToTensor(),
            norm,
        ])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), norm])


def save_checkpoint(path: Path, model, meta: dict):
    import torch

    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: Path, device=None):
    """Returns (model, meta). meta has arch, class_names, crop_type, ..."""
    import torch

    device = device or get_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    model = build_model(meta["arch"], len(meta["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta


# --------------------------------------------------------------------------- #
# Player info
# --------------------------------------------------------------------------- #
def load_players(path: Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}
