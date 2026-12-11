# ==============================================================
# ARCADE: coronary artery segmentation in X-ray angiography
# Trains a ResUNet++-style network on the ARCADE dataset, then tests it.
# Before running, set BASE_DIR and SAVE_DIR below to folders on your machine.
# ==============================================================


import os
import json
import cv2
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt


import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch import amp


# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = "/home/user2/AABG/arcade/syntax"


TRAIN_IMG_DIR = os.path.join(BASE_DIR, "train", "images")
TRAIN_ANN = os.path.join(BASE_DIR, "train", "annotations", "train.json")
VAL_IMG_DIR = os.path.join(BASE_DIR, "val", "images")
VAL_ANN = os.path.join(BASE_DIR, "val", "annotations", "val.json")
TEST_IMG_DIR = os.path.join(BASE_DIR, "test", "images")
TEST_ANN = os.path.join(BASE_DIR, "test", "annotations", "test.json")


IMG_SIZE = (512, 512)
BATCH_SIZE = 4
EPOCHS = 100
INITIAL_LR = 1e-4
MAX_LR = 4e-4
NUM_WORKERS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = (DEVICE.type == "cuda")
PATIENCE_ES = 50


SAVE_DIR = "/home/user2/AABG/ARCADE_models"
os.makedirs(SAVE_DIR, exist_ok=True)
BEST_MODEL_PATH = os.path.join(SAVE_DIR, "resunetpp_ultra_085.pth")


# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==============================================================
# ADVANCED PREPROCESSING
# ==============================================================


def advanced_vessel_preprocessing_v2(image):
    """Advanced multi-stage vessel enhancement"""
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
   
    enhanced = image.copy()
   
    # Stage 1: Background normalization
    kernel_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    background = cv2.morphologyEx(enhanced, cv2.MORPH_OPEN, kernel_bg)
    enhanced = cv2.subtract(enhanced, background)
    enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
   
    # Stage 2: Adaptive CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    enhanced = clahe.apply(enhanced)
   
    # Stage 3: Multi-scale vessel enhancement
    vessel_enhancements = []
    for ksize in [5, 7, 9, 11, 13]:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        tophat = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel)
        blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)
        vessel_map = cv2.subtract(tophat, (blackhat * 0.3).astype(np.uint8))
        vessel_enhancements.append(vessel_map)
   
    vessel_enhanced = np.maximum.reduce(vessel_enhancements).astype(np.uint8)
   
    # Stage 4: Weighted combination
    enhanced = cv2.addWeighted(enhanced.astype(np.uint8), 0.6, vessel_enhanced.astype(np.uint8), 0.4, 0)
   
    # Stage 5: Bilateral filter
    enhanced = cv2.bilateralFilter(enhanced, d=7, sigmaColor=50, sigmaSpace=50)
   
    # Stage 6: Contrast stretching
    p2, p98 = np.percentile(enhanced, (2, 98))
    enhanced = np.clip((enhanced - p2) * 255.0 / (p98 - p2 + 1e-7), 0, 255).astype(np.uint8)
   
    return enhanced


# ==============================================================
# UTILITIES
# ==============================================================


def poly_to_mask(segmentation, height, width):
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(segmentation, dtype=np.int32).reshape(-1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask


# ==============================================================
# DATASET
# ==============================================================


class ARCADEDataset(Dataset):
    def __init__(self, images_dir, ann_json, transforms=None,
                 img_size=(512, 512), ignore_category_ids=None,
                 use_preprocessing=True):
        self.images_dir = Path(images_dir)
        self.transforms = transforms
        self.img_size = img_size
        self.ignore_category_ids = set(ignore_category_ids or [])
        self.use_preprocessing = use_preprocessing


        with open(ann_json, "r") as f:
            data = json.load(f)
        self.images = data["images"]
        self.annotations = data["annotations"]


        self.img_to_anns = {}
        for ann in self.annotations:
            if ann.get("category_id") in self.ignore_category_ids:
                continue
            self.img_to_anns.setdefault(ann["image_id"], []).append(ann)


    def __len__(self):
        return len(self.images)


    def __getitem__(self, idx):
        info = self.images[idx]
        img_id = info["id"]
        img_path = self.images_dir / info["file_name"]


        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Unable to read {img_path}")
        h0, w0 = img.shape[:2]


        if self.use_preprocessing:
            img = advanced_vessel_preprocessing_v2(img)


        mask_full = np.zeros((h0, w0), dtype=np.uint8)
        for ann in self.img_to_anns.get(img_id, []):
            segs = ann.get("segmentation", [])
            if isinstance(segs, list):
                for seg in segs:
                    if len(seg) < 6:
                        continue
                    try:
                        poly_mask = poly_to_mask(seg, h0, w0)
                        mask_full = np.maximum(mask_full, poly_mask)
                    except Exception:
                        continue


        img_resized = cv2.resize(img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask_full, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
        mask_resized = (mask_resized > 0.5).astype(np.uint8)


        image = np.expand_dims(img_resized, axis=2)
        mask = np.expand_dims(mask_resized, axis=2)


        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
            if isinstance(mask, torch.Tensor):
                mask = mask.float()
            else:
                mask = torch.tensor(mask, dtype=torch.float32).permute(2, 0, 1)
        else:
            image = image.astype(np.float32) / 255.0
            image = np.transpose(image, (2, 0, 1))
            image = torch.tensor(image, dtype=torch.float32)
            mask = torch.tensor(np.transpose(mask, (2, 0, 1)), dtype=torch.float32)


        mask = mask.squeeze()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)


        return image, mask


# ==============================================================
# AUGMENTATIONS
# ==============================================================


def get_transforms(img_size=(512, 512), train=True):
    h, w = img_size
    if train:
        return A.Compose([
            A.Resize(h, w),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=25, p=0.7, border_mode=cv2.BORDER_CONSTANT),
            A.OneOf([
                A.ElasticTransform(alpha=80, sigma=8, p=1.0),
                A.GridDistortion(num_steps=6, distort_limit=0.35, p=1.0),
                A.OpticalDistortion(distort_limit=0.3, shift_limit=0.3, p=1.0),
            ], p=0.5),
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1.0),
                A.CLAHE(clip_limit=4.0, p=1.0),
                A.RandomGamma(gamma_limit=(70, 130), p=1.0),
            ], p=0.7),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 70.0), p=1.0),
                A.MultiplicativeNoise(multiplier=(0.85, 1.15), p=1.0),
            ], p=0.4),
            A.OneOf([
                A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1.0),
                A.Blur(blur_limit=3, p=1.0),
                A.MotionBlur(blur_limit=3, p=1.0),
            ], p=0.3),
            A.CoarseDropout(max_holes=8, max_height=32, max_width=32, min_holes=1, min_height=8, min_width=8, fill_value=0, p=0.3),
            A.Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(h, w),
            A.Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2(),
        ])


# ==============================================================
# MODEL COMPONENTS
# ==============================================================


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )


    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 8), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels, bias=False),
            nn.Sigmoid()
        )


    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ResUNetPPEncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout_rate=0.0):
        super().__init__()
        self.res_block = ResidualBlock(in_ch, out_ch, stride)
        self.se_block = SEBlock(out_ch)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()


    def forward(self, x):
        x = self.res_block(x)
        x = self.se_block(x)
        x = self.dropout(x)
        return x


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)


    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.conv4 = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=18, dilation=18, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.project = nn.Sequential(nn.Conv2d(out_channels * 5, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


    def forward(self, x):
        size = x.shape[2:]
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        feat4 = self.conv4(x)
        feat5 = F.interpolate(self.pool(x), size=size, mode='bilinear', align_corners=False)
        out = torch.cat([feat1, feat2, feat3, feat4, feat5], dim=1)
        return self.project(out)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout_rate=0.0):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.attention = AttentionGate(F_g=out_ch, F_l=skip_ch, F_int=out_ch // 2)
        self.conv = ResUNetPPEncoderBlock(out_ch + skip_ch, out_ch, dropout_rate=dropout_rate)


    def forward(self, x, skip):
        x = self.upsample(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        skip = self.attention(g=x, x=skip)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class ResUNetPPWithDeepSupervision(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base_filters=52):
        super().__init__()
        f = [base_filters, base_filters*2, base_filters*4, base_filters*8, base_filters*16]
       
        self.input_conv = nn.Sequential(nn.Conv2d(in_ch, f[0], 3, padding=1, bias=False), nn.BatchNorm2d(f[0]), nn.ReLU(inplace=True))
        self.enc1 = ResUNetPPEncoderBlock(f[0], f[0], dropout_rate=0.05)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResUNetPPEncoderBlock(f[0], f[1], dropout_rate=0.05)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResUNetPPEncoderBlock(f[1], f[2], dropout_rate=0.1)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResUNetPPEncoderBlock(f[2], f[3], dropout_rate=0.1)
        self.pool4 = nn.MaxPool2d(2)
       
        self.bridge = nn.Sequential(
            ResUNetPPEncoderBlock(f[3], f[4], dropout_rate=0.15),
            ASPP(f[4], f[4]),
            ResUNetPPEncoderBlock(f[4], f[4], dropout_rate=0.15)
        )
       
        self.dec4 = DecoderBlock(f[4], f[3], f[3], dropout_rate=0.05)
        self.dec3 = DecoderBlock(f[3], f[2], f[2], dropout_rate=0.05)
        self.dec2 = DecoderBlock(f[2], f[1], f[1], dropout_rate=0.0)
        self.dec1 = DecoderBlock(f[1], f[0], f[0], dropout_rate=0.0)
       
        self.output = nn.Conv2d(f[0], out_ch, 1)
        self.ds4 = nn.Conv2d(f[3], out_ch, 1)
        self.ds3 = nn.Conv2d(f[2], out_ch, 1)
        self.ds2 = nn.Conv2d(f[1], out_ch, 1)


    def forward(self, x, return_ds=False):
        h, w = x.shape[2:]
        x0 = self.input_conv(x)
        e1 = self.enc1(x0)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bridge(self.pool4(e4))
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        out = self.output(d1)
       
        if return_ds and self.training:
            ds4 = F.interpolate(self.ds4(d4), size=(h, w), mode='bilinear', align_corners=False)
            ds3 = F.interpolate(self.ds3(d3), size=(h, w), mode='bilinear', align_corners=False)
            ds2 = F.interpolate(self.ds2(d2), size=(h, w), mode='bilinear', align_corners=False)
            return out, [ds4, ds3, ds2]
        return out


# ==============================================================
# LOSS FUNCTIONS
# ==============================================================


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth


    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        if probs.dim() == 3:
            probs = probs.unsqueeze(1)
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)
        intersection = (probs * targets).sum()
        dice = (2. * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1 - dice


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma


    def forward(self, logits, targets):
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        if self.alpha >= 0:
            alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
            focal_weight = alpha_t * focal_weight
        return (focal_weight * bce_loss).mean()


class CenterlineBoundaryDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth


    def soft_skeletonize(self, x):
        kernel = torch.ones(1, 1, 3, 3, device=x.device) / 9.0
        for _ in range(3):
            x_eroded = F.conv2d(x, kernel, padding=1)
            x = torch.min(x, x_eroded)
        return x


    def soft_dice(self, pred, target):
        intersection = (pred * target).sum()
        return (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)


    def centerline_dice(self, pred, target):
        pred_skel = self.soft_skeletonize(pred)
        target_skel = self.soft_skeletonize(target)
        cl_dice_pred = self.soft_dice(pred_skel * target, target)
        cl_dice_target = self.soft_dice(target_skel * pred, pred)
        return (cl_dice_pred + cl_dice_target) / 2.0


    def boundary_dice(self, pred, target):
        kernel = torch.ones(1, 1, 3, 3, device=pred.device)
        pred_dilate = F.conv2d(pred, kernel, padding=1)
        pred_erode = -F.conv2d(-pred, kernel, padding=1)
        pred_boundary = pred_dilate - pred_erode
        target_dilate = F.conv2d(target, kernel, padding=1)
        target_erode = -F.conv2d(-target, kernel, padding=1)
        target_boundary = target_dilate - target_erode
        return self.soft_dice(pred_boundary, target_boundary)


    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        if probs.dim() == 3:
            probs = probs.unsqueeze(1)
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)
        dice = 1 - self.soft_dice(probs, targets)
        cl_dice = 1 - self.centerline_dice(probs, targets)
        b_dice = 1 - self.boundary_dice(probs, targets)
        return 0.5 * dice + 0.3 * cl_dice + 0.2 * b_dice


class OptimizedCombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice = DiceLoss(smooth=1.0)
        self.cbdice = CenterlineBoundaryDiceLoss(smooth=1.0)
        self.focal = FocalLoss(alpha=0.25, gamma=2.0)


    def forward(self, logits, targets):
        return 0.4 * self.dice(logits, targets) + 0.4 * self.cbdice(logits, targets) + 0.2 * self.focal(logits, targets)


def deep_supervision_loss(outputs, masks, criterion):
    if isinstance(outputs, tuple):
        main_out, ds_outs = outputs
        main_loss = criterion(main_out, masks)
        ds_loss = sum(w * criterion(ds_out, masks) for w, ds_out in zip([0.6, 0.4, 0.2], ds_outs))
        return main_loss + 0.5 * ds_loss
    return criterion(outputs, masks)


# ==============================================================
# METRICS
# ==============================================================


def compute_all_metrics(logits, targets, threshold=0.5, eps=1e-7):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    preds_flat = preds.view(-1).cpu().numpy()
    targets_flat = targets.view(-1).cpu().numpy()
   
    TP = ((preds_flat == 1) & (targets_flat == 1)).sum()
    TN = ((preds_flat == 0) & (targets_flat == 0)).sum()
    FP = ((preds_flat == 1) & (targets_flat == 0)).sum()
    FN = ((preds_flat == 0) & (targets_flat == 1)).sum()
   
    dice = (2 * TP + eps) / (2 * TP + FP + FN + eps)
    iou = (TP + eps) / (TP + FP + FN + eps)
    precision = (TP + eps) / (TP + FP + eps)
    recall = (TP + eps) / (TP + FN + eps)
    f1 = (2 * precision * recall) / (precision + recall + eps)
    specificity = (TN + eps) / (TN + FP + eps)
    accuracy = (TP + TN + eps) / (TP + TN + FP + FN + eps)
   
    return {'dice': float(dice), 'iou': float(iou), 'precision': float(precision),
            'recall': float(recall), 'f1': float(f1), 'specificity': float(specificity), 'accuracy': float(accuracy)}


# ==============================================================
# TRAINING & VALIDATION
# ==============================================================


def train_one_epoch_enhanced(model, loader, optimizer, criterion, scaler, epoch):
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [TRAIN]")
   
    for imgs, masks in pbar:
        imgs = imgs.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
       
        if USE_AMP and scaler is not None:
            with amp.autocast(device_type="cuda"):
                outputs = model(imgs, return_ds=True)
                loss = deep_supervision_loss(outputs, masks, criterion)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs, return_ds=True)
            loss = deep_supervision_loss(outputs, masks, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
       
        main_out = outputs[0] if isinstance(outputs, tuple) else outputs
        metrics = compute_all_metrics(main_out, masks)
        running_loss += loss.item()
        running_dice += metrics['dice']
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'dice': f"{metrics['dice']:.4f}", 'lr': f"{optimizer.param_groups[0]['lr']:.2e}"})
   
    n = len(loader)
    return running_loss / n, running_dice / n


@torch.no_grad()
def validate_with_tta(model, loader, criterion, epoch):
    model.eval()
    running_loss = 0.0
    agg_metrics = {'dice': 0.0, 'iou': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'specificity': 0.0, 'accuracy': 0.0}
    pbar = tqdm(loader, desc=f"Epoch {epoch} [VAL+TTA]")
   
    for imgs, masks in pbar:
        imgs = imgs.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
       
        outs = []
        outs.append(model(imgs, return_ds=False))
        out_h = model(torch.flip(imgs, dims=[3]), return_ds=False)
        outs.append(torch.flip(out_h, dims=[3]))
        out_v = model(torch.flip(imgs, dims=[2]), return_ds=False)
        outs.append(torch.flip(out_v, dims=[2]))
        out_hv = model(torch.flip(imgs, dims=[2, 3]), return_ds=False)
        outs.append(torch.flip(out_hv, dims=[2, 3]))
       
        outputs_avg = torch.mean(torch.stack(outs), dim=0)
        loss = criterion(outputs_avg, masks)
        metrics = compute_all_metrics(outputs_avg, masks)
       
        running_loss += loss.item()
        for k in agg_metrics:
            agg_metrics[k] += metrics[k]
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'dice': f"{metrics['dice']:.4f}"})
   
    n = len(loader)
    for k in agg_metrics:
        agg_metrics[k] /= n
    return running_loss / n, agg_metrics


# ==============================================================
# POSTPROCESSING
# ==============================================================


def advanced_postprocessing(pred_mask, min_size=15):
    try:
        from skimage import measure, morphology
    except ImportError:
        # Fallback if skimage not available
        binary = (pred_mask > 0.4).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        refined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        return refined.astype(np.float32)
   
    binary = (pred_mask > 0.4).astype(np.uint8)
    labeled = measure.label(binary)
    props = measure.regionprops(labeled)
   
    refined = np.zeros_like(binary)
    for prop in props:
        if prop.area >= min_size:
            if prop.eccentricity > 0.6 or prop.area > 60:
                refined[labeled == prop.label] = 1
   
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel, iterations=2)
   
    return refined.astype(np.float32)


@torch.no_grad()
def evaluate_test_with_metrics(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    agg_metrics = {'dice': 0.0, 'iou': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'specificity': 0.0, 'accuracy': 0.0}
    pbar = tqdm(loader, desc="TEST [TTA + Postprocess]")
   
    for imgs, masks in pbar:
        imgs = imgs.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
       
        outs = []
        outs.append(model(imgs, return_ds=False))
        out_h = model(torch.flip(imgs, dims=[3]), return_ds=False)
        outs.append(torch.flip(out_h, dims=[3]))
        out_v = model(torch.flip(imgs, dims=[2]), return_ds=False)
        outs.append(torch.flip(out_v, dims=[2]))
        out_hv = model(torch.flip(imgs, dims=[2, 3]), return_ds=False)
        outs.append(torch.flip(out_hv, dims=[2, 3]))
       
        outputs_avg = torch.mean(torch.stack(outs), dim=0)
        probs = torch.sigmoid(outputs_avg).cpu().numpy()
        postprocessed = np.zeros_like(probs)
       
        for i in range(probs.shape[0]):
            postprocessed[i, 0] = advanced_postprocessing(probs[i, 0])
       
        postprocessed = np.clip(postprocessed, 1e-7, 1 - 1e-7)
        postprocessed_logits = torch.from_numpy(np.log(postprocessed / (1 - postprocessed))).to(DEVICE)
       
        loss = criterion(postprocessed_logits, masks)
        metrics = compute_all_metrics(postprocessed_logits, masks)
       
        running_loss += loss.item()
        for k in agg_metrics:
            agg_metrics[k] += metrics[k]
   
    n = len(loader)
    for k in agg_metrics:
        agg_metrics[k] /= n
    return running_loss / n, agg_metrics


# ==============================================================
# LR SCHEDULER
# ==============================================================


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, initial_lr, max_lr, min_lr=1e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.initial_lr = initial_lr
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.current_epoch = 0


    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            lr = self.initial_lr + (self.max_lr - self.initial_lr) * (self.current_epoch / self.warmup_epochs)
        else:
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr


# ==============================================================
# MAIN
# ==============================================================


def main():
    print(f"\n{'='*70}")
    print(f"{'ResUNet++ for coronary artery segmentation':^70}")
    print(f"{'='*70}")
    print(f"Device: {DEVICE}")
    print(f"Image Size: {IMG_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Initial LR: {INITIAL_LR} → Max LR: {MAX_LR}")
    print(f"Base Filters: 52")
    print(f"{'='*70}\n")


    train_ds = ARCADEDataset(TRAIN_IMG_DIR, TRAIN_ANN, transforms=get_transforms(IMG_SIZE, train=True), img_size=IMG_SIZE, ignore_category_ids=[26], use_preprocessing=True)
    val_ds = ARCADEDataset(VAL_IMG_DIR, VAL_ANN, transforms=get_transforms(IMG_SIZE, train=False), img_size=IMG_SIZE, ignore_category_ids=[26], use_preprocessing=True)
    test_ds = ARCADEDataset(TEST_IMG_DIR, TEST_ANN, transforms=get_transforms(IMG_SIZE, train=False), img_size=IMG_SIZE, ignore_category_ids=[26], use_preprocessing=True)


    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)


    print(f"Train/Val/Test: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")


    model = ResUNetPPWithDeepSupervision(in_ch=1, out_ch=1, base_filters=52).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params/1e6:.2f}M\n")


    criterion = OptimizedCombinedLoss()
    optimizer = optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=1e-5, betas=(0.9, 0.999), eps=1e-8)
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=20, total_epochs=EPOCHS, initial_lr=INITIAL_LR, max_lr=MAX_LR, min_lr=1e-7)
    scaler = amp.GradScaler() if USE_AMP else None


    best_val_dice = -1.0
    epochs_no_improve = 0


    print(f"{'='*70}")
    print("🚀 ULTRA Optimizations:")
    print("  1. 6-stage advanced preprocessing")
    print("  2. 10+ diversified augmentations")
    print("  3. 52 base filters (increased capacity)")
    print("  4. Optimized loss: 0.4 Dice + 0.4 ClDice + 0.2 Focal")
    print("  5. Strong deep supervision (0.6/0.4/0.2)")
    print("  6. Light dropout (0.05-0.15)")
    print("  7. 4-flip TTA")
    print("  8. Advanced postprocessing")
    print("  9. Warmup cosine scheduler")
    print(f" 10. Batch size {BATCH_SIZE}")
    print(f"{'='*70}\n")


    for epoch in range(1, EPOCHS + 1):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch}/{EPOCHS}")
        print(f"{'='*70}")


        train_loss, train_dice = train_one_epoch_enhanced(model, train_loader, optimizer, criterion, scaler, epoch)
        val_loss, val_metrics = validate_with_tta(model, val_loader, criterion, epoch)
        current_lr = scheduler.step()


        print(f"\nTRAIN - Loss: {train_loss:.4f} | Dice: {train_dice:.4f}")
        print(f"VAL   - Loss: {val_loss:.4f} | Dice: {val_metrics['dice']:.4f} | IoU: {val_metrics['iou']:.4f} | F1: {val_metrics['f1']:.4f}")
        print(f"LR: {current_lr:.2e}")


        if val_metrics['dice'] > best_val_dice:
            best_val_dice = val_metrics['dice']
            epochs_no_improve = 0
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'val_metrics': val_metrics}, BEST_MODEL_PATH)
            print(f"✅ Best model saved! Val Dice: {val_metrics['dice']:.4f}")
        else:
            epochs_no_improve += 1
            print(f"⏳ No improvement for {epochs_no_improve} epochs")


        if epochs_no_improve >= PATIENCE_ES:
            print(f"⏸ Early stopping at epoch {epoch}")
            break


    print(f"\n{'='*70}")
    print(f"🎯 Best Val Dice (TTA): {best_val_dice:.4f}")
    print(f"{'='*70}")


    if os.path.exists(BEST_MODEL_PATH):
        # weights_only=False: PyTorch 2.6+ otherwise refuses to load this checkpoint
        ckpt = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print("✓ Loaded best model")


    test_loss, test_metrics = evaluate_test_with_metrics(model, test_loader, criterion)


    print(f"\n{'='*70}")
    print(f"{'FINAL TEST RESULTS':^70}")
    print(f"{'='*70}")
    print(f"Loss:        {test_loss:.4f}")
    print(f"Dice:        {test_metrics['dice']:.4f}")
    print(f"IoU:         {test_metrics['iou']:.4f}")
    print(f"F1-score:    {test_metrics['f1']:.4f}")
    print(f"Precision:   {test_metrics['precision']:.4f}")
    print(f"Recall:      {test_metrics['recall']:.4f}")
    print(f"Specificity: {test_metrics['specificity']:.4f}")
    print(f"Accuracy:    {test_metrics['accuracy']:.4f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()