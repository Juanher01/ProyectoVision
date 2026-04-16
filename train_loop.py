from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from collections import Counter
import random
import timm
from sklearn.metrics import f1_score

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg"}

class CoffeeLeafMultiTaskDataset(Dataset):
    def __init__(self, root_dir, split="train", image_size=224):
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size

        self.samples = []
        self.class_to_idx = {}

        split_dir = self.root_dir / split

        principal_dir = split_dir / "principal"
        if principal_dir.exists():
            class_names = sorted([d.name for d in principal_dir.iterdir() if d.is_dir()])
            self.class_to_idx = {cls_name: i for i, cls_name in enumerate(class_names)}

            for cls_name in class_names:
                class_dir = principal_dir / cls_name
                image_dir = class_dir / "images"
                mask_dir = class_dir / "masks"

                if not image_dir.exists() or not mask_dir.exists():
                    continue

                mask_files = {
                    mask_path.stem: mask_path
                    for mask_path in mask_dir.iterdir()
                    if mask_path.is_file() and mask_path.suffix.lower() in VALID_EXTENSIONS
                }

                for img_path in sorted(image_dir.iterdir()):
                    if not img_path.is_file():
                        continue
                    if img_path.suffix.lower() not in VALID_EXTENSIONS:
                        continue

                    base_name = img_path.stem
                    if base_name not in mask_files:
                        continue

                    self.samples.append({
                        "img_path": str(img_path),
                        "mask_path": str(mask_files[base_name]),
                        "cls_label": self.class_to_idx[cls_name],
                        "has_class_label": True,
                        "source": "principal"
                    })

        if split == "train":
            comp_dir = split_dir / "complementario"
            image_dir = comp_dir / "images"
            mask_dir = comp_dir / "masks"

            if image_dir.exists() and mask_dir.exists():
                mask_files = {
                    mask_path.stem: mask_path
                    for mask_path in mask_dir.iterdir()
                    if mask_path.is_file() and mask_path.suffix.lower() in VALID_EXTENSIONS
                }

                for img_path in sorted(image_dir.iterdir()):
                    if not img_path.is_file():
                        continue
                    if img_path.suffix.lower() not in VALID_EXTENSIONS:
                        continue

                    base_name = img_path.stem
                    if base_name not in mask_files:
                        continue

                    self.samples.append({
                        "img_path": str(img_path),
                        "mask_path": str(mask_files[base_name]),
                        "cls_label": -1,
                        "has_class_label": False,
                        "source": "complementario"
                    })

        if len(self.samples) == 0:
            raise ValueError(f"No se encontraron muestras en {split_dir}")

    def __len__(self):
        return len(self.samples)

    def rgb_mask_to_class_mask(self, mask_rgb):
        black = np.array([0, 0, 0], dtype=np.float32)
        green = np.array([0, 255, 0], dtype=np.float32)
        red   = np.array([255, 0, 0], dtype=np.float32)

        h, w, _ = mask_rgb.shape
        flat = mask_rgb.reshape(-1, 3).astype(np.float32)

        d_black = np.linalg.norm(flat - black, axis=1)
        d_green = np.linalg.norm(flat - green, axis=1)
        d_red   = np.linalg.norm(flat - red, axis=1)

        distances = np.stack([d_black, d_green, d_red], axis=1)
        class_ids = np.argmin(distances, axis=1)

        return class_ids.reshape(h, w).astype(np.uint8)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image = cv2.imread(sample["img_path"], cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        mask = cv2.imread(sample["mask_path"], cv2.IMREAD_COLOR)
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        mask = self.rgb_mask_to_class_mask(mask)

        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
        mask = torch.tensor(mask, dtype=torch.long)

        cls_label = torch.tensor(sample["cls_label"], dtype=torch.long)
        has_class_label = torch.tensor(sample["has_class_label"], dtype=torch.bool)

        return {
            "image": image,
            "mask": mask,
            "cls_label": cls_label,
            "has_class_label": has_class_label,
            "source": sample["source"]
        }


class MultiTaskViT(nn.Module):
    def __init__(self, num_classes=5, seg_classes=3):
        super().__init__()

        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=True,
            num_classes=0
        )

        embed_dim = self.backbone.num_features

        self.classifier = nn.Linear(embed_dim, num_classes)

        self.seg_head = nn.Sequential(
            nn.Conv2d(embed_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, seg_classes, kernel_size=1)
        )

    def forward(self, x):
        features = self.backbone.forward_features(x)

        cls_token = features[:, 0]
        patch_tokens = features[:, 1:]

        cls_logits = self.classifier(cls_token)

        b, n, c = patch_tokens.shape
        spatial_size = int(n ** 0.5)
        patch_map = patch_tokens.transpose(1, 2).reshape(b, c, spatial_size, spatial_size)

        seg_logits = self.seg_head(patch_map)
        seg_logits = F.interpolate(
            seg_logits,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        return cls_logits, seg_logits


def dice_loss_multiclass(logits, targets, num_classes=3, eps=1e-6):
    probs = torch.softmax(logits, dim=1)
    targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

    intersection = torch.sum(probs * targets_one_hot, dim=(0, 2, 3))
    union = torch.sum(probs + targets_one_hot, dim=(0, 2, 3))

    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


def multitask_loss(cls_logits, cls_targets, has_class_label, seg_logits, seg_targets,
                   lambda_cls=0.5, lambda_seg=1.5):
    seg_ce = F.cross_entropy(seg_logits, seg_targets)
    seg_dice = dice_loss_multiclass(seg_logits, seg_targets, num_classes=3)
    loss_seg = seg_ce + seg_dice

    valid_cls = has_class_label == True

    if valid_cls.sum() > 0:
        loss_cls = F.cross_entropy(cls_logits[valid_cls], cls_targets[valid_cls])
    else:
        loss_cls = torch.tensor(0.0, device=seg_logits.device)

    total_loss = lambda_cls * loss_cls + lambda_seg * loss_seg
    return total_loss, loss_cls, loss_seg


def compute_classification_metrics(all_preds, all_targets):
    """
    all_preds y all_targets: listas o arrays de enteros
    """
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    accuracy = (all_preds == all_targets).mean()
    f1 = f1_score(all_targets, all_preds, average="macro")

    return accuracy, f1


def compute_segmentation_metrics(seg_logits, seg_targets, num_classes=3, eps=1e-6):
    """
    Calcula IoU y Dice macro por batch.
    seg_logits: [B, C, H, W]
    seg_targets: [B, H, W]
    """
    seg_preds = torch.argmax(seg_logits, dim=1)  # [B, H, W]

    ious = []
    dices = []

    for cls in range(num_classes):
        pred_cls = (seg_preds == cls).float()
        target_cls = (seg_targets == cls).float()

        intersection = (pred_cls * target_cls).sum(dim=(1, 2))
        union = pred_cls.sum(dim=(1, 2)) + target_cls.sum(dim=(1, 2)) - intersection

        iou = (intersection + eps) / (union + eps)
        dice = (2 * intersection + eps) / (
            pred_cls.sum(dim=(1, 2)) + target_cls.sum(dim=(1, 2)) + eps
        )

        ious.append(iou.mean().item())
        dices.append(dice.mean().item())

    mean_iou = float(np.mean(ious))
    mean_dice = float(np.mean(dices))

    return mean_iou, mean_dice

def train_one_epoch(model, loader, optimizer, device):
    model.train()

    total_loss_sum = 0.0
    total_cls_sum = 0.0
    total_seg_sum = 0.0
    num_batches = 0

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        cls_labels = batch["cls_label"].to(device)
        has_class_label = batch["has_class_label"].to(device)

        optimizer.zero_grad()

        cls_logits, seg_logits = model(images)

        total_loss, loss_cls, loss_seg = multitask_loss(
            cls_logits, cls_labels, has_class_label, seg_logits, masks
        )

        total_loss.backward()
        optimizer.step()

        total_loss_sum += total_loss.item()
        total_cls_sum += loss_cls.item()
        total_seg_sum += loss_seg.item()
        num_batches += 1

    return (
        total_loss_sum / num_batches,
        total_cls_sum / num_batches,
        total_seg_sum / num_batches
    )

@torch.no_grad()
def validate_one_epoch(model, loader, device):
    model.eval()

    total_loss_sum = 0.0
    total_cls_sum = 0.0
    total_seg_sum = 0.0
    total_iou_sum = 0.0
    total_dice_sum = 0.0
    num_batches = 0

    cls_preds_all = []
    cls_targets_all = []

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        cls_labels = batch["cls_label"].to(device)
        has_class_label = batch["has_class_label"].to(device)

        cls_logits, seg_logits = model(images)

        total_loss, loss_cls, loss_seg = multitask_loss(
            cls_logits, cls_labels, has_class_label, seg_logits, masks
        )

        total_loss_sum += total_loss.item()
        total_cls_sum += loss_cls.item()
        total_seg_sum += loss_seg.item()

        # métricas de clasificación
        valid_cls = has_class_label == True
        if valid_cls.sum() > 0:
            cls_preds = torch.argmax(cls_logits[valid_cls], dim=1)
            cls_targets = cls_labels[valid_cls]

            cls_preds_all.extend(cls_preds.cpu().numpy().tolist())
            cls_targets_all.extend(cls_targets.cpu().numpy().tolist())

        # métricas de segmentación
        batch_iou, batch_dice = compute_segmentation_metrics(seg_logits, masks, num_classes=3)
        total_iou_sum += batch_iou
        total_dice_sum += batch_dice

        num_batches += 1

    # métricas finales de clasificación
    if len(cls_preds_all) > 0:
        accuracy, f1 = compute_classification_metrics(cls_preds_all, cls_targets_all)
    else:
        accuracy, f1 = 0.0, 0.0

    return {
        "val_total_loss": total_loss_sum / num_batches,
        "val_cls_loss": total_cls_sum / num_batches,
        "val_seg_loss": total_seg_sum / num_batches,
        "val_accuracy": accuracy,
        "val_f1": f1,
        "val_iou": total_iou_sum / num_batches,
        "val_dice": total_dice_sum / num_batches,
    }

def random_subset(dataset, n, seed=42):
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    return Subset(dataset, indices[:n])


def print_subset_distribution(subset, name="subset"):
    labels = []
    no_cls = 0

    for i in range(len(subset)):
        sample = subset[i]
        if sample["has_class_label"]:
            labels.append(int(sample["cls_label"]))
        else:
            no_cls += 1

    print(f"\nDistribución de clases en {name}:")
    print(Counter(labels))
    print(f"Muestras sin etiqueta de clasificación: {no_cls}")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", device)

    train_dataset = CoffeeLeafMultiTaskDataset(root_dir="dataset_split", split="train", image_size=224)
    val_dataset = CoffeeLeafMultiTaskDataset(root_dir="dataset_split", split="val", image_size=224)

    train_subset = random_subset(train_dataset, 256, seed=42)
    val_subset = random_subset(val_dataset, 128, seed=42)

    print_subset_distribution(train_subset, "train_subset")
    print_subset_distribution(val_subset, "val_subset")

    train_loader = DataLoader(train_subset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=4, shuffle=False, num_workers=0)

    train_loader = DataLoader(train_subset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=4, shuffle=False, num_workers=0)

    model = MultiTaskViT(num_classes=5, seg_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    num_epochs = 10
    best_val_loss = float("inf")
    patience = 3
    counter = 0

    for epoch in range(num_epochs):
        train_total, train_cls, train_seg = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = validate_one_epoch(model, val_loader, device)
        val_total = val_metrics["val_total_loss"]
        val_cls = val_metrics["val_cls_loss"]
        val_seg = val_metrics["val_seg_loss"]

        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train total loss: {train_total:.4f}")
        print(f"Train cls loss:   {train_cls:.4f}")
        print(f"Train seg loss:   {train_seg:.4f}")
        print(f"Val total loss:   {val_total:.4f}")
        print(f"Val cls loss:     {val_cls:.4f}")
        print(f"Val seg loss:     {val_seg:.4f}")
        print(f"Val accuracy:     {val_metrics['val_accuracy']:.4f}")
        print(f"Val F1 macro:     {val_metrics['val_f1']:.4f}")
        print(f"Val IoU:          {val_metrics['val_iou']:.4f}")
        print(f"Val Dice:         {val_metrics['val_dice']:.4f}")

        if val_total < best_val_loss:
            best_val_loss = val_total
            torch.save(model.state_dict(), "best_model_vit_multitask.pth")
            print("Modelo guardado: best_model_vit_multitask.pth")
            counter = 0
        else:
            counter += 1
            print(f"Early stopping counter: {counter}/{patience}")

        if counter >= patience:
            print("Early stopping activado")
            break