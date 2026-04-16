import os
import csv
import math
import time
import random
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import f1_score
import timm

# ============================================================
# CONFIGURACION GENERAL
# ============================================================
ROOT_DIR = "dataset_split"
IMAGE_SIZE = 224
NUM_CLASSES = 5         # clasificacion: 5 enfermedades/estado sano
SEG_CLASSES = 3         # segmentacion: fondo, hoja, lesion
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
SEED = 42

# Subconjuntos para random search (ajustables segun GPU)
TRAIN_SUBSET_SIZE = 3000
VAL_SUBSET_SIZE = 800

# Random search
NUM_CONFIGS_PER_ARCH = 20
SEARCH_EPOCHS = 10
SEARCH_PATIENCE = 3

# Batch size a probar
BATCH_SIZE_OPTIONS = [8, 16]

# Learning rate a probar
LR_OPTIONS = [1e-4, 5e-5, 1e-5]

# Weight decay a probar
WEIGHT_DECAY_OPTIONS = [1e-4, 1e-5]

# Combinaciones de pesos multitarea
LAMBDA_OPTIONS = [
    (1.0, 1.0),
    (0.5, 1.5),
    (0.7, 1.3),
    (0.3, 1.7),
    (0.8, 1.2),
]

# Arquitecturas timm
ARCHITECTURES = {
    "vit": "vit_base_patch16_224",
    "deit": "deit_base_patch16_224",
    "swin": "swin_base_patch4_window7_224",
    "pvtv2": "pvt_v2_b2",
}

RESULTS_DIR = "random_search_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET
# ============================================================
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
                    if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTENSIONS:
                        continue

                    base_name = img_path.stem
                    if base_name not in mask_files:
                        continue

                    self.samples.append({
                        "img_path": str(img_path),
                        "mask_path": str(mask_files[base_name]),
                        "cls_label": self.class_to_idx[cls_name],
                        "has_class_label": True,
                        "source": "principal",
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
                    if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTENSIONS:
                        continue

                    base_name = img_path.stem
                    if base_name not in mask_files:
                        continue

                    self.samples.append({
                        "img_path": str(img_path),
                        "mask_path": str(mask_files[base_name]),
                        "cls_label": -1,
                        "has_class_label": False,
                        "source": "complementario",
                    })

        if len(self.samples) == 0:
            raise ValueError(f"No se encontraron muestras en {split_dir}")

    def __len__(self):
        return len(self.samples)

    def rgb_mask_to_class_mask(self, mask_rgb):
        black = np.array([0, 0, 0], dtype=np.float32)
        green = np.array([0, 255, 0], dtype=np.float32)
        red = np.array([255, 0, 0], dtype=np.float32)

        h, w, _ = mask_rgb.shape
        flat = mask_rgb.reshape(-1, 3).astype(np.float32)

        d_black = np.linalg.norm(flat - black, axis=1)
        d_green = np.linalg.norm(flat - green, axis=1)
        d_red = np.linalg.norm(flat - red, axis=1)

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
            "source": sample["source"],
        }


# ============================================================
# UTILIDADES DE SUBSETS Y METRICAS
# ============================================================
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
    print(f"\nDistribucion de clases en {name}:")
    print(Counter(labels))
    print(f"Muestras sin etiqueta de clasificacion: {no_cls}")


def compute_classification_metrics(all_preds, all_targets):
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    accuracy = float((all_preds == all_targets).mean())
    f1 = float(f1_score(all_targets, all_preds, average="macro"))
    return accuracy, f1


def compute_segmentation_metrics(seg_logits, seg_targets, num_classes=3, eps=1e-6):
    seg_preds = torch.argmax(seg_logits, dim=1)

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

    return float(np.mean(ious)), float(np.mean(dices))


# ============================================================
# MODELO MULTITAREA GENERICO
# ============================================================
class MultiTaskTimmModel(nn.Module):
    def __init__(self, timm_name, num_classes=5, seg_classes=3):
        super().__init__()
        self.timm_name = timm_name

        self.backbone = timm.create_model(
            timm_name,
            pretrained=True,
            num_classes=0,
            features_only=False,
        )

        self.embed_dim = self.backbone.num_features
        self.classifier = nn.Linear(self.embed_dim, num_classes)
        self.seg_head = nn.Sequential(
            nn.Conv2d(self.embed_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, seg_classes, kernel_size=1),
        )

    def forward(self, x):
        features = self.backbone.forward_features(x)

        # Caso 1: modelos tipo ViT/DeiT/PVTv2 que retornan [B, N, C]
        if features.dim() == 3:
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]
            cls_logits = self.classifier(cls_token)

            b, n, c = patch_tokens.shape
            spatial_size = int(math.sqrt(n))
            if spatial_size * spatial_size != n:
                raise ValueError(
                    f"No se pudo reconstruir mapa espacial para {self.timm_name}. Tokens: {n}"
                )
            patch_map = patch_tokens.transpose(1, 2).reshape(b, c, spatial_size, spatial_size)
            seg_logits = self.seg_head(patch_map)
            seg_logits = F.interpolate(seg_logits, size=(224, 224), mode="bilinear", align_corners=False)
            return cls_logits, seg_logits

        # Caso 2: modelos jerarquicos que pueden retornar [B, H, W, C] o [B, C, H, W]
        if features.dim() == 4:
            # Si viene en formato NHWC -> pasar a NCHW
            if features.shape[-1] == self.embed_dim:
                fmap = features.permute(0, 3, 1, 2)
            else:
                fmap = features

            pooled = F.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1)
            cls_logits = self.classifier(pooled)
            seg_logits = self.seg_head(fmap)
            seg_logits = F.interpolate(seg_logits, size=(224, 224), mode="bilinear", align_corners=False)
            return cls_logits, seg_logits

        raise ValueError(f"Formato de salida no soportado para {self.timm_name}: {features.shape}")


# ============================================================
# LOSS MULTITAREA
# ============================================================
def dice_loss_multiclass(logits, targets, num_classes=3, eps=1e-6):
    probs = torch.softmax(logits, dim=1)
    targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

    intersection = torch.sum(probs * targets_one_hot, dim=(0, 2, 3))
    union = torch.sum(probs + targets_one_hot, dim=(0, 2, 3))

    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


def multitask_loss(cls_logits, cls_targets, has_class_label, seg_logits, seg_targets,
                   lambda_cls=1.0, lambda_seg=1.0):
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


# ============================================================
# ENTRENAMIENTO Y VALIDACION
# ============================================================
def train_one_epoch(model, loader, optimizer, device, lambda_cls, lambda_seg):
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
            cls_logits, cls_labels, has_class_label, seg_logits, masks,
            lambda_cls=lambda_cls, lambda_seg=lambda_seg,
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
        total_seg_sum / num_batches,
    )


@torch.no_grad()
def validate_one_epoch(model, loader, device, lambda_cls, lambda_seg):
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
            cls_logits, cls_labels, has_class_label, seg_logits, masks,
            lambda_cls=lambda_cls, lambda_seg=lambda_seg,
        )

        total_loss_sum += total_loss.item()
        total_cls_sum += loss_cls.item()
        total_seg_sum += loss_seg.item()

        valid_cls = has_class_label == True
        if valid_cls.sum() > 0:
            cls_preds = torch.argmax(cls_logits[valid_cls], dim=1)
            cls_targets = cls_labels[valid_cls]
            cls_preds_all.extend(cls_preds.cpu().numpy().tolist())
            cls_targets_all.extend(cls_targets.cpu().numpy().tolist())

        batch_iou, batch_dice = compute_segmentation_metrics(seg_logits, masks, num_classes=3)
        total_iou_sum += batch_iou
        total_dice_sum += batch_dice
        num_batches += 1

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


# ============================================================
# RANDOM SEARCH
# ============================================================
def build_random_configurations(num_configs, seed=42):
    rng = random.Random(seed)
    configs = []
    seen = set()

    while len(configs) < num_configs:
        lr = rng.choice(LR_OPTIONS)
        lambda_cls, lambda_seg = rng.choice(LAMBDA_OPTIONS)
        batch_size = rng.choice(BATCH_SIZE_OPTIONS)
        weight_decay = rng.choice(WEIGHT_DECAY_OPTIONS)

        key = (lr, lambda_cls, lambda_seg, batch_size, weight_decay)
        if key in seen:
            continue
        seen.add(key)

        configs.append({
            "learning_rate": lr,
            "lambda_cls": lambda_cls,
            "lambda_seg": lambda_seg,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
        })

    return configs


def run_search_for_architecture(arch_key, timm_name, train_dataset, val_dataset):
    print("\n" + "=" * 80)
    print(f"INICIANDO RANDOM SEARCH PARA: {arch_key} ({timm_name})")
    print("=" * 80)

    arch_dir = os.path.join(RESULTS_DIR, arch_key)
    os.makedirs(arch_dir, exist_ok=True)
    csv_path = os.path.join(arch_dir, f"results_{arch_key}.csv")

    configs = build_random_configurations(NUM_CONFIGS_PER_ARCH, seed=SEED + hash(arch_key) % 1000)

    # subsets representativos fijos por arquitectura para mantener comparabilidad interna
    train_subset = random_subset(train_dataset, min(TRAIN_SUBSET_SIZE, len(train_dataset)), seed=SEED)
    val_subset = random_subset(val_dataset, min(VAL_SUBSET_SIZE, len(val_dataset)), seed=SEED)

    print_subset_distribution(train_subset, f"train_subset_{arch_key}")
    print_subset_distribution(val_subset, f"val_subset_{arch_key}")

    fieldnames = [
        "architecture",
        "experiment_id",
        "learning_rate",
        "lambda_cls",
        "lambda_seg",
        "batch_size",
        "weight_decay",
        "epochs_ran",
        "best_epoch",
        "best_val_total_loss",
        "best_val_cls_loss",
        "best_val_seg_loss",
        "best_val_accuracy",
        "best_val_f1",
        "best_val_iou",
        "best_val_dice",
        "stopped_early",
        "runtime_seconds",
        "model_path",
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for exp_id, config in enumerate(configs, start=1):
            try:
                print("\n" + "-" * 80)
                print(f"Arquitectura: {arch_key} | Experimento {exp_id}/{NUM_CONFIGS_PER_ARCH}")
                print(f"Configuracion: {config}")
                print("-" * 80)

                batch_size = config["batch_size"]
                train_loader = DataLoader(
                    train_subset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=4,
                    pin_memory=torch.cuda.is_available()
                )
                val_loader = DataLoader(
                    val_subset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=4,
                    pin_memory=torch.cuda.is_available()
                )

                model = MultiTaskTimmModel(
                    timm_name,
                    num_classes=NUM_CLASSES,
                    seg_classes=SEG_CLASSES
                ).to(DEVICE)

                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=config["learning_rate"],
                    weight_decay=config["weight_decay"],
                )

                best_val_loss = float("inf")
                best_epoch = 0
                counter = 0
                stopped_early = False
                start_time = time.time()

                best_metrics = {
                    "val_total_loss": None,
                    "val_cls_loss": None,
                    "val_seg_loss": None,
                    "val_accuracy": None,
                    "val_f1": None,
                    "val_iou": None,
                    "val_dice": None,
                }

                model_path = os.path.join(arch_dir, f"{arch_key}_exp_{exp_id:02d}.pth")

                for epoch in range(1, SEARCH_EPOCHS + 1):
                    train_total, train_cls, train_seg = train_one_epoch(
                        model, train_loader, optimizer, DEVICE,
                        lambda_cls=config["lambda_cls"],
                        lambda_seg=config["lambda_seg"],
                    )

                    val_metrics = validate_one_epoch(
                        model, val_loader, DEVICE,
                        lambda_cls=config["lambda_cls"],
                        lambda_seg=config["lambda_seg"],
                    )

                    val_total = val_metrics["val_total_loss"]

                    print(
                        f"Epoch {epoch}/{SEARCH_EPOCHS} | "
                        f"Train loss: {train_total:.4f} | "
                        f"Val loss: {val_total:.4f} | "
                        f"Acc: {val_metrics['val_accuracy']:.4f} | "
                        f"F1: {val_metrics['val_f1']:.4f} | "
                        f"IoU: {val_metrics['val_iou']:.4f} | "
                        f"Dice: {val_metrics['val_dice']:.4f}"
                    )

                    if val_total < best_val_loss:
                        best_val_loss = val_total
                        best_epoch = epoch
                        counter = 0
                        best_metrics = val_metrics.copy()
                        torch.save(model.state_dict(), model_path)
                    else:
                        counter += 1
                        print(f"Early stopping counter: {counter}/{SEARCH_PATIENCE}")

                    if counter >= SEARCH_PATIENCE:
                        stopped_early = True
                        print("Early stopping activado")
                        break

                runtime_seconds = time.time() - start_time

                row = {
                    "architecture": arch_key,
                    "experiment_id": exp_id,
                    "learning_rate": config["learning_rate"],
                    "lambda_cls": config["lambda_cls"],
                    "lambda_seg": config["lambda_seg"],
                    "batch_size": config["batch_size"],
                    "weight_decay": config["weight_decay"],
                    "epochs_ran": best_epoch if stopped_early else epoch,
                    "best_epoch": best_epoch,
                    "best_val_total_loss": best_metrics["val_total_loss"],
                    "best_val_cls_loss": best_metrics["val_cls_loss"],
                    "best_val_seg_loss": best_metrics["val_seg_loss"],
                    "best_val_accuracy": best_metrics["val_accuracy"],
                    "best_val_f1": best_metrics["val_f1"],
                    "best_val_iou": best_metrics["val_iou"],
                    "best_val_dice": best_metrics["val_dice"],
                    "stopped_early": stopped_early,
                    "runtime_seconds": round(runtime_seconds, 2),
                    "model_path": model_path,
                }
                writer.writerow(row)
                f.flush()

                del model
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"ERROR en {arch_key} experimento {exp_id}: {e}")

                row = {
                    "architecture": arch_key,
                    "experiment_id": exp_id,
                    "learning_rate": config["learning_rate"],
                    "lambda_cls": config["lambda_cls"],
                    "lambda_seg": config["lambda_seg"],
                    "batch_size": config["batch_size"],
                    "weight_decay": config["weight_decay"],
                    "epochs_ran": 0,
                    "best_epoch": 0,
                    "best_val_total_loss": "",
                    "best_val_cls_loss": "",
                    "best_val_seg_loss": "",
                    "best_val_accuracy": "",
                    "best_val_f1": "",
                    "best_val_iou": "",
                    "best_val_dice": "",
                    "stopped_early": "",
                    "runtime_seconds": "",
                    "model_path": f"ERROR: {str(e)}",
                }
                writer.writerow(row)
                f.flush()
    print(f"\nResultados guardados en: {csv_path}")
    summarize_architecture_results(csv_path)


def summarize_architecture_results(csv_path):
    rows = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    rows_sorted = sorted(rows, key=lambda r: float(r["best_val_total_loss"]))
    print("\nTop 3 configuraciones por menor val_total_loss:")
    for row in rows_sorted[:3]:
        print(
            f"Exp {row['experiment_id']} | loss={float(row['best_val_total_loss']):.4f} | "
            f"acc={float(row['best_val_accuracy']):.4f} | "
            f"f1={float(row['best_val_f1']):.4f} | "
            f"iou={float(row['best_val_iou']):.4f} | "
            f"dice={float(row['best_val_dice']):.4f} | "
            f"lr={row['learning_rate']} | lambdas=({row['lambda_cls']}, {row['lambda_seg']}) | "
            f"bs={row['batch_size']} | wd={row['weight_decay']}"
        )


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    set_seed(SEED)
    print(f"Dispositivo: {DEVICE}")

    train_dataset = CoffeeLeafMultiTaskDataset(root_dir=ROOT_DIR, split="train", image_size=IMAGE_SIZE)
    val_dataset = CoffeeLeafMultiTaskDataset(root_dir=ROOT_DIR, split="val", image_size=IMAGE_SIZE)

    print(f"Train size total: {len(train_dataset)}")
    print(f"Val size total: {len(val_dataset)}")
    print(f"Class mapping: {train_dataset.class_to_idx}")

    for arch_key, timm_name in ARCHITECTURES.items():
        run_search_for_architecture(arch_key, timm_name, train_dataset, val_dataset)

    print("\nProceso finalizado. Revisa la carpeta random_search_results.")
