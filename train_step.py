from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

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

        if features.dim() != 3:
            raise ValueError(f"Se esperaba salida [B, N, C], pero se obtuvo {features.shape}")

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


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", device)

    train_dataset = CoffeeLeafMultiTaskDataset(root_dir="dataset_split", split="train", image_size=224)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)

    model = MultiTaskViT(num_classes=5, seg_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    batch = next(iter(train_loader))

    images = batch["image"].to(device)
    masks = batch["mask"].to(device)
    cls_labels = batch["cls_label"].to(device)
    has_class_label = batch["has_class_label"].to(device)

    model.train()
    optimizer.zero_grad()

    cls_logits, seg_logits = model(images)

    total_loss, loss_cls, loss_seg = multitask_loss(
        cls_logits, cls_labels, has_class_label, seg_logits, masks,
        lambda_cls=1.0, lambda_seg=1.0
    )

    print("Shape clasificación:", cls_logits.shape)
    print("Shape segmentación:", seg_logits.shape)
    print("Loss clasificación:", loss_cls.item())
    print("Loss segmentación:", loss_seg.item())
    print("Loss total:", total_loss.item())

    total_loss.backward()
    optimizer.step()

    print("Backward y optimizer.step() ejecutados correctamente.")