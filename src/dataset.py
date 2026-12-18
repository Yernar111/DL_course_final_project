import torch
from torchvision import datasets
from torchvision.transforms import v2
from torch.utils import data

from config import TRAIN_DIR, VAL_DIR, TEST_DIR, IMAGE_SIZE

def get_dataloaders(baseline=True, batch_size=64, is_train=True, augmentation=False):
    if (baseline):
        mean1 = [0.5, 0.5, 0.5]
        std1 = [0.5, 0.5, 0.5]
    else:
        mean1 = [0.485, 0.456, 0.406]
        std1 = [0.229, 0.224, 0.225]

    transform = v2.Compose([
        v2.Resize((IMAGE_SIZE,IMAGE_SIZE)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean1, std=std1)
    ])
    if (augmentation):
        transform1 = v2.Compose([
            v2.ToImage(),
            v2.RandomResizedCrop(size=(IMAGE_SIZE, IMAGE_SIZE), scale=(0.65, 1.0)),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=15),

            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean1, std=std1),
        ])
    else:
        transform1 = transform

    if is_train:
        train_dataset = datasets.ImageFolder(
            root=TRAIN_DIR,
            transform=transform1
        )
        val_dataset = datasets.ImageFolder(
            root=VAL_DIR,
            transform=transform
        )
        train_loader = data.DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )
        val_loader = data.DataLoader(
            dataset=val_dataset,
            batch_size=batch_size,
            shuffle=False,
        )
        return train_loader, val_loader
    else:
        test_dataset = datasets.ImageFolder(
            root=TEST_DIR,
            transform=transform
        )
        test_loader = data.DataLoader(
            dataset=test_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        return test_loader