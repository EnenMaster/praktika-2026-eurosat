from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_transforms(image_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transform, val_test_transform


def get_dataloaders(data_dir="data", image_size=224, batch_size=32):
    data_dir = Path(data_dir)

    train_transform, val_test_transform = get_transforms(image_size)

    train_dataset = datasets.ImageFolder(
        root=data_dir / "train",
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        root=data_dir / "val",
        transform=val_test_transform
    )

    test_dataset = datasets.ImageFolder(
        root=data_dir / "test",
        transform=val_test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader, train_dataset.classes