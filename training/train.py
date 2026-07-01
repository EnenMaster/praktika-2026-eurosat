import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from tqdm import tqdm

from datasets.dataset import get_dataloaders


MODEL_NAME = "efficientnet_b0"
NUM_CLASSES = 10
EPOCHS = 5
BATCH_SIZE = 32
IMAGE_SIZE = 224
LR = 0.0001

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(model_name, num_classes):
    if model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model

    if model_name == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model

    if model_name == "vit_b_16":
        weights = models.ViT_B_16_Weights.DEFAULT
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model

    raise ValueError(f"Неизвестная модель: {model_name}")


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Train"):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Val"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


def main():
    print("Устройство:", DEVICE)

    train_loader, val_loader, test_loader, classes = get_dataloaders(
        data_dir="data",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE
    )

    print("Классы:", classes)

    model = build_model(MODEL_NAME, NUM_CLASSES).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0
    history = []

    start_time = time.time()

    for epoch in range(EPOCHS):
        print(f"\nЭпоха {epoch + 1}/{EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_acc = evaluate(
            model, val_loader, criterion
        )

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }

        history.append(epoch_result)

        print(
            f"Train loss: {train_loss:.4f}, "
            f"Train acc: {train_acc:.4f}, "
            f"Val loss: {val_loss:.4f}, "
            f"Val acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            Path("models").mkdir(exist_ok=True)

            torch.save(
                {
                    "model_name": MODEL_NAME,
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "image_size": IMAGE_SIZE,
                    "val_acc": best_val_acc,
                },
                f"models/{MODEL_NAME}_best.pth"
            )

            print("Лучшая модель сохранена.")

    total_time = time.time() - start_time

    Path("results").mkdir(exist_ok=True)

    result = {
        "model": MODEL_NAME,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "image_size": IMAGE_SIZE,
        "learning_rate": LR,
        "best_val_acc": best_val_acc,
        "training_time_seconds": total_time,
        "history": history,
    }

    with open(f"results/{MODEL_NAME}_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print("\nОбучение завершено.")
    print("Лучшее val accuracy:", best_val_acc)
    print("Результаты сохранены в results/")


if __name__ == "__main__":
    main()