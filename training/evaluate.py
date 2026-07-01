import json
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from torchvision import models
import pandas as pd

from datasets.dataset import get_dataloaders


MODEL_NAME = "vit_b_16"
MODEL_PATH = f"models/{MODEL_NAME}_best.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(model_name, num_classes):
    if model_name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model

    if model_name == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model

    if model_name == "vit_b_16":
        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model

    raise ValueError(f"Неизвестная модель: {model_name}")


def main():
    _, _, test_loader, classes = get_dataloaders(
        data_dir="data",
        image_size=224,
        batch_size=32
    )

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    model = build_model(MODEL_NAME, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    metrics = {
        "model": MODEL_NAME,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }

    print(metrics)
    print(classification_report(y_true, y_pred, target_names=classes))

    Path("results").mkdir(exist_ok=True)

    with open(f"results/{MODEL_NAME}_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)

    cm = confusion_matrix(y_true, y_pred)
    df_cm = pd.DataFrame(cm, index=classes, columns=classes)
    df_cm.to_excel(f"results/{MODEL_NAME}_confusion_matrix.xlsx")

    print("Оценка завершена. Результаты сохранены в results/")


if __name__ == "__main__":
    main()