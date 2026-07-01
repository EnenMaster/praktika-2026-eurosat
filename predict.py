from pathlib import Path
import sys

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


MODEL_NAME = "efficientnet_b0"
MODEL_PATH = "models/efficientnet_b0_best.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(num_classes):
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def get_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def predict(image_path):
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    classes = checkpoint["classes"]
    image_size = checkpoint["image_size"]

    model = build_model(len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    transform = get_transform(image_size)
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    top_probs, top_indices = torch.topk(probabilities, 3)

    print("=" * 50)
    print("Файл:", image_path)
    print("Модель:", MODEL_NAME)
    print("Предсказанный класс:", classes[top_indices[0].item()])
    print(f"Вероятность: {top_probs[0].item() * 100:.2f}%")
    print("-" * 50)
    print("Top-3:")

    for prob, idx in zip(top_probs, top_indices):
        print(f"{classes[idx.item()]}: {prob.item() * 100:.2f}%")

    print("=" * 50)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование:")
        print("python predict.py путь_к_изображению")
        sys.exit(1)

    image_path = Path(sys.argv[1])

    if not image_path.exists():
        print("Ошибка: файл не найден:", image_path)
        sys.exit(1)

    predict(image_path)