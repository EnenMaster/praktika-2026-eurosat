from datasets.dataset import get_dataloaders

train_loader, val_loader, test_loader, classes = get_dataloaders(
    data_dir="data",
    image_size=224,
    batch_size=32
)

print("Классы:", classes)
print("Количество классов:", len(classes))
print("Train batches:", len(train_loader))
print("Val batches:", len(val_loader))
print("Test batches:", len(test_loader))

images, labels = next(iter(train_loader))

print("Размер batch изображений:", images.shape)
print("Размер batch меток:", labels.shape)