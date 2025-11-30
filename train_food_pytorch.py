import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import json
import os
import pandas as pd
import numpy as np
from sklearn.utils import shuffle

# НАСТРОЙКИ ДЛЯ FOOD-101
data_dir = "food-101/food-101/images"
img_height = 128
img_width = 128
batch_size = 32
epochs = 10
num_classes = 5

# Классы Food-101
classes = [
    'apple_pie', 'baby_back_ribs', 'baklava', 'beef_carpaccio', 'beef_tartare',
    'beet_salad', 'beignets', 'bibimbap', 'bread_pudding', 'breakfast_burrito',
    'bruschetta', 'caesar_salad', 'cannoli', 'caprese_salad', 'carrot_cake',
    'ceviche', 'cheesecake', 'cheese_plate', 'chicken_curry', 'chicken_quesadilla',
    'chicken_wings', 'chocolate_cake', 'chocolate_mousse', 'churros', 'clam_chowder',
    'club_sandwich', 'crab_cakes', 'creme_brulee', 'croque_madame', 'cup_cakes',
    'deviled_eggs', 'donuts', 'dumplings', 'edamame', 'eggs_benedict', 'escargots',
    'falafel', 'filet_mignon', 'fish_and_chips', 'foie_gras', 'french_fries',
    'french_onion_soup', 'french_toast', 'fried_calamari', 'fried_rice', 'frozen_yogurt',
    'garlic_bread', 'gnocchi', 'greek_salad', 'grilled_cheese_sandwich', 'grilled_salmon',
    'guacamole', 'gyoza', 'hamburger', 'hot_and_sour_soup', 'hot_dog', 'huevos_rancheros',
    'hummus', 'ice_cream', 'lasagna', 'lobster_bisque', 'lobster_roll_sandwich',
    'macaroni_and_cheese', 'macarons', 'miso_soup', 'mussels', 'nachos', 'omelette',
    'onion_rings', 'oysters', 'pad_thai', 'paella', 'pancakes', 'panna_cotta',
    'peking_duck', 'pho', 'pizza', 'pork_chop', 'poutine', 'prime_rib',
    'pulled_pork_sandwich', 'ramen', 'ravioli', 'red_velvet_cake', 'risotto', 'samosa',
    'sashimi', 'scallops', 'seaweed_salad', 'shrimp_and_grits', 'spaghetti_bolognese',
    'spaghetti_carbonara', 'spring_rolls', 'steak', 'strawberry_shortcake', 'sushi',
    'tacos', 'takoyaki', 'tiramisu', 'tuna_tartare', 'waffles'
]

# Кастомный Dataset для Food-101
class Food101Dataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx]['path']
        label = self.dataframe.iloc[idx]['label_idx']

        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

# Функция для подготовки данных
def prepare_food101_data():
    """Подготовка данных Food-101"""

    def load_data_from_meta(meta_file):
        array = open(meta_file, 'r').read().splitlines()
        img_path = "food-101/food-101/images/"
        full_path = [img_path + img + ".jpg" for img in array]

        imgs = []
        for img in array:
            img_parts = img.split('/')
            imgs.append(img_parts)

        imgs = np.array(imgs)
        df = pd.DataFrame(imgs[:, 0], index=imgs[:, 1], columns=['label'])
        df['path'] = full_path
        df = shuffle(df)

        # Фильтруем только нужные 5 классов
        df = df[df['label'].isin(FOOD_CLASSES)]

        # Создаем mapping меток к индексам
        unique_labels = sorted(df['label'].unique())
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        df['label_idx'] = df['label'].apply(lambda x: label_to_idx[x])

        return df, label_to_idx

    # Загружаем train и test данные
    train_df, label_to_idx = load_data_from_meta('food-101/food-101/meta/train.txt')
    test_df, _ = load_data_from_meta('food-101/food-101/meta/test.txt')

    return train_df, test_df, label_to_idx

# Трансформации
transform = transforms.Compose([
    transforms.Resize((img_height, img_width)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("Подготовка данных Food-101...")
train_df, test_df, label_to_idx = prepare_food101_data()

# Создаем datasets
train_dataset = Food101Dataset(train_df, transform=transform)
test_dataset = Food101Dataset(test_df, transform=transform)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"Классов: {len(label_to_idx)}")
print("Классы:", list(label_to_idx.keys()))

# МОДЕЛЬ - ИСПРАВЛЕН РАЗМЕР ЛИНЕЙНОГО СЛОЯ
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 64, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),
    nn.Dropout(0.2),
    # ИСПРАВЛЕНИЕ: 64 * 16 * 16 вместо 64 * 22 * 22 для изображений 128x128
    nn.Linear(64 * 16 * 16, 128),
    nn.ReLU(),
    nn.Linear(128, len(label_to_idx))
)

# Компиляция
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Начало обучения...")

# ОБУЧЕНИЕ
train_losses = []
val_accuracies = []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Валидация
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    epoch_loss = running_loss / len(train_loader)

    train_losses.append(epoch_loss)
    val_accuracies.append(accuracy)

    print(f'Эпоха [{epoch + 1}/{epochs}], Потери: {epoch_loss:.4f}, Точность: {accuracy:.2f}%')

# СОХРАНЕНИЕ
torch.save(model.state_dict(), 'food_model_pytorch.pth')

# Сохраняем mapping классов
class_names = list(label_to_idx.keys())
with open('food_classes_pytorch.json', 'w', encoding='utf-8') as f:
    json.dump(class_names, f, ensure_ascii=False)

print("Модель и классы сохранены!")

# Визуализация
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses)
plt.title('Потери при обучении')
plt.xlabel('Эпоха')
plt.ylabel('Потери')

plt.subplot(1, 2, 2)
plt.plot(val_accuracies)
plt.title('Точность на валидации')
plt.xlabel('Эпоха')
plt.ylabel('Точность (%)')

plt.tight_layout()
plt.savefig('food_training_history.png')
plt.show()