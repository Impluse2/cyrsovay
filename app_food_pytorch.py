from fastapi import FastAPI, File, UploadFile, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
import io
import json

# Создаем необходимые папки
os.makedirs('static/uploads', exist_ok=True)

# НАСТРОЙКА FASTAPI
app = FastAPI(title="Распознавание еды (PyTorch)")

CALORIE_DB = {
    'apple_pie': 265, 'baby_back_ribs': 320, 'baklava': 430, 'beef_carpaccio': 180,
    'beef_tartare': 200, 'beet_salad': 80, 'beignets': 350, 'bibimbap': 280,
    'bread_pudding': 320, 'breakfast_burrito': 290, 'bruschetta': 220,
    'caesar_salad': 150, 'cannoli': 330, 'caprese_salad': 180, 'carrot_cake': 410,
    'ceviche': 120, 'cheesecake': 321, 'cheese_plate': 350, 'chicken_curry': 200,
    'chicken_quesadilla': 320, 'chicken_wings': 290, 'chocolate_cake': 370,
    'chocolate_mousse': 350, 'churros': 460, 'clam_chowder': 120, 'club_sandwich': 320,
    'crab_cakes': 280, 'creme_brulee': 330, 'croque_madame': 380, 'cup_cakes': 380,
    'deviled_eggs': 180, 'donuts': 430, 'dumplings': 220, 'edamame': 120,
    'eggs_benedict': 350, 'escargots': 180, 'falafel': 330, 'filet_mignon': 270,
    'fish_and_chips': 290, 'foie_gras': 460, 'french_fries': 312, 'french_onion_soup': 90,
    'french_toast': 250, 'fried_calamari': 280, 'fried_rice': 220, 'frozen_yogurt': 160,
    'garlic_bread': 350, 'gnocchi': 210, 'greek_salad': 130, 'grilled_cheese_sandwich': 370,
    'grilled_salmon': 210, 'guacamole': 160, 'gyoza': 240, 'hamburger': 295,
    'hot_and_sour_soup': 70, 'hot_dog': 290, 'huevos_rancheros': 190, 'hummus': 170,
    'ice_cream': 210, 'lasagna': 135, 'lobster_bisque': 120, 'lobster_roll_sandwich': 290,
    'macaroni_and_cheese': 310, 'macarons': 400, 'miso_soup': 35, 'mussels': 150,
    'nachos': 320, 'omelette': 150, 'onion_rings': 400, 'oysters': 80,
    'pad_thai': 250, 'paella': 180, 'pancakes': 230, 'panna_cotta': 300,
    'peking_duck': 340, 'pho': 80, 'pizza': 266, 'pork_chop': 250,
    'poutine': 350, 'prime_rib': 350, 'pulled_pork_sandwich': 320, 'ramen': 150,
    'ravioli': 190, 'red_velvet_cake': 370, 'risotto': 150, 'samosa': 260,
    'sashimi': 130, 'scallops': 110, 'seaweed_salad': 45, 'shrimp_and_grits': 180,
    'spaghetti_bolognese': 130, 'spaghetti_carbonara': 350, 'spring_rolls': 180,
    'steak': 270, 'strawberry_shortcake': 320, 'sushi': 150, 'tacos': 220,
    'takoyaki': 180, 'tiramisu': 340, 'tuna_tartare': 140, 'waffles': 290
}

# Настройка шаблонов и статических файлов
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# ОПРЕДЕЛЕНИЕ АРХИТЕКТУРЫ МОДЕЛИ - должна совпадать с обучением!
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
    # ИСПРАВЛЕНИЕ: правильный размер для 128x128 изображений
    nn.Linear(64 * 16 * 16, 128),
    nn.ReLU(),
    nn.Linear(128, 5)  # 5 классов
)

# ЗАГРУЗКА МОДЕЛИ
model_path = "food_model_pytorch.pth"  # Обратите внимание на правильное имя файла
classes_path = "food_classes_pytorch.json"

print(f"Проверка существования файлов:")
print(f"Модель: {model_path} - {os.path.exists(model_path)}")
print(f"Классы: {classes_path} - {os.path.exists(classes_path)}")

if os.path.exists(model_path) and os.path.exists(classes_path):
    try:
        # Загрузка классов
        with open(classes_path, 'r', encoding='utf-8') as f:
            classes = json.load(f)

        print(f"Загружены классы: {classes}")

        # Загружаем веса
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()

        print("PyTorch модель еды загружена успешно")
        print(f"Доступные классы: {classes}")
    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        model = None
        classes = []
else:
    print("PyTorch модель не найдена.")
    print(f"Ищем файлы: {model_path} и {classes_path}")
    model = None
    classes = []

# ТРАНСФОРМАЦИИ ДЛЯ ПРЕДОБРАБОТКИ - размер как при обучении (128x128)
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # ИСПРАВЛЕНИЕ: 128x128 как при обучении
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# МАРШРУТЫ FASTAPI
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("food_index.html", {
        "request": request,
        "classes": classes,
        "model_loaded": model is not None
    })


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    if model is None:
        return templates.TemplateResponse("food_result.html", {
            "request": request,
            "error": "Модель не загружена. Сначала обучите модель."
        })

    try:
        # ЧТЕНИЕ ИЗОБРАЖЕНИЯ
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')

        # СОХРАНЕНИЕ ДЛЯ ОТОБРАЖЕНИЯ
        uploads_dir = "static/uploads"
        os.makedirs(uploads_dir, exist_ok=True)
        img_path = f"{uploads_dir}/{file.filename}"
        img.save(img_path)

        # ПРЕДОБРАБОТКА ИЗОБРАЖЕНИЯ
        input_tensor = transform(img)
        input_batch = input_tensor.unsqueeze(0)

        # ПРЕДСКАЗАНИЕ
        with torch.no_grad():
            output = model(input_batch)

        # ОБРАБОТКА РЕЗУЛЬТАТОВ
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        confidence, predicted_class = torch.max(probabilities, 0)

        confidence = confidence.item()
        predicted_class = predicted_class.item()

        # Получаем все вероятности для отображения
        all_probs = probabilities.numpy()

        # Расчет калорий
        predicted_class_name = classes[predicted_class]
        calories_per_100g = CALORIE_DB.get(predicted_class_name, 250)
        estimated_weight = max(150, min(400, int(confidence * 300)))
        total_calories = int((calories_per_100g * estimated_weight) / 100)

        # ВОЗВРАТ РЕЗУЛЬТАТА
        return templates.TemplateResponse("food_result.html", {
            "request": request,
            "predicted_class": predicted_class,
            "class_name": classes[predicted_class],
            "confidence": round(confidence * 100, 2),
            "calories_per_100g": calories_per_100g,
            "estimated_weight": estimated_weight,
            "total_calories": total_calories,
            "image_url": f"/{img_path}",
            "all_predictions": [{"class": i, "name": name, "prob": round(prob * 100, 2)}
                                for i, (name, prob) in enumerate(zip(classes, all_probs))]
        })

    except Exception as e:
        # ОБРАБОТКА ОШИБОК
        return templates.TemplateResponse("food_result.html", {
            "request": request,
            "error": f"Ошибка обработки изображения: {str(e)}"
        })


# ЗАПУСК СЕРВЕРА
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=5000)