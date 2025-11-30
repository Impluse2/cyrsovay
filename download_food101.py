import kagglehub
import os

# Download latest version
print("Скачивание датасета Food-101...")
path = kagglehub.dataset_download("dansbecker/food-101")
print("Path to dataset files:", path)

# Создаем симлинк или копируем данные в нужную папку
import shutil

# Копируем датасет в папку проекта
target_dir = "food-101"
if os.path.exists(target_dir):
    shutil.rmtree(target_dir)
shutil.copytree(os.path.join(path, "food-101"), target_dir)
print(f"Датасет скопирован в {target_dir}")