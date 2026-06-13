import tkinter as tk
from tkinter import filedialog
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk

# Модель ожидает те же пиксели, что и при обучении: 0–255 float, без деления на 255.
# Препроцессинг (MobileNet/EfficientNet) уже внутри графа модели.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from inference_utils import spoiled_threshold_for_model

_MODEL = _HERE / "bread_edibility.keras"
model = tf.keras.models.load_model(str(_MODEL))
SPOILED_THRESHOLD = spoiled_threshold_for_model(_MODEL)

IMG_SIZE = 224

root = tk.Tk()
root.title("Bread AI")
root.geometry("400x500")

label = tk.Label(root, text="Загрузи фото хлеба", font=("Arial", 14))
label.pack(pady=10)

image_label = tk.Label(root)
image_label.pack()

result_label = tk.Label(root, text="", font=("Arial", 16))
result_label.pack(pady=20)


def load_image() -> None:
    file_path = filedialog.askopenfilename()
    if not file_path:
        return

    img = Image.open(file_path).convert("RGB")
    img = img.resize((250, 250))
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)
    image_label.image = img_tk

    # Как в bread/predict_bread.py: load_img → img_to_array (0–255), без /255
    x = tf.keras.utils.load_img(file_path, target_size=(IMG_SIZE, IMG_SIZE))
    x = tf.keras.utils.img_to_array(x)
    x = np.expand_dims(x, axis=0)

    # Обучение: label 1 = inedible (плесень), сигмоида ≈ P(несъедобно)
    prob_spoiled = float(model.predict(x, verbose=0)[0][0])
    is_spoiled = prob_spoiled >= SPOILED_THRESHOLD

    if is_spoiled:
        result = "Испорченный хлеб (плесень / не есть)"
        confidence = prob_spoiled
    else:
        result = "Нормальный хлеб"
        confidence = 1.0 - prob_spoiled

    result_label.config(
        text=(
            f"{result}\nУверенность: {confidence:.2f}\n"
            f"P(испорчен): {prob_spoiled:.2f}\n"
            f"Порог: {SPOILED_THRESHOLD:.2f}"
        )
    )


button = tk.Button(root, text="Выбрать фото", command=load_image)
button.pack(pady=10)

root.mainloop()
