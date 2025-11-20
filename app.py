import os
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, request, render_template, jsonify
from facedb import FaceDB  # переконайся, що facedb встановлено в цьому середовищі

# --- Ініціалізація Flask-додатку ---
app = Flask(__name__)
app.secret_key = "very_secret_key_change_me"

# --- Гарантуємо, що папка для даних існує ---
DATA_DIR = "facedata"
os.makedirs(DATA_DIR, exist_ok=True)

# --- Ініціалізація FaceDB ---
db = FaceDB(
    path=DATA_DIR,
    metric="euclidean",
    embedding_dim=128,
    module="face_recognition",
)


# ---------------------- Маршрут головної сторінки (/, GET + POST) ----------------------
@app.route("/", methods=["GET", "POST"])
def add_face_data():
    # GET – просто повертаємо HTML-сторінку
    if request.method == "GET":
        return render_template("index.html")

    # POST – додаємо нове обличчя до бази
    try:
        name = request.form.get("name", "").strip()
        if not name:
            return jsonify({
                "message": "Поле «Ім'я» є обов'язковим.",
                "category": "danger"
            }), 400

        img_file = request.files.get("image", None)
        if img_file is None or img_file.filename == "":
            return jsonify({
                "message": "Не обрано файл із зображенням.",
                "category": "danger"
            }), 400

        img_bytes = img_file.read()
        if not img_bytes:
            return jsonify({
                "message": "Файл зображення порожній.",
                "category": "danger"
            }), 400

        # Додаємо обличчя в базу
        face_id = db.add(name=name, img=img_bytes)

        return jsonify({
            "message": f"Дані для «{name}» успішно додано (id={face_id}).",
            "category": "success"
        }), 200

    except ValueError as e:
        # Наприклад, якщо бібліотека не знайшла обличчя
        return jsonify({
            "message": f"Помилка: {str(e)}",
            "category": "warning"
        }), 400

    except Exception as e:
        # Лог для налагодження
        print(f"[{datetime.now()}] Internal error in add_face_data: {e}")
        return jsonify({
            "message": "Внутрішня помилка сервера при додаванні обличчя.",
            "category": "danger"
        }), 500


# ---------------------- Маршрут розпізнавання (/recognize) ----------------------
@app.route("/recognize", methods=["GET", "POST"])
def recognize_face():
    # На GET просто показуємо ту ж саму сторінку
    if request.method == "GET":
        return render_template("index.html")

    # POST – обробка зображення для розпізнавання
    try:
        img_file = request.files.get("image", None)
        if img_file is None or img_file.filename == "":
            return jsonify({
                "message": "Не обрано файл із зображенням для розпізнавання.",
                "category": "danger"
            }), 400

        img_bytes = img_file.read()
        if not img_bytes:
            return jsonify({
                "message": "Файл зображення порожній.",
                "category": "danger"
            }), 400

        # Декодуємо bytes у зображення OpenCV
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({
                "message": "Не вдалося прочитати зображення. Перевірте формат файлу.",
                "category": "danger"
            }), 400

        # Переводимо в RGB, бо FaceDB/face_recognition очікує RGB
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Розпізнаємо
        result = db.recognize(img=rgb_img, include=["name", "confidence", "id"])

        if result and getattr(result, "id", None):
            name = result.name
            confidence = float(result.confidence)  # залежно від реалізації: 0..1 або 0..100

            return jsonify({
                "name": name,
                "confidence": confidence,
                "message": f"Розпізнано: {name}",
                "category": "success"
            }), 200

        else:
            return jsonify({
                "name": None,
                "message": "Невідома особа. В базі немає схожих облич.",
                "category": "warning"
            }), 200

    except ValueError as e:
        return jsonify({
            "message": f"Помилка: {str(e)}",
            "category": "warning"
        }), 400

    except Exception as e:
        print(f"[{datetime.now()}] Internal error in recognize_face: {e}")
        return jsonify({
            "message": "Внутрішня помилка сервера при розпізнаванні.",
            "category": "danger"
        }), 500


if __name__ == "__main__":
    # debug=True – зручно для лабораторної
    app.run(host="127.0.0.1", port=5000, debug=True)
