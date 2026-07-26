import json
import numpy as np
import tensorflow as tf
from utils.freshness_mapper import map_confidence_to_freshness, FOOD_RECOMMENDATION

IMG_SIZE = (224, 224)


class FoodDetector:
    def __init__(self, model_path="models/healthy_food.keras", class_names_path="models/class_names.json"):
        self.model = tf.keras.models.load_model(model_path)
        with open(class_names_path) as f:
            self.class_names = json.load(f)

    def predict(self, image: "PIL.Image.Image") -> dict:
        img = image.convert("RGB").resize(IMG_SIZE)
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(np.array(img, dtype=np.float32))
        arr = np.expand_dims(arr, axis=0)

        preds = self.model.predict(arr, verbose=0)[0]
        top_idx = int(np.argmax(preds))
        confidence = float(preds[top_idx])
        raw_label = self.class_names[top_idx]  # contoh: "apple_fresh" atau "tomato_spoiled"

        food_name, raw_freshness = raw_label.rsplit("_", 1)
        freshness = map_confidence_to_freshness(raw_freshness, confidence)
        recommendation = FOOD_RECOMMENDATION[freshness]

        return {
            "success": True,
            "food_name": food_name.capitalize(),
            "freshness": freshness,
            "confidence": round(confidence, 2),
            "recommendation": recommendation
        }