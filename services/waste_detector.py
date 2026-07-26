from ultralytics import YOLO
from utils.waste_categories import get_category_info


class WasteDetector:
    def __init__(self, model_path="models/waste.pt"):
        self.model = YOLO(model_path)

    def predict(self, image) -> dict:
        result = self.model(image, verbose=False)[0]
        top1_idx = result.probs.top1
        predicted_class = result.names[top1_idx]
        confidence = float(result.probs.top1conf)

        category_info = get_category_info(predicted_class)

        return {
            "success": True,
            "prediction": {
                "class": predicted_class,
                "confidence": round(confidence, 2)
            },
            "recycle": {
                "recyclable": category_info["recyclable"],
                "handling": category_info["handling"],
                "instruction": category_info["instruction"]
            }
        }