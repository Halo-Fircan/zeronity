from flask import Blueprint, request, jsonify
from PIL import Image
from services.food_detector import FoodDetector

food_bp = Blueprint("food", __name__)
food_detector = FoodDetector()  # load sekali di sini, di-reuse tiap request


@food_bp.route("/scan-food", methods=["POST"])
def scan_food():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Field 'image' wajib diisi (multipart/form-data)."}), 400

    image = Image.open(request.files["image"].stream)
    result = food_detector.predict(image)
    return jsonify(result)