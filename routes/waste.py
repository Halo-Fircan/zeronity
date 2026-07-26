from flask import Blueprint, request, jsonify
from PIL import Image
from services.waste_detector import WasteDetector

waste_bp = Blueprint("waste", __name__)
waste_detector = WasteDetector()  # load sekali di startup


@waste_bp.route("/scan-waste", methods=["POST"])
def scan_waste():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Field 'image' wajib diisi (multipart/form-data)."}), 400

    image = Image.open(request.files["image"].stream)
    result = waste_detector.predict(image)
    return jsonify(result)