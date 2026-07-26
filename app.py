from flask import Flask, jsonify

app = Flask(__name__)

from routes.waste import waste_bp
from routes.food import food_bp
from routes.recommendation import recommendation_bp
from routes.chatbot import chatbot_bp

app.register_blueprint(waste_bp)
app.register_blueprint(food_bp)
app.register_blueprint(recommendation_bp)
app.register_blueprint(chatbot_bp)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "success": True,
        "status": "ok",
        "features": ["scan-waste", "scan-food", "recommendation", "chat"]
    })