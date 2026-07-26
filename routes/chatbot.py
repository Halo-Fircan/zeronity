from flask import Blueprint, request, jsonify
from services.chatbot import get_chat_response

chatbot_bp = Blueprint("chatbot", __name__)


@chatbot_bp.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    question = data.get("question")
    if not question:
        return jsonify({"success": False, "error": "Field 'question' wajib diisi."}), 400

    conversation_history = data.get("conversation_history", [])

    answer = get_chat_response(question, conversation_history)

    return jsonify({
        "success": True,
        "answer": answer
    })