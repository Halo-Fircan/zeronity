from flask import Blueprint, request, jsonify
from services.recommendation import engine

recommendation_bp = Blueprint("recommendation", __name__)


@recommendation_bp.route("/sync-posts", methods=["POST"])
def sync_posts():
    data = request.get_json()
    posts = data.get("posts", [])
    if not posts:
        return jsonify({"success": False, "error": "Field 'posts' kosong atau tidak ada."}), 400

    result = engine.sync_posts(posts)

    all_interactions = data.get("all_interactions")  # optional, buat retrain CF sekalian kalau dikirim
    if all_interactions:
        engine.train_cf({int(k): v for k, v in all_interactions.items()})

    return jsonify({"success": True, **result})


@recommendation_bp.route("/recommendation", methods=["POST"])
def get_recommendation():
    data = request.get_json()
    user_id = data.get("user_id")
    if user_id is None:
        return jsonify({"success": False, "error": "Field 'user_id' wajib diisi."}), 400

    interactions = data.get("interactions", [])
    onboarding_interests = data.get("onboarding_interests", [])

    recommendations = engine.recommend(
        user_id=user_id,
        interactions=interactions,
        onboarding_interests=onboarding_interests
    )

    return jsonify({
        "success": True,
        "recommendations": recommendations
    })