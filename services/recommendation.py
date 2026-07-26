import numpy as np
import joblib
from datetime import datetime, timezone
from pathlib import Path
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

MODEL_PATH = "models/recommender.pkl"
INTERACTION_WEIGHTS = {"view": 1.0, "like": 3.0, "save": 5.0}
MIN_INTERACTIONS_FOR_CF = 5
MIN_GLOBAL_DENSITY = 50
POST_TYPES = ["article", "community", "marketplace"]

_embedder = SentenceTransformer("all-MiniLM-L6-v2")  # load sekali, dishare juga sama chatbot service nanti


class RecommendationEngine:
    def __init__(self):
        self.post_vectors = {}       # {post_id: np.array}
        self.tag_vocab = []
        self.category_vocab = []
        self.cf_model = None         # {"user_factors", "item_factors", "user_id_to_idx", "post_id_to_idx"}
        self.last_synced_at = None
        self._load_if_exists()

    def _load_if_exists(self):
        if Path(MODEL_PATH).exists():
            data = joblib.load(MODEL_PATH)
            self.__dict__.update(data)

    def _save(self):
        joblib.dump(self.__dict__, MODEL_PATH)

    # ===== SYNC POSTS =====

    def sync_posts(self, posts: list[dict]):
        """
        posts: [{"post_id": 1, "post_type": "article", "category": "plastic",
                 "tags": ["recycling", "diy"], "title": "...", "description": "..."}, ...]
        """
        self.category_vocab = sorted({p["category"] for p in posts})
        all_tags = set()
        for p in posts:
            all_tags.update(p.get("tags", []))
        self.tag_vocab = sorted(all_tags)

        texts = [f"{p['title']} {p.get('description', '')}" for p in posts]
        embeddings = _embedder.encode(texts, normalize_embeddings=True)

        self.post_vectors = {}
        for p, emb in zip(posts, embeddings):
            vec = self._build_feature_vector(p, emb)
            self.post_vectors[p["post_id"]] = vec
            
        self.cf_model = None
        self.last_synced_at = datetime.now(timezone.utc).isoformat()
        self._save()
        return {"synced_posts": len(posts), "synced_at": self.last_synced_at}

    def _build_feature_vector(self, post: dict, text_embedding: np.ndarray) -> np.ndarray:
        type_vec = np.zeros(len(POST_TYPES))
        if post["post_type"] in POST_TYPES:
            type_vec[POST_TYPES.index(post["post_type"])] = 1.0

        cat_vec = np.zeros(len(self.category_vocab))
        if post["category"] in self.category_vocab:
            cat_vec[self.category_vocab.index(post["category"])] = 1.0

        tag_vec = np.zeros(len(self.tag_vocab))
        for t in post.get("tags", []):
            if t in self.tag_vocab:
                tag_vec[self.tag_vocab.index(t)] = 1.0

        return np.concatenate([type_vec, cat_vec, tag_vec, text_embedding])

    # ===== USER VECTOR (content-based, with recency decay) =====

    def _build_user_vector(self, interactions: list[dict], onboarding_interests: list[str] | None):
        if not interactions and onboarding_interests:
            return self._interests_to_pseudo_vector(onboarding_interests)

        if not interactions:
            return None  # bener-bener gak ada sinyal apapun

        weighted_sum, weight_total = None, 0.0
        n = len(interactions)
        for i, inter in enumerate(interactions):
            post_vec = self.post_vectors.get(inter["post_id"])
            if post_vec is None:
                continue
            recency_decay = 0.5 + 0.5 * (i / max(n - 1, 1))  # interaksi lebih baru (index lebih besar) bobot lebih tinggi
            w = INTERACTION_WEIGHTS.get(inter["type"], 1.0) * recency_decay
            weighted_sum = post_vec * w if weighted_sum is None else weighted_sum + post_vec * w
            weight_total += w

        if weighted_sum is None or weight_total == 0:
            return self._interests_to_pseudo_vector(onboarding_interests) if onboarding_interests else None

        return weighted_sum / weight_total

    def _interests_to_pseudo_vector(self, interests: list[str]):
        dim = len(POST_TYPES) + len(self.category_vocab) + len(self.tag_vocab) + 384  # 384 = MiniLM embedding dim
        vec = np.zeros(dim)
        offset = len(POST_TYPES)
        for interest in interests:
            if interest in self.category_vocab:
                vec[offset + self.category_vocab.index(interest)] = 1.0
            tag_offset = offset + len(self.category_vocab)
            if interest in self.tag_vocab:
                vec[tag_offset + self.tag_vocab.index(interest)] = 1.0
        return vec

    # ===== COLLABORATIVE FILTERING =====

    def train_cf(self, all_interactions: dict[int, list[dict]]):
        total_interactions = sum(len(v) for v in all_interactions.values())
        if total_interactions < MIN_GLOBAL_DENSITY:
            self.cf_model = None
            return

        user_ids = sorted(all_interactions.keys())
        post_ids = sorted(self.post_vectors.keys())
        user_id_to_idx = {uid: i for i, uid in enumerate(user_ids)}
        post_id_to_idx = {pid: i for i, pid in enumerate(post_ids)}

        matrix = np.zeros((len(user_ids), len(post_ids)))
        for uid, interactions in all_interactions.items():
            for inter in interactions:
                if inter["post_id"] in post_id_to_idx:
                    matrix[user_id_to_idx[uid], post_id_to_idx[inter["post_id"]]] += \
                        INTERACTION_WEIGHTS.get(inter["type"], 1.0)

        n_components = min(20, min(matrix.shape) - 1)
        if n_components < 2:
            self.cf_model = None
            return

        svd = TruncatedSVD(n_components=n_components, random_state=42)
        user_factors = svd.fit_transform(matrix)
        item_factors = svd.components_.T

        self.cf_model = {
            "user_factors": user_factors,
            "item_factors": item_factors,
            "user_id_to_idx": user_id_to_idx,
            "post_id_to_idx": post_id_to_idx,
        }
        self._save()

    # ===== HYBRID SCORING =====

    def _get_alpha(self, num_user_interactions: int, cf_available: bool) -> float:
        if not cf_available:
            return 1.0
        return max(0.2, 1 - (num_user_interactions / 20))

    def recommend(self, user_id: int, interactions: list[dict], onboarding_interests: list[str] = None, top_n: int = 10):
        if not self.post_vectors:
            return []

        user_vec = self._build_user_vector(interactions, onboarding_interests)
        cf_available = self.cf_model is not None and user_id in self.cf_model["user_id_to_idx"]
        alpha = self._get_alpha(len(interactions), cf_available)

        seen_post_ids = {i["post_id"] for i in interactions}
        candidate_ids = [pid for pid in self.post_vectors.keys() if pid not in seen_post_ids]

        content_scores = {}
        if user_vec is not None:
            for pid in candidate_ids:
                sim = cosine_similarity([user_vec], [self.post_vectors[pid]])[0][0]
                content_scores[pid] = max(sim, 0.0)

        cf_scores = {}
        if cf_available:
            u_idx = self.cf_model["user_id_to_idx"][user_id]
            u_factor = self.cf_model["user_factors"][u_idx]
            for pid in candidate_ids:
                if pid in self.cf_model["post_id_to_idx"]:
                    i_idx = self.cf_model["post_id_to_idx"][pid]
                    raw_score = np.dot(u_factor, self.cf_model["item_factors"][i_idx])
                    cf_scores[pid] = raw_score

        if cf_scores:
            values = list(cf_scores.values())
            min_cf, max_cf = min(values), max(values)
            range_cf = max_cf - min_cf
            if range_cf > 1e-9:
                cf_scores = {k: (v - min_cf) / range_cf for k, v in cf_scores.items()}
            else:
                cf_scores = {k: 0.5 for k in cf_scores}

        results = []
        for pid in candidate_ids:
            c_score = content_scores.get(pid, 0.0)
            cf_score = cf_scores.get(pid, 0.0)
            final_score = alpha * c_score + (1 - alpha) * cf_score
            results.append({"post_id": pid, "score": round(float(final_score), 4)})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_n]


engine = RecommendationEngine()  # singleton, di-load sekali di app startup