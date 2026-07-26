import sys
sys.path.append(".")  # pastikan bisa import dari services/

from services.recommendation import engine

# ===== 1. DUMMY POSTS (campuran 3 jenis, macam-macam kategori) =====

dummy_posts = [
    {"post_id": 1, "post_type": "article", "category": "plastic", "tags": ["recycling", "tips"],
     "title": "Cara Mudah Daur Ulang Botol Plastik", "description": "Panduan step-by-step mengolah sampah plastik di rumah."},
    {"post_id": 2, "post_type": "article", "category": "food_waste", "tags": ["compost", "tips"],
     "title": "Tips Mengurangi Sisa Makanan", "description": "Strategi sederhana kurangi food waste harian."},
    {"post_id": 3, "post_type": "community", "category": "plastic", "tags": ["diy", "recycling"],
     "title": "Kreasi DIY dari Sampah Botol", "description": "Sharing hasil kerajinan tangan dari botol bekas."},
    {"post_id": 4, "post_type": "marketplace", "category": "textile", "tags": ["donation", "clothes"],
     "title": "Donasi Baju Layak Pakai", "description": "Baju bekas kondisi bagus untuk didonasikan gratis."},
    {"post_id": 5, "post_type": "article", "category": "textile", "tags": ["reuse", "tips"],
     "title": "Cara Merawat Pakaian Agar Awet", "description": "Tips memperpanjang usia pakai baju favorit."},
    {"post_id": 6, "post_type": "marketplace", "category": "electronic", "tags": ["battery", "hazardous"],
     "title": "Drop Box Baterai Bekas Terdekat", "description": "Info lokasi pembuangan baterai bekas yang aman."},
    {"post_id": 7, "post_type": "community", "category": "food_waste", "tags": ["compost", "diy"],
     "title": "Pengalaman Bikin Kompos Sendiri", "description": "Cerita mencoba komposting sisa dapur selama sebulan."},
    {"post_id": 8, "post_type": "article", "category": "glass", "tags": ["recycling"],
     "title": "Mengapa Kaca Perlu Didaur Ulang Terpisah", "description": "Penjelasan proses daur ulang kaca dan manfaatnya."},
    {"post_id": 9, "post_type": "marketplace", "category": "plastic", "tags": ["reuse"],
     "title": "Jual Wadah Bekas Kondisi Bagus", "description": "Wadah plastik bekas masih layak pakai, harga murah."},
    {"post_id": 10, "post_type": "community", "category": "textile", "tags": ["diy", "reuse"],
     "title": "Ubah Baju Bekas Jadi Tas", "description": "Tutorial mengubah kaos lama menjadi tote bag."},
]

# ===== 2. TEST SYNC POSTS =====

print("=== TEST 1: sync_posts ===")
result = engine.sync_posts(dummy_posts)
print(result)
print(f"Jumlah post_vectors tersimpan: {len(engine.post_vectors)}")
print(f"Tag vocab: {engine.tag_vocab}")
print(f"Category vocab: {engine.category_vocab}\n")


# ===== 3. TEST COLD-START USER (belum ada interaksi, cuma onboarding interests) =====

print("=== TEST 2: Cold-start user (onboarding interests only) ===")
recs = engine.recommend(
    user_id=999,
    interactions=[],
    onboarding_interests=["plastic", "recycling"]
)
for r in recs:
    matched_post = next(p for p in dummy_posts if p["post_id"] == r["post_id"])
    print(f"post_id={r['post_id']:2d} score={r['score']:.4f} | {matched_post['title']} ({matched_post['category']})")
print()


# ===== 4. TEST USER DENGAN BEBERAPA INTERAKSI (CF belum aktif, total interaksi global < 50) =====

print("=== TEST 3: User dengan histori interaksi (pure content-based, CF belum cukup data) ===")
user_interactions = [
    {"post_id": 1, "type": "like"},
    {"post_id": 3, "type": "save"},
    {"post_id": 9, "type": "view"},
]
recs = engine.recommend(user_id=1, interactions=user_interactions)
for r in recs:
    matched_post = next(p for p in dummy_posts if p["post_id"] == r["post_id"])
    print(f"post_id={r['post_id']:2d} score={r['score']:.4f} | {matched_post['title']} ({matched_post['category']})")
print()


# ===== 5. TEST TRIGGER CF (simulasi banyak user + interaksi biar lewat MIN_GLOBAL_DENSITY=50) =====

print("=== TEST 4: Simulasi banyak interaksi buat trigger Collaborative Filtering ===")
import random
random.seed(42)

all_interactions = {}
for uid in range(1, 15):  # 14 dummy users
    n_inter = random.randint(3, 8)
    picked_posts = random.sample(range(1, 11), n_inter)
    all_interactions[uid] = [
        {"post_id": pid, "type": random.choice(["view", "like", "save"])}
        for pid in picked_posts
    ]

total = sum(len(v) for v in all_interactions.values())
print(f"Total interaksi simulasi: {total} (threshold MIN_GLOBAL_DENSITY=50)")

engine.train_cf(all_interactions)
print(f"CF model aktif? {engine.cf_model is not None}\n")

if engine.cf_model:
    print("=== TEST 5: Recommend user_id=1 setelah CF aktif (harusnya beda dari TEST 3) ===")
    recs = engine.recommend(user_id=1, interactions=all_interactions[1])
    for r in recs:
        matched_post = next(p for p in dummy_posts if p["post_id"] == r["post_id"])
        print(f"post_id={r['post_id']:2d} score={r['score']:.4f} | {matched_post['title']} ({matched_post['category']})")