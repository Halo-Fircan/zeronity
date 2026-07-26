WASTE_CATEGORY_INFO = {
    "paper":     {"recyclable": True,  "handling": "recycle",  "instruction": "Pastikan kertas kering sebelum didaur ulang."},
    "cardboard": {"recyclable": True,  "handling": "recycle",  "instruction": "Lipat kardus agar hemat ruang penyimpanan."},
    "plastic":   {"recyclable": True,  "handling": "recycle",  "instruction": "Bilas plastik dari sisa makanan/minuman."},
    "metal":     {"recyclable": True,  "handling": "recycle",  "instruction": "Kaleng logam bisa dibersihkan lalu didaur ulang."},
    "glass":     {"recyclable": True,  "handling": "recycle",  "instruction": "Kaca dapat didaur ulang, hati-hati saat membuang."},
    "clothes":   {"recyclable": True,  "handling": "reuse",    "instruction": "Pertimbangkan donasi/tukar sebelum membuang."},
    "shoes":     {"recyclable": True,  "handling": "reuse",    "instruction": "Sepatu layak pakai bisa didonasikan."},
    "battery":   {"recyclable": False, "handling": "hazardous","instruction": "Jangan buang sembarangan, bawa ke drop box B3."},
    "trash":     {"recyclable": False, "handling": "landfill", "instruction": "Sampah ini tidak dapat didaur ulang."},
}

def get_category_info(predicted_class: str) -> dict:
    return WASTE_CATEGORY_INFO.get(
        predicted_class,
        {"recyclable": False, "handling": "unknown", "instruction": "Kategori tidak dikenali."}
    )