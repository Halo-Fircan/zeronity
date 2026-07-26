# test_chatbot.py
import sys
sys.path.append(".")

from services.chatbot import get_chat_response

print("=== TEST 1: Pertanyaan single-turn ===")
answer = get_chat_response("Baterai bekas gimana cara buangnya?")
print(f"Jawaban: {answer}\n")

print("=== TEST 2: Multi-turn (dengan histori) ===")
history = [
    {"role": "user", "content": "Aku baru beres-beres rumah, banyak barang bekas"},
    {"role": "assistant", "content": "Wah rapi! Ada barang tertentu yang bingung mau diapain?"}
]
answer = get_chat_response("Baju lama yang masih bagus enaknya diapain?", conversation_history=history)
print(f"Jawaban: {answer}\n")

print("=== TEST 3: Pertanyaan di luar knowledge base (cek anti-halusinasi) ===")
answer = get_chat_response("Siapa presiden Indonesia sekarang?")
print(f"Jawaban: {answer}\n")

print("=== TEST 4: Cek konsistensi Bahasa Indonesia ===")
answer = get_chat_response("What should I do with old electronics?")
print(f"Jawaban: {answer}")

print("=== DEBUG: Cek isi vector DB ===")
from services.chatbot import static_collection, dynamic_collection, _retrieve_context

print(f"Jumlah dokumen di static_collection: {static_collection.count()}")
print(f"Jumlah dokumen di dynamic_collection: {dynamic_collection.count()}")

print("\n=== DEBUG: Retrieved context buat pertanyaan baterai ===")
context = _retrieve_context("Baterai bekas gimana cara buangnya?")
print(context)