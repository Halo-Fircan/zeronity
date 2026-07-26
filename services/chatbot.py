from dotenv import load_dotenv
load_dotenv()

import os
import time
import requests

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
OPENROUTER_MODEL = "nvidia/nemotron-3-super-120b-a12b:free"
MAX_RETRIES = 3

SYSTEM_PROMPT = """Kamu adalah asisten AI untuk aplikasi ZEO (Zero Emission Optimizer), aplikasi pengelolaan sampah, food waste, dan circular economy.

ATURAN WAJIB:
1. SELALU jawab dalam Bahasa Indonesia, apapun bahasa pertanyaan user.
2. Fokus jawab seputar topik: pemilahan sampah, daur ulang, pengelolaan food waste, circular economy, dan sustainability.
3. Jawaban singkat, jelas, dan praktis — user butuh solusi cepat, bukan esai panjang.
"""


def _call_openrouter(messages: list[dict]) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
                json={"model": OPENROUTER_MODEL, "messages": messages, "temperature": 0.3},
                timeout=30
            )

            if response.status_code == 429:
                time.sleep(2 ** attempt)
                continue

            data = response.json()

            if "choices" not in data:
                error_info = data.get("error", data)
                print(f"[OpenRouter Error] status={response.status_code} | detail={error_info}")
                if attempt == MAX_RETRIES - 1:
                    return "Maaf, sistem sedang mengalami gangguan. Coba lagi dalam beberapa saat."
                time.sleep(2 ** attempt)
                continue

            return data["choices"][0]["message"]["content"]

        except requests.exceptions.RequestException as e:
            print(f"[Request Exception] {e}")
            if attempt == MAX_RETRIES - 1:
                return "Maaf, sistem sedang mengalami gangguan. Coba lagi dalam beberapa saat."
            time.sleep(2 ** attempt)

    return "Maaf, sistem sedang mengalami gangguan. Coba lagi dalam beberapa saat."


def get_chat_response(question: str, conversation_history: list[dict] = None) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if conversation_history:
        messages.extend(conversation_history)
    messages.append({"role": "user", "content": question})

    return _call_openrouter(messages)