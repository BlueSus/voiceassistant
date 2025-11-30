import os
import requests

API_KEY = os.getenv("ELEVENLABS_API_KEY")
AGENT_ID = os.getenv("AGENT_ID")

def ask_bluebus(user_text: str) -> str:
    url = f"https://api.elevenlabs.io/v1/agents/{AGENT_ID}/chat"

    headers = {
        "xi-api-key": API_KEY,
        "Content-Type": "application/json"
    }

    data = {
        "messages": [
            {"role": "user", "content": user_text}
        ]
    }

    response = requests.post(url, json=data, headers=headers)
    print("--- RAW ELEVENLABS RESPONSE ---")
    print(response.status_code, response.text)  # 🔍 PRINT RAW RESPONSE
    print("--------------------------------")

    result = response.json()
    return result["output"][0]["content"][0]["text"]
