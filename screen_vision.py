import base64
from io import BytesIO
from pathlib import Path
from datetime import datetime

import mss
from PIL import Image
from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SCREEN_DIR = Path(r"J:\BlueBus\screens") # wherever u want
SCREEN_DIR.mkdir(parents=True, exist_ok=True)


def capture_screen(save: bool = False) -> tuple[bytes, str | None]:

    with mss.mss() as sct:
        monitor = sct.monitors[1]  # 1 = primary monitor
        screenshot = sct.grab(monitor)

        img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)

        buf = BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        saved_path = None
        if save:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = SCREEN_DIR / f"screen_{ts}.png"
            img.save(path, format="PNG")
            saved_path = str(path)

    return png_bytes, saved_path


def analyze_screen(question: str | None = None, save: bool = False) -> tuple[str, str | None]:
    png_bytes, saved_path = capture_screen(save=save)
    b64 = base64.b64encode(png_bytes).decode("utf-8")

    question = (question or "Describe what is on my screen.").strip()

    messages = [
        {
            "role": "system",
            "content": "You are a visual assistant. You answer questions about screenshots."
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64}"
                    },
                },
            ],
        },
    ]

    resp = client.chat.completions.create(
        model="gpt-5.1",
        messages=messages,
        temperature=1.2,
    )

    answer = resp.choices[0].message.content.strip()
    return answer, saved_path
