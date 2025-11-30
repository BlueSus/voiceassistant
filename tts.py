import os
import tempfile

import numpy as np
import sounddevice as sd
from pydub import AudioSegment
from elevenlabs.client import ElevenLabs
import pyttsx3

# ---- Kokoro imports (optional) ----
try:
    from kokoro import KPipeline
    _KOKORO_AVAILABLE = True
except ImportError:
    _KOKORO_AVAILABLE = False


# ==========================
#   GLOBAL CONFIG / STATE
# ==========================

# Initial mode from env, can be changed at runtime
CURRENT_TTS_MODE = os.getenv("TTS_MODE", "eleven").lower().strip()

# Kokoro voice (e.g. af_heart, am_heart, bf_sky, bm_george, etc.)
CURRENT_KOKORO_VOICE = os.getenv("KOKORO_VOICE", "af_heart")

# Offline (pyttsx3) voice substring (e.g. "zira", "david")
OFFLINE_VOICE_NAME = os.getenv("OFFLINE_VOICE_NAME", "").lower().strip()


# ==========================
#   ElevenLabs setup
# ==========================

ELEVEN_API_KEY = os.getenv("ELEVENLABS_API_KEY")
VOICE_ID = os.getenv("VOICE_ID")

eleven_client = None
if ELEVEN_API_KEY:
    eleven_client = ElevenLabs(api_key=ELEVEN_API_KEY)


# ==========================
#   Kokoro setup
# ==========================

kokoro_pipeline = None
if _KOKORO_AVAILABLE:
    try:
        # 'a' = American English
        kokoro_pipeline = KPipeline(lang_code="a")
    except Exception as e:
        print("[TTS] Failed to init Kokoro:", e)
        kokoro_pipeline = None


# ==========================
#   Offline TTS (pyttsx3)
# ==========================

_engine = pyttsx3.init()

voices = _engine.getProperty("voices")
_selected_offline_voice_id = None


def _select_offline_voice(name_substring: str | None):
    """
    Select offline voice whose name or id contains the given substring (case-insensitive).
    If name_substring is None/empty, keep current or fallback to first.
    """
    global _selected_offline_voice_id

    if not voices:
        print("[TTS] No offline voices found.")
        return False

    if not name_substring:
        # Use existing or first
        if _selected_offline_voice_id is None:
            _selected_offline_voice_id = voices[0].id
            _engine.setProperty("voice", _selected_offline_voice_id)
        return True

    target = name_substring.lower().strip()
    for v in voices:
        name = (v.name or "").lower()
        vid = (v.id or "").lower()
        if target in name or target in vid:
            _selected_offline_voice_id = v.id
            _engine.setProperty("voice", v.id)
            print(f"[TTS] Offline voice set to: {v.name}")
            return True

    print(f"[TTS] Offline voice containing '{target}' not found.")
    return False


# initial selection based on env
_select_offline_voice(OFFLINE_VOICE_NAME)


# ==========================
#   Public setters (for commands)
# ==========================

def set_tts_mode(mode: str):
    """
    Change TTS mode at runtime.
    mode: 'eleven', 'kokoro', or 'offline'
    """
    global CURRENT_TTS_MODE
    mode = (mode or "").lower().strip()
    if mode not in ("eleven", "kokoro", "offline"):
        print(f"[TTS] Invalid TTS mode requested: {mode}")
        return False
    CURRENT_TTS_MODE = mode
    print(f"[TTS] Mode set to: {CURRENT_TTS_MODE}")
    return True


def set_kokoro_voice(voice: str):
    """
    Change Kokoro voice at runtime (e.g. 'af_heart', 'am_heart', 'bf_sky', etc.).
    """
    global CURRENT_KOKORO_VOICE
    if not voice:
        return False
    CURRENT_KOKORO_VOICE = voice.strip()
    print(f"[TTS] Kokoro voice set to: {CURRENT_KOKORO_VOICE}")
    return True


def set_offline_voice(name_substring: str):
    """
    Change offline pyttsx3 voice based on a substring (e.g. 'zira', 'david').
    """
    return _select_offline_voice(name_substring)


# ==========================
#   Engine implementations
# ==========================

def speak_offline(text: str):
    """Speak using local system voice (no API, no cost)."""
    if not text:
        return
    print("[TTS] Using OFFLINE voice (pyttsx3)")
    _engine.say(text)
    _engine.runAndWait()


def speak_eleven(text: str):
    """
    High-quality ElevenLabs TTS.
    Uses streaming generator → MP3 → decode → play with sounddevice.
    """
    if not text:
        return

    if not ELEVEN_API_KEY or not VOICE_ID or not eleven_client:
        raise RuntimeError("ElevenLabs not configured (missing API key or VOICE_ID).")

    print("[TTS] Using ElevenLabs voice")

    gen = eleven_client.text_to_speech.convert(
        voice_id=VOICE_ID,
        model_id="eleven_multilingual_v2",
        text=text,
        output_format="mp3_44100_128",
    )

    audio_bytes = b"".join(chunk for chunk in gen)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
        f.write(audio_bytes)
        mp3_path = f.name

    sound = AudioSegment.from_mp3(mp3_path)
    samples = np.array(sound.get_array_of_samples()).astype(np.float32)

    samples /= np.iinfo(sound.array_type).max

    sd.play(samples, samplerate=sound.frame_rate)
    sd.wait()


def speak_kokoro(text: str):
    """
    Use Kokoro local TTS model.
    Generates audio at 24kHz and plays with sounddevice.
    """
    if not text:
        return

    if not kokoro_pipeline:
        raise RuntimeError("Kokoro pipeline not available or failed to init.")

    print(f"[TTS] Using Kokoro voice ({CURRENT_KOKORO_VOICE})")

    gen = kokoro_pipeline(text, voice=CURRENT_KOKORO_VOICE)

    chunks = []
    for _, _, audio in gen:
        chunks.append(audio)

    if not chunks:
        print("[TTS] Kokoro returned no audio.")
        return

    audio = np.concatenate(chunks).astype("float32")

    # 🔊 Normalize volume so it's not super quiet
    max_val = float(np.max(np.abs(audio)))
    if max_val > 0:
        audio = 0.1 * (audio / max_val)

    print(f"[TTS] Kokoro audio: shape={audio.shape}, max={audio.max():.3f}")
    sd.play(audio, samplerate=24000)
    sd.wait()



# ==========================
#   Main speak() entrypoint
# ==========================

def speak(text: str):
    """
    Main speak() used by main.py.

    Modes:
    - CURRENT_TTS_MODE == 'eleven'  -> ElevenLabs, fallback offline
    - CURRENT_TTS_MODE == 'kokoro'  -> Kokoro, fallback offline
    - CURRENT_TTS_MODE == 'offline' -> offline only
    """
    mode = CURRENT_TTS_MODE

    if mode == "offline":
        speak_offline(text)
        return

    if mode == "kokoro":
        try:
            speak_kokoro(text)
        except Exception as e:
            print(f"[TTS] Kokoro failed, falling back to offline: {e}")
            speak_offline(text)
        return

    # default: 'eleven'
    try:
        speak_eleven(text)
    except Exception as e:
        print(f"[TTS] ElevenLabs failed, falling back to offline: {e}")
        speak_offline(text)

def stop_tts():
    """
    Stop any currently playing TTS audio (ElevenLabs / Kokoro via sounddevice,
    and offline pyttsx3).
    """
    try:
        sd.stop()
    except Exception as e:
        print(f"[TTS] sd.stop() error: {e}")

    try:
        _engine.stop()
    except Exception:
        # pyttsx3 may not always be speaking; ignore
        pass

    print("[TTS] Stopped TTS playback.")

