import os
import time
import wave
import tempfile
import msvcrt
import re
import threading

import numpy as np
import sounddevice as sd
import keyboard
from dotenv import load_dotenv
from brain import (
    think,
    SYSTEM_PROMPT,
    load_persisted_history,
    save_persisted_history,
    add_memory, ask_with_web_search,
)
from semantic_memory import add_vector_memory
from screen_vision import analyze_screen


from stt import transcribe_audio
from brain import think, SYSTEM_PROMPT, load_persisted_history, save_persisted_history
from tts import speak, stop_tts
from commands import handle_command
from screen_vision import analyze_screen

load_dotenv()

# Config

# Sample rate for recording
RATE = 4500

USE_TTS = True
MAX_TTS_CHARS = 5000

# Global push-to-talk key (change if you want)
PTT_KEYS = ["f9", "right shift"]
SCREEN_KEY = "f8"

# Global event to signal "stop TTS"
tts_stop_event = threading.Event()

# Reply cleaning for TTS

def prepare_spoken_reply(reply: str) -> str:
    if not reply:
        return ""

    # 1) Remove fenced code blocks ```lang ... ```
    text = re.sub(r"```.*?```", "", reply, flags=re.DOTALL)

    # 2) Collapse whitespace/newlines
    text = re.sub(r"\s+", " ", text).strip()

    # If everything was code, say something simple instead
    if not text:
        return "I’ve generated the code for you. Let me know if you want me to walk through it."

    # 3) Optional: limit how much is spoken (e.g. ~400 chars)
    if len(text) > 400:
        snippet = text[:400]
        # Try to cut at last sentence punctuation before 400
        last_punct = max(snippet.rfind("."), snippet.rfind("!"), snippet.rfind("?"))
        if last_punct > 100:  # don’t cut too early
            snippet = snippet[: last_punct + 1]
        text = snippet

    return text


def speak_with_enter_interrupt(text: str):
    """
    Play TTS in a background thread.
    While it's speaking, the user can press Enter to interrupt it.
    """
    if not text:
        return


    # clear any old stop requests
    tts_stop_event.clear()

    # Start TTS in a separate thread
    tts_thread = threading.Thread(target=speak, args=(text,), daemon=True)
    tts_thread.start()

    print("Press Enter to interrupt BlueBus and talk again, or wait for it to finish.")

    # Loop while TTS is active
    while tts_thread.is_alive():
        if tts_stop_event.is_set():
            stop_tts()
            break

        time.sleep(0.05)

    # Make sure thread has actually finished
    tts_thread.join(timeout=0.1)

def record_audio_vad(
    max_duration=20.0,       # shorter hard cap so it doesn't hang forever
    chunk_duration=0.15,     # 150ms chunks
    silence_duration=3.5,    # need ~1.2s of silence to stop
    min_record_time=1.2      # don't stop before this total
):
    print("[Listening...] (talk whenever, you can pause briefly)")

    chunk_size = int(RATE * chunk_duration)
    max_chunks = int(max_duration / chunk_duration)
    silence_chunks_needed = int(silence_duration / chunk_duration)

    # 1) Auto-calibrate noise floor
    calib_chunks = int(0.6 / chunk_duration)  # ~0.6s calibration
    print("[Calibrating background noise, don't speak yet...]")

    with sd.InputStream(channels=1, samplerate=RATE, dtype='int16') as stream:
        noise_energies = []
        for _ in range(calib_chunks):
            chunk, _ = stream.read(chunk_size)
            energy = np.abs(chunk).mean() / 32768.0
            noise_energies.append(energy)

        baseline = float(np.mean(noise_energies)) if noise_energies else 0.0
        # Avoid zero threshold; pick a sane minimum
        if baseline < 0.0005:
            baseline = 0.0005

        # Speech threshold: some factor above noise
        energy_threshold = baseline * 3.0
        # Clip to reasonable range
        energy_threshold = max(0.003, min(energy_threshold, 0.05))

        print(f"[Calibrated] baseline={baseline:.5f}, threshold={energy_threshold:.5f}")
        print("[Start speaking now]")

        # 2) Actual recording loop
        recorded_chunks = []
        silence_chunks = 0
        speaking = False
        start_time = time.time()

        for _ in range(max_chunks):
            chunk, _ = stream.read(chunk_size)
            recorded_chunks.append(chunk.copy())

            energy = np.abs(chunk).mean() / 32768.0

            if energy > energy_threshold:
                speaking = True
                silence_chunks = 0
            else:
                if speaking:
                    silence_chunks += 1

            elapsed = time.time() - start_time

            # If we've heard speech, then enough silence, and total time is decent
            if speaking and silence_chunks >= silence_chunks_needed and elapsed >= min_record_time:
                print("[Silence detected, stopping]")
                break

        total_time = time.time() - start_time
        print(f"[Recorded ~{total_time:.1f}s of audio]")

    if not recorded_chunks:
        return None

    audio = np.concatenate(recorded_chunks, axis=0)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(RATE)
        wf.writeframes(audio.tobytes())

    return tmp.name

def record_audio_ptt():
    chunk_duration = 0.1
    chunk_size = int(RATE * chunk_duration)

    keys_label = " / ".join(k.upper() for k in PTT_KEYS)
    print(f"[PTT] Hold {keys_label} and speak...")

    recorded_chunks = []

    with sd.InputStream(channels=1, samplerate=RATE, dtype='int16') as stream:
        # Keep reading while any of the PTT keys is pressed
        while any(keyboard.is_pressed(k) for k in PTT_KEYS):
            chunk, _ = stream.read(chunk_size)
            recorded_chunks.append(chunk.copy())
            time.sleep(0.01)

    if not recorded_chunks:
        print("[PTT] No audio captured (key was too quick?).")
        return None

    audio = np.concatenate(recorded_chunks, axis=0)
    total_time = len(audio) / RATE
    print(f"[PTT] Recorded ~{total_time:.1f}s of audio")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(audio.tobytes())

    return tmp.name

def wants_screen_description(lower: str) -> bool:
    if "screen" not in lower:
        return False

    # Common phrasings you use
    triggers = [
        "what do you see",
        "what do you see on my screen",
        "what's on my screen",
        "whats on my screen",
        "what am i looking at",
        "look at my screen",
        "see this on my screen",
        "can you see this",
        "can you see my screen",
        "analyze my screen",
        "check my screen",
    ]

    for t in triggers:
        if t in lower:
            return True

    # if it's clearly a question about the screen
    if "?" in lower and "screen" in lower:
        return True

    return False

def main():
    # Don't print full API keys
    eleven = os.getenv("ELEVENLABS_API_KEY") or ""
    openai_key = os.getenv("OPENAI_API_KEY") or ""
    print("Loaded ELEVENLABS key:", (eleven[:6] + "…" if eleven else "NOT SET"))
    print("Loaded OPENAI key:", (openai_key[:6] + "…" if openai_key else "NOT SET"))

    print("=== BlueBus Assistant Started ===")
    keys_label = " / ".join(k.upper() for k in PTT_KEYS)
    print(f"Hold {keys_label} to talk from ANY window.")
    print("Say 'quit' / 'exit' / 'stop' to end.\n")

    # Load past conversation so BlueBus remembers previous sessions
    history = load_persisted_history()

    # Shared state for the PTT handler
    state = {
        "busy": False,
        "history": history,
        "lock": threading.Lock(),
        "screen_question_mode": False
    }

    def is_web_info_question(text: str) -> bool:
        t = text.lower().strip()

        local_keywords = [
            "look at my screen",
            "what's on my screen",
            "whats on my screen",
            "what am i looking at",
            "screen note this",
            "remember this screen",
            "analyze my screen",
            "open spotify",
            "open steam",
            "open chrome",
            "open vs code",
        ]
        if any(kw in t for kw in local_keywords):
            return False

        # Generic "info" question patterns
        info_phrases = [
            "what is ", "what's ", "whats ",
            "who is ", "who was ",
            "tell me about ",
            "explain ",
            "how does ", "how do i ",
            "latest ", "current ", "right now",
            "today", "yesterday", "tonight", "this morning", "last night",
            "release date", "patch notes", "update",
            "news", "headline",
            "price of", "stock", "market cap",
            "weather", "forecast",
            "score", "final score", "who won",
        ]

        return any(p in t for p in info_phrases)

    def process_one_utterance():
        """
        This runs in a background thread when PTT is pressed.
        It handles:
        - Recording while key held
        - Transcribing
        - LLM response
        - Commands
        - TTS with enter interrupt
        """
        try:
            audio_path = record_audio_ptt()
            if not audio_path:
                return

            user_text = transcribe_audio(audio_path)
            try:
                os.remove(audio_path)
            except Exception:
                pass

            if not user_text or not user_text.strip():
                print("[STT] Empty / no speech recognized.")
                return

            print("\nYou:", user_text)
            lower = user_text.strip().lower()

            # --- LIVE WEB INFO DETECTION ---
            if is_web_info_question(lower):
                answer = ask_with_web_search(user_text)
                print("\nBlueBus (web):", answer, "\n")

                if USE_TTS:
                    tts_text = prepare_spoken_reply(answer)
                    speak_with_enter_interrupt(tts_text)

                return

            # --- Direct voice command about the screen (no F8) ---
            if wants_screen_description(lower):
                print("[Vision] Capturing screen and analyzing (voice command)...")
                answer, _ = analyze_screen(question=user_text, save=False)
                print("\nBlueBus (screen):", answer, "\n")

                if USE_TTS:
                    tts_text = prepare_spoken_reply(answer)
                    if len(tts_text) > MAX_TTS_CHARS:
                        tts_text = tts_text[:MAX_TTS_CHARS] + "..."
                    try:
                        speak_with_enter_interrupt(tts_text)
                    except Exception as e:
                        print("[TTS ERROR]", e)

                return

            # --- If F8 armed "screen question mode", answer using vision instead of chat ---
            if state.get("screen_question_mode"):
                state["screen_question_mode"] = False  # one-shot

                print("[Vision] Answering your question about the current screen...")
                answer, _ = analyze_screen(question=user_text, save=False)
                print("\nBlueBus (screen Q):", answer, "\n")

                if USE_TTS:
                    tts_text = prepare_spoken_reply(answer)
                    if len(tts_text) > MAX_TTS_CHARS:
                        tts_text = tts_text[:MAX_TTS_CHARS] + "..."
                    try:
                        speak_with_enter_interrupt(tts_text)
                    except Exception as e:
                        print("[TTS ERROR]", e)

                return

            # --- SCREEN NOTE THIS ---
            if "screen note this" in lower or "remember this screen" in lower:
                print("[Vision] Screen note requested...")
                summary, img_path = analyze_screen(
                    question=(
                        "Summarize the important information on this screen in 1–2 sentences, "
                        "as a note Saad would want to remember later."
                    ),
                    save=True,
                )

                print("\nBlueBus (screen note):", summary, "\n")

                memory_text = f"{summary} (screenshot: {img_path})" if img_path else summary
                add_memory(memory_text)
                add_vector_memory(memory_text)

                if USE_TTS:
                    ack = "Got you. I saved a note about this screen."
                    try:
                        speak_with_enter_interrupt(ack)
                    except Exception as e:
                        print("[TTS ERROR]", e)

                return

            # --- LOOK AT MY SCREEN / WHAT AM I LOOKING AT ---
            if (
                    "look at my screen" in lower
                    or "what's on my screen" in lower
                    or "whats on my screen" in lower
                    or "what am i looking at" in lower
                    or "analyze my screen" in lower
            ):
                print("[Vision] Capturing screen and analyzing...")
                answer, _ = analyze_screen(question=user_text, save=False)
                print("\nBlueBus (screen):", answer, "\n")

                if USE_TTS:
                    tts_text = prepare_spoken_reply(answer)
                    if len(tts_text) > MAX_TTS_CHARS:
                        tts_text = tts_text[:MAX_TTS_CHARS] + "..."
                    try:
                        speak_with_enter_interrupt(tts_text)
                    except Exception as e:
                        print("[TTS ERROR]", e)

                return

            # --- Quit / Exit ---
            if lower in ("quit", "exit", "stop"):
                print("BlueBus shutting down. Bye.")
                os._exit(0)

            # --- Normal brain call (GPT-5.1) ---
            reply, new_history, actions = think(user_text, state["history"])
            state["history"] = new_history

            print("\nBlueBus:", reply, "\n")

            if isinstance(actions, list):
                for action in actions:
                    handle_command(action)
            else:
                handle_command(actions)

            if USE_TTS:
                tts_text = prepare_spoken_reply(reply)
                speak_with_enter_interrupt(tts_text)

            save_persisted_history(state["history"])

        finally:
            with state["lock"]:
                state["busy"] = False

    def process_screen_hotkey():
        """
        Called when SCREEN_KEY is pressed.
        Arms 'screen question mode': next F9 utterance will be a question
        about the current screen.
        """
        try:
            # Set the mode flag
            state["screen_question_mode"] = True
            print("[Vision] Screen question mode armed. Press F9 and ask about this screen.")

            if USE_TTS:
                try:
                    speak_with_enter_interrupt("")
                except Exception as e:
                    print("[TTS ERROR]", e)
        finally:
            # free the busy flag
            with state["lock"]:
                state["busy"] = False

    def on_screen_press(event):
        with state["lock"]:
            if state["busy"]:
                return
            state["busy"] = True

        worker = threading.Thread(target=process_screen_hotkey, daemon=True)
        worker.start()


    def on_ptt_press():
        """
        Keyboard callback when a PTT key is pressed.
        Starts a new worker thread if not already busy.
        """
        with state["lock"]:
            if state["busy"]:
                # Already recording / thinking / speaking, ignore extra presses
                return
            state["busy"] = True

        worker = threading.Thread(target=process_one_utterance, daemon=True)
        worker.start()

    # Register global PTT and screen hotkeys
    for key in PTT_KEYS:
        keyboard.add_hotkey(key, on_ptt_press)

    keyboard.on_press_key(SCREEN_KEY, on_screen_press)

    print("[System] Global PTT handler registered.")
    print(f"[System] Screen-inspect hotkey: {SCREEN_KEY.upper()}")


    # Global Enter: stop TTS if it's speaking
    def on_enter_press(event):
        tts_stop_event.set()

    keyboard.on_press_key("+", on_enter_press)

    print("[System] Global PTT handler registered.")
    print("[System] Global Enter-to-stop-TTS registered.")
    print("[System] Minimize this window and keep it running.\n")


    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Exiting...")


if __name__ == "__main__":
    main()
