import os
import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from datetime import datetime



from semantic_memory import retrieve_memories, add_vector_memory

load_dotenv()  # <-- make sure .env is loaded before we read OPENAI_API_KEY

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# Load system prompt from an external file
def load_system_prompt() -> str:
    prompt_path = Path(__file__).parent / "system_prompt.txt"
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print("[ERROR] Failed to load system prompt:", e)
        return "loaded system prompt"

SYSTEM_PROMPT = load_system_prompt()
print("[DEBUG] System prompt loaded. Length:", len(SYSTEM_PROMPT))

HISTORY_DIR = Path(r"J:\BlueBus")
HISTORY_FILE = HISTORY_DIR / "chat_history.json"
MEMORY_DIR = Path(r"J:\BlueBus")
MEMORY_FILE = MEMORY_DIR / "memory.json"

MAX_HISTORY_MESSAGES = 40  # total messages (user+assistant), keep it bounded


def load_persisted_history() -> list[dict]:
    """
    Load past user/assistant messages from J:\BlueBus\chat_history.json.
    Does NOT include system messages.
    """
    try:
        if HISTORY_FILE.exists():
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                # basic sanity: only keep messages with role/content
                msgs = [
                    m for m in data
                    if isinstance(m, dict)
                    and "role" in m
                    and "content" in m
                    and m["role"] in ["user", "assistant"]
                ]
                return msgs[-MAX_HISTORY_MESSAGES:]
    except Exception as e:
        print("[History] Failed to load history:", e)

    return []

def load_memories() -> list[str]:
    """
    Load permanent memory notes from memory.json.
    """
    try:
        if MEMORY_FILE.exists():
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return [str(x) for x in data]
    except Exception as e:
        print("[Memory] Failed to load memories:", e)

    return []

def add_memory(note: str):
    """
    Append a new memory note to memory.json.
    """
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)

    memories = load_memories()
    note = note.strip()
    if note and note not in memories:
        memories.append(note)

    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(memories, f, ensure_ascii=False, indent=2)
        print(f"[Memory] Added memory: {note}")
    except Exception as e:
        print("[Memory] Failed to save memory:", e)


def save_persisted_history(history: list[dict]):
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        msgs_to_save = [
            m for m in history
            if m.get("role") in ["user", "assistant"]
        ][-MAX_HISTORY_MESSAGES:]
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(msgs_to_save, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("[History] Failed to save history:", e)


def parse_action_from_reply(reply_text: str):
    start_tag = "[ACTION_JSON]"
    end_tag = "[/ACTION_JSON]"

    actions: list[dict] = []
    visible_parts: list[str] = []
    idx = 0
    n = len(reply_text)

    while True:
        start = reply_text.find(start_tag, idx)
        if start == -1:
            # no more blocks
            visible_parts.append(reply_text[idx:])
            break

        # text before this block is visible output
        visible_parts.append(reply_text[idx:start])

        end = reply_text.find(end_tag, start)
        if end == -1:
            # malformed (no closing tag) -> treat the rest as visible
            visible_parts.append(reply_text[start:])
            break

        json_str = reply_text[start + len(start_tag):end].strip()
        try:
            action = json.loads(json_str)
            if isinstance(action, dict):
                actions.append(action)
        except json.JSONDecodeError:
            # ignore malformed action
            pass

        idx = end + len(end_tag)

    visible = "".join(visible_parts).strip()
    return visible, actions


def extract_memory_from_reply(reply: str) -> str:
    reply = reply.lower()
    if "<memory>" in reply and "</memory>" in reply:
        start = reply.index("<memory>") + len("<memory>")
        end = reply.index("</memory>")
        return reply[start:end].strip()
    return ""


def think(user_text: str, history: list[dict]):
    # === 1. Retrieve relevant vector memories ===
    semantic_hits = retrieve_memories(user_text)
    memory_block = "\n".join(f"- {m}" for m in semantic_hits)

    # === 2. Load simple JSON memories ===
    memories = load_memories()

    # === 3. Build messages in correct order ===
    today_str = datetime.now().strftime("%B %d, %Y")

    messages = [
        {"role": "system", "content": f"Today is {today_str}."},
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": f"Relevant recalled memories:\n{memory_block}"},
        {"role": "system", "content": f"Long-term memories: {json.dumps(memories)}"},
    ] + history + [
        {"role": "user", "content": user_text}
    ]


    # === 4. Ask model ===
    response = client.chat.completions.create(
        model="gpt-5.1",
        messages=messages,
        temperature=1.5,
    )

    full_content = response.choices[0].message.content

    # === 5. Detect memory-writing <memory> blocks ===
    note = extract_memory_from_reply(full_content)
    if note:
        add_memory(note)
        add_vector_memory(note)

    # === 6. Update conversational history ===
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": full_content})

    # === 7. Extract tool calls ===
    visible_reply, actions = parse_action_from_reply(full_content)
    return visible_reply, history, actions


def ask_with_web_search(prompt: str) -> str:
    resp = client.responses.create(
        model="gpt-5.1",
        tools=[{"type": "web_search_preview"}],
        input=prompt,
    )

    # Extract the final text output (o4 returns clean text)
    try:
        return resp.output_text
    except Exception:
        return str(resp)


