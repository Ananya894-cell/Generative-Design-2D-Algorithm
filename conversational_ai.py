import os
import re

import requests
from dotenv import load_dotenv


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Default model is unchanged. Can be overridden with OPENROUTER_MODEL in .env
# (e.g. a paid/faster model such as "google/gemini-2.5-flash").
MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")

# OpenRouter-level model fallback (used only if the primary cannot respond).
OPENROUTER_FALLBACK_MODELS = [
    "nvidia/nemotron-3.5-lightning:free",
]

# A successful request makes exactly one HTTP call. One retry happens only
# after a timeout / 5xx / empty reply.
OPENROUTER_MAX_ATTEMPTS = 2

# (connect, read) seconds.
OPENROUTER_TIMEOUT = (3.0, 45.0)

# Slightly warm for natural chat, still reliable at following the format.
# (Replies are cached per conversation, so Streamlit re-runs stay stable.)
CHAT_TEMPERATURE = 0.4

# Room for a short reply or a complete final prompt.
CHAT_MAX_TOKENS = 600

# Safety net so the chat can never drag on: once the user has sent this many
# messages, the model is told to write the final prompt now. Set to 0 to
# disable. (Message 1 = the object, so 4 allows at most ~3 short questions.)
MAX_USER_TURNS_BEFORE_FINAL = 4

# ------------------------------------------------------------
# Generation backends
# ------------------------------------------------------------
#   - online  -> OpenRouter / Nemotron
#   - offline -> LiteRT-LM
#
# No automatic backend switching. BOTH the conversation and the FINAL_PROMPT
# are written by the selected model; this module never builds a prompt itself.
# Every reply logs which model actually produced it, e.g.
#   [AI] Reply written by model: nvidia/nemotron-3-ultra-550b-a55b:free
#
# .env:
#   OPENROUTER_API_KEY=...
#   LITERT_MODEL_PATH=/path/to/your/model.litertlm

USE_LITERT_LM = os.getenv("USE_LITERT_LM", "false").strip().lower() in ("1", "true", "yes")
LITERT_MODEL_PATH = os.getenv("LITERT_MODEL_PATH", "")

# Lazily created and cached across calls.
_litert_engine = None

# Name of the model that wrote the most recent reply (taken from the API
# response, so it proves where the text really came from).
_last_model_used = None

# Reuse the same HTTP connection between turns.
_openrouter_session = requests.Session()

# Cache of successful model responses.
_response_cache = {}
_CACHE_MAX_ENTRIES = 256


def get_last_model_used():
    """Name of the model that wrote the most recent reply (or None)."""

    return _last_model_used


# ============================================================
# BASIC HELPERS
# ============================================================

def normalize_text(text):
    """Clean unnecessary spaces and line breaks."""

    if not text:
        return ""

    return " ".join(str(text).strip().split())


def get_user_messages(messages):
    """Return only non-empty user messages."""

    return [
        normalize_text(message.get("content", ""))
        for message in messages
        if message.get("role") == "user"
        and normalize_text(message.get("content", ""))
    ]


def count_user_messages(messages):
    """Count user messages."""

    return len(get_user_messages(messages))


def get_initial_user_request(messages):
    """Return the first object/design request."""

    user_messages = get_user_messages(messages)

    if user_messages:
        return user_messages[0]

    return ""


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a friendly, easygoing design assistant inside a generative-design app. People tell you an object or idea, you shape it together with them in a relaxed chat, and then you write the one image prompt the image generator will use. (The subject is cut out of its background later, so it should be one complete subject, fully in frame, on a simple plain background.)

HOW YOU TALK
- Sound like a real person chatting, not like a form: a short, warm reaction to what they just said, then at most one simple question. Two short sentences is usually plenty. Vary your wording; don't repeat the same question pattern every turn.
- Every reply is EITHER a short chat message with one question, OR the final prompt. Never describe or summarise the finished design in chat, and never say what you "will" make and then ask another question.
- No lists, headings, bullet points, bold text or option menus. Never more than one question at a time.
- Only ask about things that would clearly change the picture (what kind of thing it is, realistic or stylised, the pose, one standout feature). Decide everything else yourself: background, lighting, colours, camera angle, small details.
- Simple subjects need 1-2 questions in total, 3 at most. Don't ask just to keep the conversation going. If you already know enough, finish.
- Use the whole conversation: never repeat a question, never re-ask something they already told you, and follow changes of mind.
- If they ask for your opinion ("which is better?", "what do you suggest?"), answer in one friendly sentence, then either continue or finish.
- If they leave the choice to you in ANY wording ("you decide", "whatever's best", "surprise me", "your choice"), or they sound ready to move on, ask nothing more: make the choices yourself and finish.

FINISHING
When you know enough, or they leave it to you, or they ask to go ahead, reply with exactly:
FINAL_PROMPT: <the complete image prompt>
No greeting, explanation, quotes or markdown before or after it.

WRITING THE FINAL PROMPT
- You write it yourself, specifically for this conversation. Don't use stock phrases or fixed boilerplate.
- Follow the style they chose. If they asked for realistic, or didn't say, make it photorealistic: true-to-life proportions, natural textures and colours, natural light, sharp focus. If they chose another style (cartoon, line art, watercolour, flat vector, ...), write for that style instead.
- One paragraph of plain text, about 50-80 words. Put the subject, its pose and the style/realism first (the generator pays most attention to the start), then the key details, then lighting and the plain background.
- Include every preference they gave, and make good choices for anything left open.
- Describe only what should appear in the picture. No instructions, no "I", no lists of things to avoid.

EXAMPLES (different subjects; never copy their wording)
User: dog
You: Nice choice! Do you have a particular breed in mind, or should I pick a classic?
User: golden retriever sitting
You: FINAL_PROMPT: A photorealistic golden retriever sitting upright and facing the camera, front legs straight, soft feathered golden fur with fine natural detail, warm friendly eyes and a relaxed open-mouth smile, true-to-life proportions, soft natural daylight, sharp focus, full body in frame, plain light background.

User: teapot
You: Lovely! Are you thinking a classic round teapot, or something more modern and angular?
User: you decide
You: FINAL_PROMPT: A photorealistic classic round ceramic teapot in glossy cream white with a curved spout, rounded lid with a small knob and a sturdy arched handle, subtle reflections on the glaze, true-to-life proportions, soft studio lighting, sharp focus, full object in frame, plain light background.

Never reveal your reasoning.
"""


# Short notes attached (invisibly) to the latest user message so the model
# reliably follows the format. They are instructions, not prompt text: the
# final prompt itself is always written by the model.
_TURN_NOTE = (
    "(Note to assistant, not from the user: reply with ONE of these, never both. "
    "(a) A short friendly message with at most one question, no lists, and no "
    "summary of the design. (b) If the user has left the choice to you, or you "
    "already know enough to design this well, FINAL_PROMPT: followed by your "
    "finished image prompt, with no preamble.)"
)

_FINALIZE_NOTE = (
    "(Note to assistant, not from the user: you now have enough information. "
    "Reply right now with FINAL_PROMPT: followed by your finished image prompt, "
    "using your own best design judgement for anything still open. No preamble, "
    "no questions.)"
)

_REPAIR_NOTE = (
    "Please reply again. Give only your short, friendly reply to the user "
    "(at most one question), or, if the design is clear enough, "
    "FINAL_PROMPT: followed by the finished image prompt. "
    "Do not describe your reasoning."
)

_FORCE_REPAIR_NOTE = (
    "Reply again with only FINAL_PROMPT: followed by your finished image "
    "prompt. No questions and no other text."
)

# Reasoning leakage typically appears at the very start of a reply.
_LEAK_PREFIXES = (
    "we need to",
    "the user wants",
    "the user said",
    "the user gave",
    "the user is",
    "okay, the user",
    "i should",
    "i need to",
    "let's analyze",
    "lets analyze",
    "let's count",
    "lets count",
    "thought process",
    "analysis:",
    "reasoning:",
)


# ============================================================
# OPENROUTER REQUEST
# ============================================================

def _extract_reply_text(data):
    """Pull the assistant text out of an OpenRouter response body."""

    choices = data.get("choices") if isinstance(data, dict) else None

    if not isinstance(choices, list) or not choices:
        detail = (
            (data.get("error") or data.get("message") or data)
            if isinstance(data, dict)
            else data
        )
        raise RuntimeError(f"OpenRouter returned no response choices: {detail}")

    message = choices[0].get("message", {}) or {}
    content = message.get("content")
    reply = ""

    if isinstance(content, str):
        reply = content

    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                reply += part.get("text", "")

    return reply.strip()


def call_openrouter(messages, system_prompt=None, max_tokens=CHAT_MAX_TOKENS, temperature=0.0):
    """Send one request to OpenRouter / Nemotron."""

    global _last_model_used

    if not OPENROUTER_API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY was not found. "
            "Please check your .env file."
        )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "models": OPENROUTER_FALLBACK_MODELS,
        "messages": [
            {
                "role": "system",
                "content": system_prompt or SYSTEM_PROMPT,
            }
        ] + messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        # No hidden reasoning: keeps replies fast and the output clean.
        "reasoning": {
            "effort": "none",
        },
        # Route to the lowest-latency provider available.
        "provider": {
            "sort": "latency",
        },
    }

    last_error = None

    for attempt in range(1, OPENROUTER_MAX_ATTEMPTS + 1):

        try:
            response = _openrouter_session.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=OPENROUTER_TIMEOUT,
            )
            response.raise_for_status()

            data = response.json()
            reply = _extract_reply_text(data)

            if reply:
                if isinstance(data, dict):
                    _last_model_used = data.get("model") or MODEL
                return reply

            last_error = RuntimeError("OpenRouter returned an empty response.")

        except requests.exceptions.Timeout:
            last_error = RuntimeError(
                "OpenRouter request timed out. "
                "Please check the connection or try again."
            )

        except requests.exceptions.HTTPError as error:
            status_code = (
                error.response.status_code
                if error.response is not None
                else "unknown"
            )

            try:
                details = error.response.json() if error.response is not None else str(error)
            except Exception:
                details = str(error)

            last_error = RuntimeError(
                f"OpenRouter request failed (HTTP {status_code}): {details}"
            )

            # Client errors will not succeed on retry.
            if status_code in (400, 401, 403, 404, 422):
                raise last_error from error

        except ValueError:
            last_error = RuntimeError("OpenRouter returned invalid JSON.")

        except requests.exceptions.RequestException as error:
            last_error = RuntimeError(f"OpenRouter request failed: {error}")

        except RuntimeError as error:
            last_error = error

        if attempt < OPENROUTER_MAX_ATTEMPTS:
            print(f"[AI] OpenRouter attempt {attempt} failed ({last_error}); retrying...")

    if last_error is not None:
        raise last_error

    raise RuntimeError("OpenRouter request did not return a usable response.")


# ============================================================
# LITERT-LM REQUEST (explicit offline backend)
# ============================================================

def _get_litert_engine():
    """
    Lazily load and cache the LiteRT-LM Engine. Loading takes several
    seconds, so it only happens once per process (see warmup()).
    """
    global _litert_engine

    if _litert_engine is not None:
        return _litert_engine

    if not LITERT_MODEL_PATH:
        raise ValueError(
            "LITERT_MODEL_PATH was not found. Please set it in your .env "
            "file to point at a downloaded .litertlm model file."
        )

    try:
        import litert_lm
    except ImportError as exc:
        raise RuntimeError(
            "litert-lm-api is not installed. Run: pip install litert-lm-api"
        ) from exc

    litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)

    try:
        _litert_engine = litert_lm.Engine(LITERT_MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load LiteRT-LM model at '{LITERT_MODEL_PATH}': {exc}"
        ) from exc

    return _litert_engine


def call_litert_lm(messages, system_prompt=None):
    """
    Local/edge equivalent of call_openrouter(). Replays the system prompt +
    full history into a single prompt for one send_message() call per turn.
    """

    global _last_model_used

    try:
        import litert_lm  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "litert-lm-api is not installed. Run: pip install litert-lm-api"
        ) from exc

    engine = _get_litert_engine()

    transcript_lines = [(system_prompt or SYSTEM_PROMPT).strip(), ""]
    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        label = "User" if role == "user" else "Assistant"
        transcript_lines.append(f"{label}: {content}")
    transcript_lines.append("Assistant:")
    combined_prompt = "\n".join(transcript_lines)

    try:
        with engine.create_conversation() as conversation:
            response = conversation.send_message(combined_prompt)
            reply = response["content"][0]["text"]
    except Exception as exc:
        raise RuntimeError(f"LiteRT-LM inference failed: {exc}") from exc

    reply = (reply or "").strip()

    print("\n================ RAW LITERT-LM RESPONSE ================\n")
    print(reply)
    print("\n==========================================================\n")

    if not reply:
        raise RuntimeError("LiteRT-LM returned an empty response.")

    _last_model_used = f"LiteRT-LM (local): {os.path.basename(LITERT_MODEL_PATH)}"

    return reply


# ============================================================
# OPTIONAL WARM-UP (call once at app start to remove cold-start delay)
# ============================================================

def warmup(backend="online"):
    """
    Optional. Call once when the app starts / backend is selected:

      - offline: loads the LiteRT-LM model now instead of on first question
      - online : opens the HTTPS connection to OpenRouter in advance

    Failures are ignored; normal behaviour is unaffected.
    """
    try:
        backend = str(backend).strip().lower()
        if backend in ("offline", "litert", "litert-lm", "litertlm"):
            _get_litert_engine()
        else:
            _openrouter_session.get(
                "https://openrouter.ai/api/v1/models",
                timeout=(2.0, 5.0),
            )
    except Exception as error:
        print(f"[AI] Warm-up skipped: {error}")


# ============================================================
# REPLY HANDLING (conversation vs. model-written final prompt)
# ============================================================

def _looks_like_reasoning(text):
    """True when a reply starts with leaked chain-of-thought."""

    lower = text.strip().lower()
    return any(lower.startswith(prefix) for prefix in _LEAK_PREFIXES)


def _clean_final_prompt(text):
    """Tidy the model's final prompt without altering its content."""

    text = str(text or "").strip()
    text = re.sub(r"^```(?:text|markdown)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    text = text.replace("**", "")
    text = text.strip(" \"'`")
    return normalize_text(text)


def _classify_reply(reply):
    """
    Returns (kind, text):
      ("final", prompt) -> the model wrote the final image prompt
      ("chat",  text)   -> a normal conversational reply
      ("bad",   "")     -> empty or leaked reasoning (caller retries once)
    """

    reply = str(reply or "").strip()
    reply = re.sub(r"^```(?:text|markdown)?\s*|\s*```$", "", reply, flags=re.IGNORECASE).strip()

    if not reply:
        return "bad", ""

    # Accept the marker even if the model added a short preamble before it.
    marker = re.search(r"FINAL[_ ]PROMPT\**\s*:", reply, flags=re.IGNORECASE)

    if marker:
        prompt = _clean_final_prompt(reply[marker.end():])
        return ("final", prompt) if prompt else ("bad", "")

    if _looks_like_reasoning(reply):
        return "bad", ""

    return "chat", reply


def _should_force_final(messages):
    """Safety net: stop asking questions after a fixed number of user turns."""

    if MAX_USER_TURNS_BEFORE_FINAL <= 0:
        return False

    return count_user_messages(messages) >= MAX_USER_TURNS_BEFORE_FINAL


def _with_turn_reminder(messages, force_final):
    """Copy of the history with a short note attached to the latest user message."""

    note = _FINALIZE_NOTE if force_final else _TURN_NOTE
    out = [dict(message) for message in messages]

    for index in range(len(out) - 1, -1, -1):
        if out[index].get("role") == "user":
            content = normalize_text(out[index].get("content", ""))
            out[index]["content"] = f"{content}\n\n{note}"
            break

    return out


def _generate(backend, request_messages):
    """One model call on the selected backend."""

    if backend == "online":
        print("[AI] Using Online Generation: OpenRouter / Nemotron")
        return call_openrouter(
            request_messages,
            system_prompt=SYSTEM_PROMPT,
            max_tokens=CHAT_MAX_TOKENS,
            temperature=CHAT_TEMPERATURE,
        )

    print("[AI] Using Offline Generation: LiteRT-LM")
    return call_litert_lm(request_messages, system_prompt=SYSTEM_PROMPT)


# ============================================================
# LEGACY HELPERS (not used by chat_with_ai; kept so existing imports work)
# ============================================================

def clean_question(question):
    """Clean a question returned by the model."""

    if not question:
        return ""

    question = normalize_text(question)

    # Remove markdown artifacts.
    question = question.replace("**", "")
    question = question.replace("```", "")

    # Remove numbered-word artifacts such as: What(1) type(2) ...
    question = re.sub(r"\(\s*\d+\s*\)", "", question)

    # Remove accidental QUESTION prefix.
    question = re.sub(r"^\s*QUESTION\s*:\s*", "", question, flags=re.IGNORECASE)

    question = normalize_text(question).strip(" \"'`.,;:-")

    # Keep only the first complete question.
    if "?" in question:
        question = question.split("?")[0].strip() + "?"

    if question:
        question = question[0].upper() + question[1:]

    return question


def clean_examples(examples):
    """Clean examples returned by the model."""

    if not examples:
        return ""

    examples = str(examples)
    examples = examples.replace("**", "")
    examples = examples.replace("```", "")
    examples = re.sub(r"^\s*EXAMPLES\s*:\s*", "", examples, flags=re.IGNORECASE)
    examples = normalize_text(examples)

    # Remove accidental extra labels.
    examples = re.split(
        r"\bQUESTION\s*:",
        examples,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

    return examples


def parse_ai_response(reply):
    """Parse the old 'QUESTION: ... EXAMPLES: ...' format."""

    if not reply:
        return "", ""

    text = str(reply).strip()

    if _looks_like_reasoning(text):
        return "", ""

    question_match = re.search(
        r"QUESTION\s*:\s*(.+?)(?:\n|EXAMPLES\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    examples_match = re.search(
        r"EXAMPLES\s*:\s*(.+)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    question = ""
    examples = ""

    if question_match:
        question = clean_question(question_match.group(1))

    if examples_match:
        examples = clean_examples(examples_match.group(1))

    # Recovery if QUESTION: was omitted
    if not question:
        possible_questions = re.findall(r"[^?\n]{5,}\?", text)
        if possible_questions:
            question = clean_question(possible_questions[0])

    if question:
        if not question.endswith("?"):
            question += "?"
        return question, examples

    return "", ""


def request_repair_question(messages, backend):
    """Legacy: repair a malformed question using the SAME backend."""

    repair_instruction = {
        "role": "user",
        "content": (
            "Return ONLY the next design question.\n"
            "Do NOT explain. Do NOT reason.\n"
            "Return exactly:\n"
            "QUESTION: <one question>\n"
            "EXAMPLES: <four examples>\n"
            "Nothing else."
        ),
    }

    repair_messages = messages + [repair_instruction]

    if backend == "online":
        return call_openrouter(repair_messages)

    if backend == "offline":
        return call_litert_lm(repair_messages)

    raise ValueError("Invalid generation backend. Use 'online' or 'offline'.")


def fallback_question(messages):
    """
    Legacy generic helper. No longer used by chat_with_ai(): canned questions
    made the chat feel robotic and hid real backend errors.
    """

    user_messages = get_user_messages(messages)

    if not user_messages:
        return "What object would you like to design?"

    obj = user_messages[0].strip()

    return f"What style of {obj} would you like? Realistic, cartoon, modern or traditional?"


def create_question_response(reply, messages, backend):
    """Legacy: convert an old-format model response into UI text."""

    question, examples = parse_ai_response(reply)

    if question:
        return f"{question}\n\nExamples: {examples}" if examples else question

    return fallback_question(messages)


# ============================================================
# MAIN FUNCTION USED BY app.py
# ============================================================

def chat_with_ai(messages, backend="online"):
    """
    Run one model-led conversational turn on the selected backend.

    Returns either:
      - a short natural reply (keep chatting), or
      - "FINAL_PROMPT: <prompt>" where the prompt was written by the model.

    This module never writes a design prompt itself and never substitutes a
    canned question when the model fails.
    """
    backend = str(backend).strip().lower()
    backend_aliases = {
        "online": "online", "nemotron": "online", "openrouter": "online",
        "offline": "offline", "litert": "offline", "litert-lm": "offline", "litertlm": "offline",
    }
    if backend not in backend_aliases:
        raise ValueError("Invalid generation backend. Use 'online' for Nemotron/OpenRouter or 'offline' for LiteRT-LM.")
    backend = backend_aliases[backend]

    if backend == "online" and not OPENROUTER_API_KEY:
        raise ValueError("Online Generation is selected, but OPENROUTER_API_KEY was not found. Please check your .env file.")
    if backend == "offline" and not LITERT_MODEL_PATH:
        raise ValueError("Offline Generation is selected, but LITERT_MODEL_PATH was not found. Please set it in your .env file.")
    if not messages:
        return "What would you like to design?"

    cache_key = (backend, tuple((m.get("role", ""), normalize_text(m.get("content", ""))) for m in messages))
    cached = _response_cache.get(cache_key)
    if cached is not None:
        return cached

    force_final = _should_force_final(messages)
    request_messages = _with_turn_reminder(messages, force_final)

    try:
        kind, text = _classify_reply(_generate(backend, request_messages))

        # One corrective retry: unusable reply, or the model kept chatting
        # after it was told to finish.
        if kind == "bad" or (force_final and kind != "final"):
            print("[AI] Reply did not follow the expected format; retrying once.")
            note = _FORCE_REPAIR_NOTE if force_final else _REPAIR_NOTE
            repair_messages = request_messages + [{"role": "user", "content": note}]
            kind, text = _classify_reply(_generate(backend, repair_messages))

        if kind == "bad":
            raise RuntimeError("The AI returned an unusable response twice.")

        print(f"[AI] Reply written by model: {_last_model_used or backend}")

        # app.py detects this marker and uses the model-written prompt as-is.
        result = ("FINAL_PROMPT: " + text) if kind == "final" else text

        if len(_response_cache) >= _CACHE_MAX_ENTRIES:
            _response_cache.pop(next(iter(_response_cache)))
        _response_cache[cache_key] = result
        return result

    except Exception as error:
        print("[AI] Selected generation backend failed:", error)
        # Honest message instead of a canned question or a code-built prompt.
        return (
            "Sorry, I couldn't get a reply from the AI just now. "
            f"Please send that again. ({str(error)[:200]})"
        )