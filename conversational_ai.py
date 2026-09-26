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

# Normal successful requests make exactly one HTTP request.
OPENROUTER_MAX_ATTEMPTS = 1

# ------------------------------------------------------------
# Generation backends
# ------------------------------------------------------------
#   - online  -> OpenRouter / Nemotron
#   - offline -> LiteRT-LM
#
# No automatic backend switching. FINAL_PROMPT generation
# (build_final_prompt) stays local/deterministic.
#
# .env:
#   OPENROUTER_API_KEY=...
#   LITERT_MODEL_PATH=/path/to/your/model.litertlm

USE_LITERT_LM = os.getenv("USE_LITERT_LM", "false").strip().lower() in ("1", "true", "yes")
LITERT_MODEL_PATH = os.getenv("LITERT_MODEL_PATH", "")

# Lazily created and cached across calls.
_litert_engine = None

# Reuse the same HTTP connection between turns.
_openrouter_session = requests.Session()

# Cache of successful model responses (temperature is 0, so identical
# input gives identical output). Avoids repeated latency on UI re-runs.
_response_cache = {}
_CACHE_MAX_ENTRIES = 256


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
# SYSTEM PROMPT (condensed: same rules, far fewer tokens)
# ============================================================

SYSTEM_PROMPT = """
You are the AI Design Assistant inside a 2D generative-design application.
The user wants to design ONE physical object. It can be ANY normal physical
object (vehicle, furniture, building, plant, tool, container, machine,
appliance, decorative, household, outdoor, industrial, animal, etc.).
Objects are never limited to examples; understand the actual object requested.

PURPOSE
The design is later sent to an image generator and processed for silhouette
extraction, contour extraction and 2D generative material-layout
optimization. Ask mainly about characteristics that affect the object's
visible geometry, structure, proportions, silhouette or major appearance.

GENERALIZATION
For every object (even one never mentioned here):
1. Identify what it is and its category from general world knowledge.
2. Infer its major visible parts.
3. Ask about those visible parts.
4. Give examples appropriate ONLY to that object and that question.
Reason dynamically from the object's structure. Do not copy questions from
other objects.

QUESTIONS MUST BE OBJECT-SPECIFIC
Every question and its examples must fit the current object, the exact
question, and the information the user already gave.
Avoid repeating generic questions ("What overall shape or structure would you
prefer?", "What major visible feature would you like?") and generic examples
(rectangular/rounded/curved/geometric; modern/classic/compact/specialized)
unless they genuinely make sense for that object.

ADAPT TO PREVIOUS ANSWERS
Use the FULL conversation history. Each question must reflect earlier
answers. Example: bicycle -> "What type of bicycle would you like?" ->
"mountain bike" -> ask about suspension style (hardtail, full suspension,
rigid frame). If "road bike" -> ask road-bike frame style (aero, endurance,
racing, classic).

QUESTION SELECTION
Choose the most useful unanswered visible design property, e.g.:
bicycle: type, frame, suspension, wheel size, handlebar.
car: type, body style, roof, exterior feature. truck: type, cab, cargo/bed.
bus: type, body/deck configuration, front style. motorcycle: type, frame,
handlebar, tires. chair: type, backrest, legs/base, armrests. table: type,
top shape, legs/base. sofa: type, backrest, armrest, sectional layout.
bottle: type, body shape, neck, cap. vase: style, body, neck/opening.
house: architectural style, roof, storeys, form. tree: species, canopy,
trunk, branches. lamp: type, shade, base.
These are behavior examples only; for any other object derive questions from
its visible parts.

CONVERSATION RULES
Ask ONLY ONE question at a time: short, complete, grammatically correct,
natural, easy to understand, relevant to the object, useful for visual
generation, and different from previously answered ones. Prefer visible
geometric/structural properties over hidden engineering details. Never ask
for information already supplied.

UNEXPECTED ANSWERS
Accept useful information even if it answers a different property (e.g.
question about body style, user says "red" -> the object is red). Do not
reject, complain, or mechanically repeat the question. Remember it as a
supplied detail and ask another useful unanswered question.

RESPONSE FORMAT
Whenever asking a question, return EXACTLY two lines:
QUESTION: <one short object-specific question>
EXAMPLES: <example 1>, <example 2>, <example 3>, <example 4>
Example:
QUESTION: What cab style would you like for the pickup truck?
EXAMPLES: Regular cab, extended cab, crew cab, single cab
Examples must answer the question directly and not be copied from unrelated
objects.

STRICT OUTPUT RULES
Never number individual words (e.g. What(1) type(2)...).
Never expose reasoning. Never output phrases such as "We need to", "The user
wants", "The user said", "I should", "I need to", "Let's analyze",
"Probably", "Already asked", "Based on the conversation".
No commentary before or after. One question only. No incomplete questions.
Do not repeat answered properties.

QUESTION LIMIT
The application controls conversation length (max three follow-up answers).
Your job is ONLY to output the next object-specific question and four
matching examples. Do NOT generate FINAL_PROMPT, do NOT say requirements are
complete, do NOT generate image-generation instructions.
Only return:
QUESTION: ...
EXAMPLES: ...
"""


# ============================================================
# OPENROUTER REQUEST
# ============================================================

def call_openrouter(messages):
    """Send one question-stage request to OpenRouter / Nemotron."""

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
                "content": SYSTEM_PROMPT,
            }
        ] + messages,
        "temperature": 0.0,
        # One short question + four examples only.
        "max_tokens": 96,
        # No reasoning for this short question stage.
        "reasoning": {
            "effort": "none",
        },
        # Route to the lowest-latency provider available.
        "provider": {
            "sort": "latency",
        },
    }

    last_error = None

    for attempt in range(OPENROUTER_MAX_ATTEMPTS):

        try:
            response = _openrouter_session.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=(2.0, 10.0),
            )
            response.raise_for_status()

            try:
                data = response.json()
            except ValueError as error:
                last_error = RuntimeError(
                    "OpenRouter returned invalid JSON."
                )
                if attempt + 1 >= OPENROUTER_MAX_ATTEMPTS:
                    raise last_error from error
                print("[AI] OpenRouter returned invalid JSON; retrying...")
                continue

            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                detail = data.get("error") or data.get("message") or data
                last_error = RuntimeError(
                    f"OpenRouter returned no response choices: {detail}"
                )
                if attempt + 1 >= OPENROUTER_MAX_ATTEMPTS:
                    raise last_error
                print("[AI] OpenRouter returned no choices; retrying...")
                continue

            message = choices[0].get("message", {})
            reply = ""

            if isinstance(message.get("content"), str):
                reply = message["content"]

            elif isinstance(message.get("content"), list):
                for part in message["content"]:
                    if isinstance(part, dict) and part.get("type") == "text":
                        reply += part.get("text", "")

            reply = reply.strip()

            if reply:
                return reply

            last_error = RuntimeError(
                "OpenRouter returned an empty response."
            )
            if attempt + 1 >= OPENROUTER_MAX_ATTEMPTS:
                raise last_error
            print("[AI] OpenRouter returned an empty response; retrying...")

        except requests.exceptions.Timeout as error:
            last_error = RuntimeError(
                "OpenRouter request timed out. "
                "Please check the connection or try again."
            )
            if attempt + 1 >= OPENROUTER_MAX_ATTEMPTS:
                raise last_error from error
            print("[AI] OpenRouter timed out; retrying...")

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

            if status_code in (400, 401, 403, 404, 422):
                raise last_error from error

            if attempt + 1 >= OPENROUTER_MAX_ATTEMPTS:
                raise last_error from error

            print(f"[AI] OpenRouter HTTP {status_code}; retrying...")

        except requests.exceptions.RequestException as error:
            last_error = RuntimeError(
                f"OpenRouter request failed: {error}"
            )
            if attempt + 1 >= OPENROUTER_MAX_ATTEMPTS:
                raise last_error from error
            print("[AI] OpenRouter request failed; retrying...")

        except RuntimeError:
            if attempt + 1 >= OPENROUTER_MAX_ATTEMPTS:
                raise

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


def call_litert_lm(messages):
    """
    Local/edge equivalent of call_openrouter(). Replays the system prompt +
    full history into a single prompt for one send_message() call per turn.
    """

    try:
        import litert_lm  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "litert-lm-api is not installed. Run: pip install litert-lm-api"
        ) from exc

    engine = _get_litert_engine()

    transcript_lines = [SYSTEM_PROMPT.strip(), ""]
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
# QUESTION CLEANING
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
    question = re.sub(
        r"\(\s*\d+\s*\)",
        "",
        question,
    )

    # Remove accidental QUESTION prefix.
    question = re.sub(
        r"^\s*QUESTION\s*:\s*",
        "",
        question,
        flags=re.IGNORECASE,
    )

    question = question.strip(' "\'`.,;:-')

    # Keep only the first complete question.
    if "?" in question:
        question = question.split("?")[0].strip() + "?"

    if question:
        question = question[0].upper() + question[1:]

    return question


# ============================================================
# EXAMPLE CLEANING
# ============================================================

def clean_examples(examples):
    """Clean examples returned by the model."""

    if not examples:
        return ""

    examples = str(examples)

    examples = examples.replace("**", "")
    examples = examples.replace("```", "")

    examples = re.sub(
        r"^\s*EXAMPLES\s*:\s*",
        "",
        examples,
        flags=re.IGNORECASE,
    )

    examples = normalize_text(examples)

    # Remove accidental extra labels.
    examples = re.split(
        r"\bQUESTION\s*:",
        examples,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

    return examples


# ============================================================
# RESPONSE PARSER
# ============================================================

_FORBIDDEN_PHRASES = [
    "we need to",
    "the user wants",
    "the user said",
    "the user gave",
    "i should",
    "i need to",
    "we should",
    "we have",
    "let's count",
    "lets count",
    "let's analyze",
    "lets analyze",
    "probably need",
    "already asked",
    "thought process",
    "analysis:",
    "reasoning:",
    "based on the conversation",
]


def parse_ai_response(reply):
    """
    Parse:

    QUESTION: ...
    EXAMPLES: ...

    from the model response.
    """

    if not reply:
        return "", ""

    text = str(reply).strip()

    # Reject obvious reasoning leakage
    lower = text.lower()

    if any(phrase in lower for phrase in _FORBIDDEN_PHRASES):
        return "", ""

    # Extract structured output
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
        possible_questions = re.findall(
            r"[^?\n]{5,}\?",
            text,
        )

        if possible_questions:
            question = clean_question(possible_questions[0])

    # If question exists but examples are missing, still return the question.
    if question:

        if not question.endswith("?"):
            question += "?"

        return question, examples

    return "", ""


# ============================================================
# SAME-BACKEND RESPONSE REPAIR
# ============================================================

def request_repair_question(messages, backend):
    """
    Repair a malformed question response using the SAME backend selected
    by the user. It never switches to the other backend.
    """

    repair_instruction = {
        "role": "user",
        "content": (
            "Return ONLY the next design question.\n"
            "Do NOT explain.\n"
            "Do NOT reason.\n"
            "Do NOT describe your thinking.\n"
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

    raise ValueError(
        "Invalid generation backend. Use 'online' or 'offline'."
    )


# ============================================================
# LEGACY DETERMINISTIC QUESTION HELPER
# ============================================================

def fallback_question(messages):
    """
    Legacy deterministic question helper retained for compatibility.

    Generates object-specific questions instead of generic ones.
    """

    user_messages = get_user_messages(messages)

    if not user_messages:
        return (
            "What object would you like to design?\n\n"
            "Examples: Chair, Bicycle, Car, Tree"
        )

    obj = user_messages[0].lower().strip()
    user_count = len(user_messages)

    # -------------------------------
    # Animals
    # -------------------------------

    animal_questions = {
        "dog": [
            ("What breed of dog would you like?",
             "Labrador, German Shepherd, Husky, Golden Retriever"),
            ("What pose should the dog have?",
             "Standing, Sitting, Running, Jumping"),
            ("What ear style would you like?",
             "Pointed, Floppy, Medium, Upright"),
        ],
        "cat": [
            ("What breed of cat would you like?",
             "Persian, Siamese, Maine Coon, Bengal"),
            ("What pose should the cat have?",
             "Standing, Sitting, Walking, Stretching"),
            ("What tail style would you like?",
             "Long, Curved, Straight, Fluffy"),
        ],
        "horse": [
            ("What breed of horse would you like?",
             "Arabian, Mustang, Friesian, Thoroughbred"),
            ("What pose should the horse have?",
             "Standing, Running, Jumping, Grazing"),
            ("What mane style would you like?",
             "Long, Braided, Short, Flowing"),
        ],
        "elephant": [
            ("What type of elephant would you like?",
             "African, Asian, Young, Adult"),
            ("What pose should the elephant have?",
             "Standing, Walking, Trumpeting, Grazing"),
            ("What tusk style would you like?",
             "Long, Short, Curved, No tusks"),
        ],
    }

    # -------------------------------
    # Humans
    # -------------------------------

    human_questions = {
        "woman": [
            ("What pose should the woman have?",
             "Standing, Walking, Sitting, Running"),
            ("What hairstyle would you like?",
             "Long straight, Curly, Ponytail, Short"),
            ("What clothing style would you like?",
             "Casual, Formal, Traditional, Sportswear"),
        ],
        "man": [
            ("What pose should the man have?",
             "Standing, Walking, Sitting, Running"),
            ("What hairstyle would you like?",
             "Short, Medium, Curly, Buzz cut"),
            ("What clothing style would you like?",
             "Casual, Formal, Traditional, Sportswear"),
        ],
    }

    # -------------------------------
    # Vehicles
    # -------------------------------

    vehicle_questions = {
        "car": [
            ("What type of car would you like?",
             "Sedan, SUV, Hatchback, Coupe"),
            ("What body style would you like?",
             "Sporty, Luxury, Compact, Classic"),
            ("What headlight style would you like?",
             "Slim, Round, LED strip, Angular"),
        ],
        "truck": [
            ("What type of truck would you like?",
             "Pickup, Cargo, Dump, Tow"),
            ("What cab style would you like?",
             "Single cab, Crew cab, Extended cab, Double cab"),
            ("What bed style would you like?",
             "Short, Long, Flatbed, Utility"),
        ],
        "bus": [
            ("What type of bus would you like?",
             "City bus, School bus, Coach, Mini bus"),
            ("What roof style would you like?",
             "Flat, Curved, Raised, Double deck"),
            ("What window style would you like?",
             "Large, Panoramic, Sliding, Tinted"),
        ],
        "bicycle": [
            ("What type of bicycle would you like?",
             "Mountain, Road, BMX, City"),
            ("What handlebar style would you like?",
             "Flat, Drop, Cruiser, Riser"),
            ("What frame style would you like?",
             "Classic, Sport, Compact, Step-through"),
        ],
    }

    # -------------------------------
    # Furniture
    # -------------------------------

    furniture_questions = {
        "chair": [
            ("What type of chair would you like?",
             "Office, Dining, Lounge, Armchair"),
            ("What backrest style would you like?",
             "High, Medium, Low, Curved"),
            ("What leg style would you like?",
             "Wooden, Metal, Cross base, Four legs"),
        ],
        "table": [
            ("What type of table would you like?",
             "Dining, Coffee, Office, Study"),
            ("What tabletop shape would you like?",
             "Round, Square, Rectangle, Oval"),
            ("What leg style would you like?",
             "Four legs, Pedestal, Metal frame, Wooden frame"),
        ],
        "sofa": [
            ("What type of sofa would you like?",
             "Two-seater, Three-seater, L-shape, Recliner"),
            ("What armrest style would you like?",
             "Rounded, Square, Slim, Wide"),
            ("What backrest style would you like?",
             "High, Low, Cushioned, Tufted"),
        ],
    }

    # -------------------------------
    # Objects
    # -------------------------------

    object_questions = {
        "bottle": [
            ("What bottle shape would you like?",
             "Round, Cylindrical, Square, Curved"),
            ("What neck style would you like?",
             "Short, Long, Wide, Narrow"),
            ("What cap style would you like?",
             "Screw cap, Cork, Flip top, Pump"),
        ],
        "lamp": [
            ("What type of lamp would you like?",
             "Table, Floor, Hanging, Desk"),
            ("What shade style would you like?",
             "Round, Cone, Cylinder, Dome"),
            ("What base style would you like?",
             "Wooden, Metal, Tripod, Circular"),
        ],
    }

    all_questions = {}
    all_questions.update(animal_questions)
    all_questions.update(human_questions)
    all_questions.update(vehicle_questions)
    all_questions.update(furniture_questions)
    all_questions.update(object_questions)

    selected = None

    for key in all_questions:
        if key in obj:
            selected = all_questions[key]
            break

    # Default questions for unknown objects
    if selected is None:
        selected = [
            (
                f"What style of {obj} would you like?",
                f"Realistic {obj}, Cartoon {obj}, Modern {obj}, Traditional {obj}"
            ),
            (
                f"What overall shape should the {obj} have?",
                "Rounded, Angular, Compact, Elongated"
            ),
            (
                f"What distinctive feature should the {obj} have?",
                "Large main feature, Decorative details, Wide form, Slim profile"
            ),
        ]

    index = min(user_count - 1, len(selected) - 1)

    question, examples = selected[index]

    return f"{question}\n\nExamples: {examples}"


# ============================================================
# CREATE QUESTION RESPONSE FOR UI
# ============================================================

def create_question_response(reply, messages, backend):
    """
    Convert a model response into the clean UI format:

    Question

    Examples: ...
    """

    question, examples = parse_ai_response(reply)

    if question:
        if not examples:
            return question

        return (
            f"{question}\n\n"
            f"Examples: {examples}"
        )

    # Fast recovery for malformed model output (no extra network request).
    print("[AI] Model response was malformed; using deterministic fallback.")

    fallback = fallback_question(messages)

    if fallback:
        return fallback

    raise RuntimeError(
        f"The selected {backend} generation backend returned an "
        "unusable question response."
    )


# ============================================================
# FINAL PROMPT GENERATION
# ============================================================

_VEHICLE_PATTERN = re.compile(
    r"\b(?:car|truck|bus|bicycle|bike|motorcycle|motorbike|scooter|van|"
    r"lorry|train|tram|vehicle)\b"
)


def build_final_prompt(messages):
    """
    Build the final SDXL prompt locally.

    Neither Nemotron nor LiteRT-LM is used here — deliberately.
    This keeps FINAL_PROMPT deterministic and prevents internal
    reasoning from leaking into the image-generation prompt.
    """

    user_messages = get_user_messages(messages)

    if not user_messages:
        return ""

    object_request = user_messages[0]
    additional_details = user_messages[1:]

    description_parts = [object_request]

    for detail in additional_details:
        if detail:
            description_parts.append(detail)

    description = ", ".join(description_parts)

    is_vehicle = bool(_VEHICLE_PATTERN.search(object_request.lower()))

    if is_vehicle:
        view_instruction = "clean side view"
    else:
        view_instruction = (
            "straightforward view clearly showing "
            "the overall shape"
        )

    final_prompt = (
        f"Single complete {description}, centered, fully visible, "
        f"one object only, plain white background, "
        f"clean studio product photo, clear outer shape, "
        f"no second object, no duplicate, no multiple views, "
        f"no collage, no cropped parts, no extra objects, no text."
    )

    return normalize_text(final_prompt)


# ============================================================
# MAIN FUNCTION USED BY app.py
# ============================================================

def chat_with_ai(messages, backend="online"):
    """
    Main function imported by app.py.

    backend:
        "online"  -> OpenRouter / Nemotron
        "offline" -> LiteRT-LM

    The UI selects the backend. This function never automatically
    switches from one backend to the other.

    During the conversation it returns:

        Question

        Examples: ...

    After three follow-up answers it returns:

        FINAL_PROMPT: ...
    """

    backend = str(backend).strip().lower()

    backend_aliases = {
        "online": "online",
        "nemotron": "online",
        "openrouter": "online",
        "offline": "offline",
        "litert": "offline",
        "litert-lm": "offline",
        "litertlm": "offline",
    }

    if backend not in backend_aliases:
        raise ValueError(
            "Invalid generation backend. "
            "Use 'online' for Nemotron/OpenRouter or "
            "'offline' for LiteRT-LM."
        )

    backend = backend_aliases[backend]

    # Validate the selected backend only
    if backend == "online":
        if not OPENROUTER_API_KEY:
            raise ValueError(
                "Online Generation is selected, but OPENROUTER_API_KEY "
                "was not found. Please check your .env file."
            )

    elif backend == "offline":
        if not LITERT_MODEL_PATH:
            raise ValueError(
                "Offline Generation is selected, but LITERT_MODEL_PATH "
                "was not found. Please set it in your .env file."
            )

    # Empty conversation
    if not messages:
        return (
            "What object would you like to design?\n\n"
            "Examples: Bicycle, truck, chair, tree, bottle"
        )

    # 1 = initial object, 2 = answer 1, 3 = answer 2, 4 = answer 3
    user_count = count_user_messages(messages)

    # ========================================================
    # FINAL STAGE
    # ========================================================

    if user_count >= 4:
        final_prompt = build_final_prompt(messages)
        return f"FINAL_PROMPT: {final_prompt}"

    # ========================================================
    # QUESTION STAGE
    # ========================================================

    # Identical input -> identical output (temperature 0), so reuse it.
    cache_key = (
        backend,
        tuple(
            (m.get("role", ""), normalize_text(m.get("content", "")))
            for m in messages
        ),
    )

    cached = _response_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        if backend == "online":
            print("\n[AI] Using Online Generation: OpenRouter / Nemotron")
            reply = call_openrouter(messages)
        else:
            print("\n[AI] Using Offline Generation: LiteRT-LM")
            reply = call_litert_lm(messages)

        result = create_question_response(
            reply,
            messages,
            backend,
        )

        if len(_response_cache) >= _CACHE_MAX_ENTRIES:
            _response_cache.pop(next(iter(_response_cache)))
        _response_cache[cache_key] = result

        return result

    except Exception as error:
        print("\n[AI] Selected generation backend failed.")
        print(error)
        print("[AI] Using existing deterministic fallback question.")
        return fallback_question(messages)