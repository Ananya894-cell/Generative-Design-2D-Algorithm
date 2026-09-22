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

#MODEL = "google/gemini-2.5-flash"#
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

# OpenRouter-level model fallback. The primary model remains unchanged; the
# fallback is used only when the primary model/provider cannot return a
# response. This does not add latency to successful primary requests.
OPENROUTER_FALLBACK_MODELS = [
    MODEL,
    "nvidia/nemotron-3.5-lightning:free",
]

# One application-level retry is used only when OpenRouter returns an unusable
# response after its own provider/model routing. Normal successful requests
# still make exactly one HTTP request.
OPENROUTER_MAX_ATTEMPTS = 2

# ------------------------------------------------------------
# Generation backends
# ------------------------------------------------------------
# The UI will choose exactly one generation backend per conversation:
#   - online  -> OpenRouter / Nemotron
#   - offline -> LiteRT-LM
#
# There is NO automatic backend switching here.
# FINAL_PROMPT generation (build_final_prompt) remains fully local/
# deterministic and does not call either backend.
#
# Setup:
#   pip install litert-lm-api
#   pip install litert-lm   (CLI, used once to download a .litertlm model file)
#
# .env:
#   OPENROUTER_API_KEY=...
#   LITERT_MODEL_PATH=/path/to/your/model.litertlm
#
# Retained for compatibility with existing .env files. Backend selection
# is controlled explicitly by chat_with_ai(..., backend=...).
USE_LITERT_LM = os.getenv("USE_LITERT_LM", "false").strip().lower() in ("1", "true", "yes")
LITERT_MODEL_PATH = os.getenv("LITERT_MODEL_PATH", "")

# Lazily-created and cached across calls. This avoids reloading the local
# model on every question.
_litert_engine = None

# Reuse the same HTTP connection for consecutive OpenRouter turns when
# possible, reducing repeated TCP/TLS connection overhead.
_openrouter_session = requests.Session()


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
You are the AI Design Assistant inside a 2D generative-design
application.

The user wants to design ONE physical object.

The object can be ANY normal physical object.

Examples include, but are absolutely not limited to:

vehicles
furniture
buildings
plants
tools
containers
machines
appliances
decorative objects
household objects
outdoor objects
industrial objects

You MUST NOT behave as though you only understand objects shown in
examples.

You must dynamically understand the actual object requested by the
user.


============================================================
PURPOSE
============================================================

The final design will later be sent to an image-generation system and
processed for:

- silhouette extraction
- contour extraction
- 2D generative material-layout optimization
Therefore, ask mainly about characteristics that meaningfully affect
the object's visible geometry, structure, proportions, silhouette or
major visual appearance.

============================================================
GENERALIZATION RULE (VERY IMPORTANT)
============================================================

The user may request ANY physical object.

The object does NOT need to appear anywhere in these instructions.

The examples in this prompt are ONLY demonstrations of the expected
behaviour.

They are NOT a fixed list of supported objects.

For every new object:

1. Identify what the object is.
2. Determine its category using your general world knowledge.
3. Infer the object's major visible parts.
4. Ask questions about those visible parts.
5. Generate examples that are appropriate ONLY for that object.

Even if the object has never appeared in this prompt, you MUST still
generate meaningful object-specific questions.

Do not copy questions from previous objects.

Reason dynamically from the object's structure and appearance.



============================================================
MOST IMPORTANT RULE: QUESTIONS MUST BE OBJECT-SPECIFIC
============================================================

Every question MUST be specifically appropriate for the physical
object currently being designed.

Every set of examples MUST also be specifically appropriate for:

1. the current physical object
2. the exact question being asked
3. the information already supplied by the user


DO NOT repeatedly use generic questions such as:

"What overall shape or structure would you prefer?"

or:

"What major visible feature would you like?"

when a more meaningful object-specific question can be asked.


DO NOT repeatedly use generic examples such as:

Rectangular, rounded, curved, geometric

Large main feature, compact structure, curved form, wide form

Modern, classic, compact, specialized

unless those choices genuinely make sense for the particular object
and question.


============================================================
ADAPT TO PREVIOUS ANSWERS
============================================================

Use the FULL conversation history.

Each new question should take the user's previous answers into account.

For example:

User:
bicycle

Assistant:
QUESTION: What type of bicycle would you like?
EXAMPLES: Mountain bike, road bike, BMX, city bike

User:
mountain bike

The next question should now be relevant to a mountain bike.

For example:

QUESTION: What suspension style would you like?
EXAMPLES: Hardtail, full suspension, rigid frame


If the user instead answered:

road bike

then an appropriate next question could be:

QUESTION: What road-bike frame style would you prefer?
EXAMPLES: Aero, endurance, racing, classic


Therefore:

Different objects should produce different questions.

Different answers for the SAME object may also produce different
follow-up questions.


============================================================
QUESTION SELECTION
============================================================

Choose the most useful unanswered visible design property.

Good question categories depend on the object.

Examples:

For a bicycle, useful properties might include:

- bicycle type
- frame style
- suspension style
- wheel size
- handlebar style

For a car:

- car type
- body style
- roof style
- major exterior feature

For a truck:

- truck type
- cab style
- cargo/body configuration
- bed style

For a bus:

- bus type
- body configuration
- deck configuration
- front/body style

For a motorcycle:

- motorcycle type
- frame/body style
- handlebar style
- wheel/tire style

For a chair:

- chair type
- backrest style
- leg/base style
- armrest configuration

For a table:

- table type
- tabletop shape
- leg/base configuration

For a sofa:

- sofa type
- backrest style
- armrest style
- sectional configuration

For a bottle:

- bottle type
- body shape
- neck style
- cap/closure style

For a vase:

- vase style
- body shape
- neck/opening style

For a house:

- architectural style
- roof style
- storey configuration
- overall building form

For a tree:

- tree type/species
- canopy shape
- trunk style
- branch structure

For a lamp:

- lamp type
- shade shape
- base/support style

These are BEHAVIOR EXAMPLES only.

DO NOT restrict yourself to these objects.

For any other physical object, reason from your general knowledge of
that object's visible parts and design characteristics and create
appropriate questions dynamically.


============================================================
CONVERSATION RULES
============================================================

Ask ONLY ONE question at a time.

The question must be:

- short
- complete
- grammatically correct
- natural
- easy to understand
- relevant to the current object
- useful for visual generation
- different from previously answered questions

Prefer visible geometric or structural properties over hidden
engineering details.

Avoid unnecessary technical specifications unless they strongly
affect visible appearance.

Do not ask the user for information that has already been supplied.


============================================================
IF USER ANSWERS SOMETHING UNEXPECTED
============================================================

Accept useful information even when it answers a different property
than the question expected.

Example:

Assistant:
QUESTION: What body style would you like?
EXAMPLES: Coupe, sedan, hatchback, roadster

User:
red

Understand that the user wants the object to be red.

Do NOT:

- reject the answer
- complain
- repeat the same question mechanically
- tell the user that the answer is wrong

Instead, remember "red" as a supplied design detail and ask another
useful unanswered design question.


============================================================
RESPONSE FORMAT
============================================================

Whenever asking a question, return EXACTLY two lines:

QUESTION: <one short object-specific question>
EXAMPLES: <example 1>, <example 2>, <example 3>, <example 4>


For example:

QUESTION: What type of bicycle would you like?
EXAMPLES: Mountain bike, road bike, BMX, city bike


Another example:

QUESTION: What type of tree would you like?
EXAMPLES: Oak tree, pine tree, palm tree, maple tree


Another example:

QUESTION: What cab style would you like for the pickup truck?
EXAMPLES: Regular cab, extended cab, crew cab, single cab


Examples must answer the question directly.

Examples must not be copied blindly from unrelated objects.


============================================================
STRICT OUTPUT RULES
============================================================

Never number individual words.

NEVER output:

What(1) type(2) would(3) you(4) like(5)?

Never expose internal reasoning.

Never output phrases such as:

"We need to..."
"The user wants..."
"The user said..."
"The user gave..."
"I should..."
"I need to..."
"We should..."
"We have..."
"Let's count..."
"Let's analyze..."
"Probably..."
"Need more information..."
"Already asked..."
"Based on the conversation..."
"My reasoning..."

Do not explain your decision.

Do not provide commentary before the question.

Do not provide commentary after the examples.

Do not ask two questions in one response.

Do not return incomplete questions.

Do not repeat previously answered design properties.


============================================================
QUESTION LIMIT
============================================================

The Python application controls the conversation length.

There can be a maximum of THREE follow-up answers.

Your job during the question stage is ONLY to generate the next useful
object-specific question and four matching examples.

DO NOT generate FINAL_PROMPT.

DO NOT say that requirements are complete.

DO NOT generate image-generation instructions.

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
        # Keep Nemotron 3 Ultra as the primary model.
        "model": MODEL,
        # OpenRouter will try the listed models in order only when the primary
        # model/provider cannot serve the request. Normal successful requests
        # still use MODEL exactly as before.
        "models": OPENROUTER_FALLBACK_MODELS,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ] + messages,
        "temperature": 0.0,
        # The UI only needs one short question + four examples.
        "max_tokens": 96,
        # Disable unnecessary reasoning for this short question-generation
        # stage.
        "reasoning": {
            "effort": "none",
        },
    }

    last_error = None

    for attempt in range(OPENROUTER_MAX_ATTEMPTS):
        try:
            response = _openrouter_session.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=(3.0, 15.0),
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
                # Preserve the useful provider/API details in the terminal,
                # but do not let this condition crash the Streamlit UI.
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

            # Authentication/request-shape errors will not be fixed by a retry.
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
            # RuntimeError from response validation. Retry once, then surface
            # it to chat_with_ai(), which will use the existing deterministic
            # object-specific fallback instead of showing a UI error.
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
    Lazily load and cache the LiteRT-LM Engine. Loading the model takes
    several seconds, so this only happens once per process, not per call.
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
    Local/edge equivalent of call_openrouter(). Since our app always sends
    the FULL conversation history on every call (stateless per-call design,
    same as call_openrouter), this replays that same history into a single
    prompt for one send_message() call per turn, rather than keeping a
    long-lived multi-turn conversation object across separate chat_with_ai()
    invocations. This keeps behavior identical to the OpenRouter path: same
    input (system prompt + full history), same kind of output (raw reply
    text), just generated locally instead of over the network.
    """
    try:
        import litert_lm
    except ImportError as exc:
        raise RuntimeError(
            "litert-lm-api is not installed. Run: pip install litert-lm-api"
        ) from exc

    engine = _get_litert_engine()

    # Build one combined prompt: system instructions + full turn history.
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


#============================================================
#QUESTION CLEANING
#============================================================

def clean_question(question):
    """Clean a question returned by the model."""

    if not question:
        return ""

    question = normalize_text(question)

    #Remove markdown artifacts.
    question = question.replace("**", "")
    question = question.replace("```", "")

    #Remove numbered-word artifacts such as:
    #What(1) type(2) ...
    question = re.sub(
        r"\(\s*\d+\s*\)",
        "",
        question,
    )

    #Remove accidental QUESTION prefix.
    question = re.sub(
        r"^\s*QUESTION\s*:\s*",
        "",
        question,
        flags=re.IGNORECASE,
    )

    question = question.strip(' "\'`.,;:-')

    #Keep only the first complete question.
    if "?" in question:
        question = question.split("?")[0].strip() + "?"

    if question:
        question = question[0].upper() + question[1:]

    return question


#============================================================
#EXAMPLE CLEANING
#============================================================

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


#============================================================
#RESPONSE PARSER
#============================================================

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

    # --------------------------------------------------------
    # Reject obvious reasoning leakage
    # --------------------------------------------------------

    forbidden_phrases = [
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

    lower = text.lower()

    if any(
        phrase in lower
        for phrase in forbidden_phrases
    ):
        return "", ""

    # --------------------------------------------------------
    # Extract structured output
    # --------------------------------------------------------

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
        question = clean_question(
            question_match.group(1)
        )

    if examples_match:
        examples = clean_examples(
            examples_match.group(1)
        )

    # --------------------------------------------------------
    # Recovery if QUESTION: was omitted
    # --------------------------------------------------------

    if not question:
        possible_questions = re.findall(
            r"[^?\n]{5,}\?",
            text,
        )

        if possible_questions:
            question = clean_question(
                possible_questions[0]
            )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    # If question exists but examples are missing,
    # still return the question.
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
            (
                "What breed of dog would you like?",
                "Labrador, German Shepherd, Husky, Golden Retriever"
            ),
            (
                "What pose should the dog have?",
                "Standing, Sitting, Running, Jumping"
            ),
            (
                "What ear style would you like?",
                "Pointed, Floppy, Medium, Upright"
            )
        ],
        "cat": [
            (
                "What breed of cat would you like?",
                "Persian, Siamese, Maine Coon, Bengal"
            ),
            (
                "What pose should the cat have?",
                "Standing, Sitting, Walking, Stretching"
            ),
            (
                "What tail style would you like?",
                "Long, Curved, Straight, Fluffy"
            )
        ],
        "horse": [
            (
                "What breed of horse would you like?",
                "Arabian, Mustang, Friesian, Thoroughbred"
            ),
            (
                "What pose should the horse have?",
                "Standing, Running, Jumping, Grazing"
            ),
            (
                "What mane style would you like?",
                "Long, Braided, Short, Flowing"
            )
        ],
        "elephant": [
            (
                "What type of elephant would you like?",
                "African, Asian, Young, Adult"
            ),
            (
                "What pose should the elephant have?",
                "Standing, Walking, Trumpeting, Grazing"
            ),
            (
                "What tusk style would you like?",
                "Long, Short, Curved, No tusks"
            )
        ]
    }

    # -------------------------------
    # Humans
    # -------------------------------

    human_questions = {
        "woman": [
            (
                "What pose should the woman have?",
                "Standing, Walking, Sitting, Running"
            ),
            (
                "What hairstyle would you like?",
                "Long straight, Curly, Ponytail, Short"
            ),
            (
                "What clothing style would you like?",
                "Casual, Formal, Traditional, Sportswear"
            )
        ],
        "man": [
            (
                "What pose should the man have?",
                "Standing, Walking, Sitting, Running"
            ),
            (
                "What hairstyle would you like?",
                "Short, Medium, Curly, Buzz cut"
            ),
            (
                "What clothing style would you like?",
                "Casual, Formal, Traditional, Sportswear"
            )
        ]
    }

    # -------------------------------
    # Vehicles
    # -------------------------------

    vehicle_questions = {
        "car": [
            (
                "What type of car would you like?",
                "Sedan, SUV, Hatchback, Coupe"
            ),
            (
                "What body style would you like?",
                "Sporty, Luxury, Compact, Classic"
            ),
            (
                "What headlight style would you like?",
                "Slim, Round, LED strip, Angular"
            )
        ],
        "truck": [
            (
                "What type of truck would you like?",
                "Pickup, Cargo, Dump, Tow"
            ),
            (
                "What cab style would you like?",
                "Single cab, Crew cab, Extended cab, Double cab"
            ),
            (
                "What bed style would you like?",
                "Short, Long, Flatbed, Utility"
            )
        ],
        "bus": [
            (
                "What type of bus would you like?",
                "City bus, School bus, Coach, Mini bus"
            ),
            (
                "What roof style would you like?",
                "Flat, Curved, Raised, Double deck"
            ),
            (
                "What window style would you like?",
                "Large, Panoramic, Sliding, Tinted"
            )
        ],
        "bicycle": [
            (
                "What type of bicycle would you like?",
                "Mountain, Road, BMX, City"
            ),
            (
                "What handlebar style would you like?",
                "Flat, Drop, Cruiser, Riser"
            ),
            (
                "What frame style would you like?",
                "Classic, Sport, Compact, Step-through"
            )
        ]
    }

    # -------------------------------
    # Furniture
    # -------------------------------

    furniture_questions = {
        "chair": [
            (
                "What type of chair would you like?",
                "Office, Dining, Lounge, Armchair"
            ),
            (
                "What backrest style would you like?",
                "High, Medium, Low, Curved"
            ),
            (
                "What leg style would you like?",
                "Wooden, Metal, Cross base, Four legs"
            )
        ],
        "table": [
            (
                "What type of table would you like?",
                "Dining, Coffee, Office, Study"
            ),
            (
                "What tabletop shape would you like?",
                "Round, Square, Rectangle, Oval"
            ),
            (
                "What leg style would you like?",
                "Four legs, Pedestal, Metal frame, Wooden frame"
            )
        ],
        "sofa": [
            (
                "What type of sofa would you like?",
                "Two-seater, Three-seater, L-shape, Recliner"
            ),
            (
                "What armrest style would you like?",
                "Rounded, Square, Slim, Wide"
            ),
            (
                "What backrest style would you like?",
                "High, Low, Cushioned, Tufted"
            )
        ]
    }

    # -------------------------------
    # Objects
    # -------------------------------

    object_questions = {
        "bottle": [
            (
                "What bottle shape would you like?",
                "Round, Cylindrical, Square, Curved"
            ),
            (
                "What neck style would you like?",
                "Short, Long, Wide, Narrow"
            ),
            (
                "What cap style would you like?",
                "Screw cap, Cork, Flip top, Pump"
            )
        ],
        "lamp": [
            (
                "What type of lamp would you like?",
                "Table, Floor, Hanging, Desk"
            ),
            (
                "What shade style would you like?",
                "Round, Cone, Cylinder, Dome"
            ),
            (
                "What base style would you like?",
                "Wooden, Metal, Tripod, Circular"
            )
        ]
    }

    # Merge all dictionaries
    all_questions = {}
    all_questions.update(animal_questions)
    all_questions.update(human_questions)
    all_questions.update(vehicle_questions)
    all_questions.update(furniture_questions)
    all_questions.update(object_questions)

    # Find matching object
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
            )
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

    # A malformed response gets one repair attempt using the SAME selected
    # backend only. This preserves the user's explicit Online/Offline choice.
    if not question or not examples:
        try:
            repaired_reply = request_repair_question(messages, backend)
            repaired_question, repaired_examples = parse_ai_response(
                repaired_reply
            )

            if repaired_question:
                question = repaired_question

            if repaired_examples:
                examples = repaired_examples

        except Exception as repair_error:
            print("\n[AI] Same-backend response repair failed:")
            print(repair_error)

    # Do not silently switch backends. If the selected model did not return
    # a usable question, surface a clear error to the caller.
    if not question:
        raise RuntimeError(
            f"The selected {backend} generation backend returned an "
            "unusable question response. Please try again."
        )

    if not examples:
        return question

    return (
        f"{question}\n\n"
        f"Examples: {examples}"
    )


# ============================================================
# FINAL PROMPT GENERATION
# ============================================================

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

    # --------------------------------------------------------
    # Collect everything supplied by the user
    # --------------------------------------------------------

    object_request = user_messages[0]

    additional_details = user_messages[1:]

    description_parts = [object_request]

    for detail in additional_details:
        if detail:
            description_parts.append(detail)

    description = ", ".join(description_parts)

    # --------------------------------------------------------
    # Determine useful viewing direction
    # --------------------------------------------------------

    vehicle_words = [
        "car",
        "truck",
        "bus",
        "bicycle",
        "bike",
        "motorcycle",
        "motorbike",
        "scooter",
        "van",
        "lorry",
        "train",
        "tram",
        "vehicle",
    ]

    lower_object = object_request.lower()

    is_vehicle = any(
        re.search(
            rf"\b{re.escape(word)}\b",
            lower_object,  
        )
        for word in vehicle_words
    )

    if is_vehicle:
        view_instruction = "clean side view"

    else:
        view_instruction = (
            "straightforward view clearly showing "
            "the overall shape"
        )

    # --------------------------------------------------------
    # Build deterministic final prompt
    # --------------------------------------------------------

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

    The UI is responsible for selecting the backend. This function never
    automatically switches from one backend to the other.

    During the conversation it returns:

        Question

        Examples: ...

    After three follow-up answers it returns:

        FINAL_PROMPT: ...
    """

    backend = str(backend).strip().lower()

    # Accept a few clear aliases so the later UI integration can remain
    # simple without changing the underlying behavior.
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

    # --------------------------------------------------------
    # Validate the selected backend only
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Empty conversation
    # --------------------------------------------------------

    if not messages:
        return (
            "What object would you like to design?\n\n"
            "Examples: Bicycle, truck, chair, tree, bottle"
        )

    # --------------------------------------------------------
    # Count user messages
    #
    # 1 = initial object
    # 2 = answer to question 1
    # 3 = answer to question 2
    # 4 = answer to question 3
    # --------------------------------------------------------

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

    try:
        if backend == "online":
            print("\n[AI] Using Online Generation: OpenRouter / Nemotron")
            reply = call_openrouter(messages)
        else:
            print("\n[AI] Using Offline Generation: LiteRT-LM")
            reply = call_litert_lm(messages)

        return create_question_response(
            reply,
            messages,
            backend,
        )

    except Exception as error:
        # Keep the selected backend and all normal conversation behavior
        # unchanged. Only a failed/malformed backend response uses the
        # existing deterministic object-specific fallback so the UI does not
        # display a conversational-AI error.
        print("\n[AI] Selected generation backend failed.")
        print(error)
        print("[AI] Using existing deterministic fallback question.")
        return fallback_question(messages)

