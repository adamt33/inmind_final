"""Bounded deterministic conversation handling for non-academic small talk."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from app.agents.state import CoursePilotAgentState
from app.language_control import determine_response_language


FriendlyIntent = Literal[
    "greeting",
    "thanks",
    "farewell",
    "capability_help",
    "acknowledgement",
]

_ARABIC_CHARACTER_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ـ": "",
    }
)
_APPROVAL_ONLY = frozenset(
    {
        "confirm",
        "yes",
        "yes confirm",
        "book it",
        "proceed",
        "confirm booking",
        "cancel",
        "no",
        "no cancel",
        "stop",
        "do not book",
        "cancel booking",
    }
)


def normalize_conversational_text(value: str) -> str:
    """Normalize harmless presentation differences without changing meaning."""

    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    normalized = normalized.translate(_ARABIC_CHARACTER_MAP)
    characters: list[str] = []
    for character in normalized:
        category = unicodedata.category(character)
        if category.startswith("M"):
            continue
        if category.startswith(("P", "S")):
            characters.append(" ")
        else:
            characters.append(character)
    return re.sub(r"\s+", " ", "".join(characters)).strip()


_RAW_FAMILIES: dict[FriendlyIntent, tuple[str, ...]] = {
    "greeting": (
        "hi",
        "hii",
        "hi there",
        "hello",
        "hello there",
        "hey",
        "hey there",
        "hey bro",
        "good morning",
        "good afternoon",
        "good evening",
        "greetings",
        "مرحبا",
        "مرحبا بك",
        "أهلا",
        "أهلا وسهلا",
        "السلام عليكم",
    ),
    "thanks": (
        "thanks",
        "thanks a lot",
        "thanks for your help",
        "thank you",
        "thank you very much",
        "many thanks",
        "i appreciate it",
        "شكرا",
        "شكرا لك",
        "شكرا جزيلا",
        "جزيل الشكر",
    ),
    "farewell": (
        "bye",
        "goodbye",
        "see you",
        "see you later",
        "take care",
        "مع السلامة",
        "الى اللقاء",
        "وداعا",
    ),
    "capability_help": (
        "what can you do",
        "what do you do",
        "how can you help",
        "how can you help me",
        "can you help me",
        "help me",
        "help",
        "ماذا يمكنك أن تفعل",
        "ما الذي يمكنك فعله",
        "كيف يمكنك مساعدتي",
        "هل يمكنك مساعدتي",
    ),
    "acknowledgement": (
        "ok",
        "okay",
        "alright",
        "got it",
        "i understand",
        "understood",
        "sounds good",
        "great",
        "perfect",
        "حسنا",
        "فهمت",
        "تمام",
        "جيد",
    ),
}
_FAMILIES: dict[FriendlyIntent, frozenset[str]] = {
    intent: frozenset(normalize_conversational_text(item) for item in phrases)
    for intent, phrases in _RAW_FAMILIES.items()
}


@dataclass(frozen=True)
class FriendlyDetection:
    """Safe result from the bounded local recognizer."""

    intent: FriendlyIntent
    normalized_text: str
    confidence: Literal["exact", "close_typo"]


def _bounded_edit_distance(left: str, right: str, maximum: int) -> int:
    """Return a bounded Levenshtein distance without allocating a full matrix."""

    if abs(len(left) - len(right)) > maximum:
        return maximum + 1
    previous = list(range(len(right) + 1))
    for row_index, left_character in enumerate(left, start=1):
        current = [row_index]
        row_minimum = row_index
        for column_index, right_character in enumerate(right, start=1):
            value = min(
                current[-1] + 1,
                previous[column_index] + 1,
                previous[column_index - 1]
                + (left_character != right_character),
            )
            current.append(value)
            row_minimum = min(row_minimum, value)
        if row_minimum > maximum:
            return maximum + 1
        previous = current
    return previous[-1]


def detect_friendly_intent(message: str) -> FriendlyDetection | None:
    """Recognize only complete, confidently conversational short messages."""

    normalized = normalize_conversational_text(message)
    if not normalized or normalized in _APPROVAL_ONLY:
        return None
    for intent, phrases in _FAMILIES.items():
        if normalized in phrases:
            return FriendlyDetection(intent, normalized, "exact")

    # Capability questions are naturally longer than greetings. Recognize the
    # semantic form without matching academic requests that merely contain
    # words such as "help" or "course".
    tokens = set(normalized.split())
    capability_subject = bool(
        tokens & {"capabilities", "capability", "help", "support"}
    )
    capability_request = bool(
        tokens
        & {
            "what",
            "which",
            "kinds",
            "kind",
            "tell",
            "describe",
            "list",
            "how",
            "can",
        }
    )
    provider_reference = bool(tokens & {"you", "coursepilot", "provide", "offer"})
    generic_learning_scope = bool(
        tokens
        & {
            "capabilities",
            "capability",
            "course",
            "learn",
            "learning",
            "study",
            "studying",
            "support",
        }
    )
    academic_action = bool(
        tokens
        & {
            "analyze",
            "book",
            "calculate",
            "compare",
            "create",
            "derive",
            "explain",
            "find",
            "generate",
            "inspect",
            "schedule",
            "solve",
        }
    )
    if (
        capability_subject
        and capability_request
        and provider_reference
        and generic_learning_scope
        and not academic_action
    ):
        return FriendlyDetection("capability_help", normalized, "exact")

    # Fuzzy matching is deliberately limited to a complete short utterance.
    if len(normalized) > 24 or len(normalized.split()) > 4:
        return None
    for intent, phrases in _FAMILIES.items():
        for phrase in phrases:
            if len(phrase) < 3:
                continue
            maximum = 1 if max(len(normalized), len(phrase)) <= 12 else 2
            if _bounded_edit_distance(normalized, phrase, maximum) <= maximum:
                return FriendlyDetection(intent, normalized, "close_typo")
    return None


def detect_friendly_intent_from_state(
    state: CoursePilotAgentState,
) -> FriendlyDetection | None:
    """Keep attachments and exact approval decisions on existing workflows."""

    if state.get("attachment_id") or state.get("attachment"):
        return None
    return detect_friendly_intent(str(state.get("question") or ""))


_ENGLISH_RESPONSES: dict[FriendlyIntent, tuple[str, ...]] = {
    "greeting": (
        "Hi! I'm CoursePilot. What would you like to study?",
        "Hello! I'm CoursePilot. How can I help with your coursework today?",
    ),
    "thanks": (
        "You're welcome! What would you like to work on next?",
        "Happy to help! Let me know what you would like to study next.",
    ),
    "farewell": (
        "Goodbye! Come back whenever you want to continue studying.",
        "See you! I'll be here when you are ready to continue.",
    ),
    "capability_help": (
        "I can answer questions from your course materials, explain concepts, generate exercises, build study plans, inspect diagrams or short attachments, and help you find tutoring support.",
        "I can help with grounded course questions, concept explanations, exercises, study plans, visual course material, and tutoring support.",
    ),
    "acknowledgement": (
        "Got it. What would you like to do next?",
        "Understood. Tell me what you would like to study next.",
    ),
}
_ARABIC_RESPONSES: dict[FriendlyIntent, tuple[str, ...]] = {
    "greeting": (
        "مرحباً! أنا CoursePilot. ما الموضوع الذي تريد دراسته؟",
        "أهلاً! أنا CoursePilot. كيف يمكنني مساعدتك في دراستك اليوم؟",
    ),
    "thanks": (
        "على الرحب والسعة! ما الذي تريد دراسته بعد ذلك؟",
        "يسعدني مساعدتك! أخبرني بما تريد دراسته بعد ذلك.",
    ),
    "farewell": (
        "مع السلامة! عد عندما تريد متابعة الدراسة.",
        "إلى اللقاء! سأكون هنا عندما تريد المتابعة.",
    ),
    "capability_help": (
        "يمكنني الإجابة من مواد مقررك، وشرح المفاهيم، وإنشاء تمارين وخطط دراسة، وفحص الرسوم أو المرفقات القصيرة، ومساعدتك في العثور على دعم تعليمي.",
        "يمكنني مساعدتك في أسئلة المقرر الموثقة، وشرح المفاهيم، والتمارين، وخطط الدراسة، والمواد المرئية، ودعم التدريس.",
    ),
    "acknowledgement": (
        "حسناً. ما الذي تريد فعله بعد ذلك؟",
        "فهمت. أخبرني بما تريد دراسته بعد ذلك.",
    ),
}


def _response_language(state: CoursePilotAgentState) -> Literal["en", "ar"]:
    override = state.get("response_language", "auto")
    return determine_response_language(
        str(state.get("question") or ""),
        explicit_override=override,
    ).target_language


def friendly_conversation_node(
    state: CoursePilotAgentState,
) -> CoursePilotAgentState:
    """Return a short deterministic response without tools or model calls."""

    detection = detect_friendly_intent_from_state(state)
    if detection is None:
        raise ValueError("friendly conversation node requires a confident intent")
    language = _response_language(state)
    variants = (
        _ARABIC_RESPONSES if language == "ar" else _ENGLISH_RESPONSES
    )[detection.intent]
    selector = int(
        hashlib.sha256(detection.normalized_text.encode("utf-8")).hexdigest(),
        16,
    )
    answer = variants[selector % len(variants)]
    course = str(state.get("course") or "").strip()
    if course and detection.intent == "capability_help":
        answer += (
            f" مقررك النشط هو {course}."
            if language == "ar"
            else f" Your active course is {course}."
        )
    return {
        "answer": answer,
        "citations": [],
        "status": "completed",
        "completion_mode": "friendly_conversation",
        "activity": [
            *list(state.get("activity") or []),
            {"type": "agent", "name": "friendly_conversation"},
        ],
        "execution_trace": [
            *list(state.get("execution_trace") or []),
            "friendly_conversation",
        ],
    }
