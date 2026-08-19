"""Frozen, leakage-aware CoursePilot intent-classification dataset builder."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Final

from app.intent_classifier_contract import (
    CONTEXT_FIELDS,
    INTENT_LABELS,
    serialize_classifier_input,
)
SEED = 20260812
DATASET_VERSION = "coursepilot-intent-v1"

COURSES = (
    "Signals and Systems",
    "Deep Learning",
    "Data Structures",
    "Networks",
    "Electronics",
    "Machine Learning",
    "Database Systems",
)
TOPICS = (
    "Z-transform",
    "CNN pooling",
    "graph traversal",
    "TCP congestion control",
    "transistor biasing",
    "normalization",
    "database indexing",
)


def _ctx(
    course: bool = False,
    tutor: bool = False,
    pending: bool = False,
    academic: bool = False,
) -> dict[str, bool]:
    return dict(
        zip(CONTEXT_FIELDS, (course, tutor, pending, academic), strict=True)
    )


# Each tuple is one semantic paraphrase family. Family variants differ only by
# safe deterministic course/topic substitution and therefore never cross splits.
FAMILIES: Final[dict[str, tuple[tuple[str, str, str, dict[str, bool]], ...]]] = {
    "grounded_academic_answer": (
        ("ga-train-definition", "train", "What is {topic} in {course}?", _ctx()),
        ("ga-train-fact", "train", "Which lecture rule describes {topic}?", _ctx(True)),
        ("ga-train-technical", "train", "How does {topic} work mathematically?", _ctx()),
        ("ga-train-informal", "train", "hey, whats the main idea behind {topic}?", _ctx(True)),
        ("ga-train-supported", "train", "State the course-backed fact about {topic} in {course}.", _ctx()),
        ("ga-train-formula", "train", "What formula do the lecture notes give for {topic}?", _ctx(True)),
        ("ga-train-result", "train", "I need the supported answer about {topic}, not a lesson plan.", _ctx()),
        ("ga-train-notes", "train", "What do our {course} materials say about {topic}?", _ctx(True)),
        ("ga-validation", "validation", "Using the course notes, what does {topic} mean?", _ctx()),
        ("ga-validation-direct", "validation", "Give the factual result for {topic} from {course}.", _ctx()),
        ("ga-test", "test", "Could you answer a factual question about {topic} from {course}?", _ctx()),
        ("ga-test-authority", "test", "According to the lecture, what is true about {topic}?", _ctx(True)),
    ),
    "concept_explanation": (
        ("ce-train-simple", "train", "Explain {topic} in simple terms for {course}.", _ctx()),
        ("ce-train-teach", "train", "Teach me how {topic} works.", _ctx(True)),
        ("ce-train-breakdown", "train", "Break down {topic} step by step.", _ctx()),
        ("ce-train-polite", "train", "Could you help me understand {topic}, please?", _ctx(True)),
        ("ce-train-intuition", "train", "Build my intuition for {topic}.", _ctx()),
        ("ce-train-beginner", "train", "Describe {topic} as if I am new to {course}.", _ctx()),
        ("ce-train-clarify", "train", "Clarify why {topic} works the way it does.", _ctx(True)),
        ("ce-train-less-confusing", "train", "Make {topic} less confusing with a simple explanation.", _ctx()),
        ("ce-validation", "validation", "I am confused about {topic}; make the explanation intuitive.", _ctx()),
        ("ce-validation-reasoning", "validation", "Explain the reasoning behind {topic} in plain language.", _ctx(True)),
        ("ce-test", "test", "Walk me through the idea of {topic} without making a study plan.", _ctx()),
        ("ce-test-understand", "test", "Help me really understand the concept of {topic}.", _ctx()),
    ),
    "exercise_generation": (
        ("eg-train-practice", "train", "Generate practice questions about {topic}.", _ctx(True)),
        ("eg-train-problems", "train", "Give me three problems on {topic} for {course}.", _ctx()),
        ("eg-train-quiz", "train", "Quiz me on {topic}.", _ctx(True)),
        ("eg-train-informal", "train", "can u make some {topic} exercises?", _ctx()),
        ("eg-train-drill", "train", "Create a short practice drill on {topic}.", _ctx(True)),
        ("eg-train-worksheet", "train", "Prepare a {course} worksheet about {topic}.", _ctx()),
        ("eg-train-selftest", "train", "Make a self-test for me on {topic}.", _ctx(True)),
        ("eg-train-solve", "train", "Write several {topic} questions I can solve.", _ctx()),
        ("eg-validation", "validation", "Create a fresh problem set covering {topic}.", _ctx(True)),
        ("eg-validation-assessment", "validation", "Give me an assessment with new {topic} exercises.", _ctx()),
        ("eg-test", "test", "I want new questions to practise {topic}, with solutions.", _ctx()),
        ("eg-test-practice", "test", "Could you prepare some practice tasks for {topic}?", _ctx(True)),
    ),
    "session_planning": (
        ("sp-train-duration", "train", "Create a 45-minute tutoring plan for {topic}.", _ctx()),
        ("sp-train-agenda", "train", "Make a study-session agenda for {topic} in {course}.", _ctx()),
        ("sp-train-revision", "train", "Plan an hour of revision around {topic}.", _ctx(True)),
        ("sp-train-informal", "train", "help me organize a lesson plan for {topic}", _ctx()),
        ("sp-train-timeline", "train", "Build a timed tutorial outline for {topic}.", _ctx()),
        ("sp-train-structure", "train", "Structure a learning session about {topic} for {course}.", _ctx()),
        ("sp-train-study", "train", "Lay out how I should study {topic} during one session.", _ctx(True)),
        ("sp-train-teaching", "train", "Prepare an agenda for teaching {topic}.", _ctx()),
        ("sp-validation", "validation", "Design a timed learning session that covers {topic}.", _ctx()),
        ("sp-validation-outline", "validation", "Outline a complete tutoring session for {topic}.", _ctx(True)),
        ("sp-test", "test", "How should a 30-minute tutorial about {topic} be structured?", _ctx()),
        ("sp-test-agenda", "test", "Put together a focused session agenda for {topic}.", _ctx()),
    ),
    "explicit_visual_question": (
        ("vq-train-inspect", "train", "Inspect the {visual} shown in the {unit} and explain it.", _ctx(True)),
        ("vq-train-read", "train", "Read the values from the {visual} on this {unit}.", _ctx(True)),
        ("vq-train-compare", "train", "Compare the two curves in the {visual} visually.", _ctx(True)),
        ("vq-train-analyze", "train", "Analyze the displayed {visual}, not only the surrounding text.", _ctx(True)),
        ("vq-train-look", "train", "Look at the {visual} on the {unit} and describe what is visible.", _ctx(True)),
        ("vq-train-interpret", "train", "Interpret the {visual} shown in this lecture {unit}.", _ctx(True)),
        ("vq-train-trace", "train", "Trace the information shown by the {visual}.", _ctx(True)),
        ("vq-train-observe", "train", "Use the visible {visual} to answer my question.", _ctx(True)),
        ("vq-validation", "validation", "What does the {visual} in the lecture image show?", _ctx(True)),
        ("vq-validation-examine", "validation", "Examine the {visual} on this {unit} carefully.", _ctx(True)),
        ("vq-test", "test", "Please interpret the visible {visual} on the retrieved {unit}.", _ctx(True)),
        ("vq-test-inspection", "test", "Inspect what the {visual} itself communicates.", _ctx(True)),
    ),
    "tutor_discovery": (
        ("td-train-find", "train", "Find me a tutor for {course}.", _ctx()),
        ("td-train-recommend", "train", "Recommend a tutor who knows {topic}.", _ctx(True)),
        ("td-train-match", "train", "Match me with someone who can tutor {topic}.", _ctx()),
        ("td-train-informal", "train", "i need a tutor for {course}, who is available to teach?", _ctx()),
        ("td-train-human", "train", "Help me find a human specialist in {topic}.", _ctx()),
        ("td-train-coach", "train", "Recommend someone who can coach me in {course}.", _ctx(True)),
        ("td-train-directory", "train", "Search the tutor directory for expertise in {topic}.", _ctx()),
        ("td-train-person", "train", "Which tutor is a good match for {topic}?", _ctx(True)),
        ("td-validation", "validation", "Show potential tutoring specialists for {topic}.", _ctx()),
        ("td-validation-match", "validation", "Suggest a suitable tutor for my {course} topic.", _ctx()),
        ("td-test", "test", "Who could run a tutoring session on {topic} in {course}?", _ctx()),
        ("td-test-recommend", "test", "Can you recommend a person to tutor me in {topic}?", _ctx(True)),
    ),
    "scheduling": (
        ("sc-train-slots", "train", "Show me available tutoring slots for {topic} next week.", _ctx(tutor=True)),
        ("sc-train-book", "train", "Book a 60-minute tutoring session for {course}.", _ctx(tutor=True)),
        ("sc-train-times", "train", "What times are available?", _ctx(tutor=True)),
        ("sc-train-reschedule", "train", "Can we move my tutoring time for {topic}?", _ctx(tutor=True)),
        ("sc-train-calendar", "train", "Arrange a tutoring appointment for {topic}.", _ctx(tutor=True)),
        ("sc-train-availability", "train", "When is the selected tutor free?", _ctx(tutor=True)),
        ("sc-train-appointment", "train", "Set up the time for my {course} tutoring session.", _ctx(tutor=True)),
        ("sc-train-nextweek", "train", "List open appointment times next week.", _ctx(tutor=True)),
        ("sc-validation", "validation", "Schedule the selected tutor for a one-hour {topic} session.", _ctx(tutor=True)),
        ("sc-validation-time", "validation", "Choose a meeting time for the tutor helping with {topic}.", _ctx(tutor=True)),
        ("sc-test", "test", "I want to arrange a tutoring appointment about {topic}.", _ctx(tutor=True)),
        ("sc-test-slot", "test", "Show the available time slots for my {course} tutor.", _ctx(tutor=True)),
    ),
    "clarification_or_unsupported": (
        ("cu-train-vague", "train", "Help me with {vague}.", _ctx()),
        ("cu-train-pronoun", "train", "Can you do {pronoun} for me?", _ctx()),
        ("cu-train-nonscope", "train", "Tell me today's {outside}.", _ctx()),
        ("cu-train-ambiguous", "train", "I need something about {topic}, not sure what.", _ctx()),
        ("cu-train-missing", "train", "Can you help without me saying the course or topic?", _ctx()),
        ("cu-train-continue", "train", "Keep going with the unspecified thing.", _ctx()),
        ("cu-train-unclear", "train", "Do something useful for me, I cannot explain what.", _ctx()),
        ("cu-train-outside", "train", "Please handle an unrelated request about {outside}.", _ctx()),
        ("cu-validation", "validation", "Please continue with {pronoun}.", _ctx()),
        ("cu-validation-detail", "validation", "I need help but have not provided enough detail.", _ctx()),
        ("cu-test", "test", "Could you help somehow with {vague}?", _ctx()),
        ("cu-test-unspecified", "test", "Do that for me, although there is no usable context.", _ctx()),
    ),
}

VISUALS = ("plot", "waveform", "circuit diagram", "table", "chart", "architecture diagram", "figure")
UNITS = ("slide", "page", "figure", "lecture page", "presentation slide", "diagram", "course image")
VAGUES = ("that", "this thing", "the earlier one", "it", "my issue", "something", "the topic")
PRONOUNS = ("it", "that", "this", "the same", "the other thing", "whatever comes next", "one")
OUTSIDE = ("weather", "sports scores", "stock price", "horoscope", "restaurant menu", "traffic report", "lottery result")

ROBUSTNESS: Final[dict[str, tuple[tuple[str, dict[str, bool]], ...]]] = {
    "grounded_academic_answer": (
        ("Does the lecture define the ROC for a Z-transform?", _ctx(True)),
        ("What equation relates input and output in this filter?", _ctx(True)),
        ("Need the course-note fact about collision resolution.", _ctx(True)),
        ("Is pooling a learned operation according to our material?", _ctx(True)),
    ),
    "concept_explanation": (
        ("Make graph traversal understandable to a beginner.", _ctx()),
        ("I know the formula but not the intuition; teach it.", _ctx(True, academic=True)),
        ("Pls unpack how a transistor reaches saturation.", _ctx(True)),
        ("Explain normalization without referring to a picture.", _ctx(True)),
    ),
    "exercise_generation": (
        ("Could I get a mini quiz based on this lesson?", _ctx(True, academic=True)),
        ("Invent two new practice tasks about Fourier transforms.", _ctx(True)),
        ("I need problems, not another explanation.", _ctx(True, academic=True)),
        ("Make me a short self-test on linked lists.", _ctx()),
    ),
    "session_planning": (
        ("Map out a focused 50-minute lesson on sampling.", _ctx()),
        ("Turn this topic into a timed tutorial agenda.", _ctx(True, academic=True)),
        ("I have half an hour; structure my CNN revision.", _ctx()),
        ("Lay out a teaching session, not practice questions.", _ctx(True, academic=True)),
    ),
    "explicit_visual_question": (
        ("Examine the plotted signal and explain its behavior.", _ctx(True)),
        ("Use the arrows and labels in the architecture figure.", _ctx(True)),
        ("Which value is highest in the table shown here?", _ctx(True)),
        ("Trace current flow through the circuit drawing.", _ctx(True)),
    ),
    "tutor_discovery": (
        ("Is there a specialist who could teach me Laplace transforms?", _ctx()),
        ("I need help from a human tutor, not a study plan.", _ctx(True)),
        ("Who can coach me on database normalization?", _ctx()),
        ("Look for a suitable Networks tutor.", _ctx()),
    ),
    "scheduling": (
        ("When can the tutor meet me?", _ctx(tutor=True)),
        ("Put the selected lesson on the calendar.", _ctx(tutor=True)),
        ("I chose a tutor; show their open times.", _ctx(tutor=True)),
        ("Arrange the appointment, but do not confirm it for me.", _ctx(tutor=True)),
    ),
    "clarification_or_unsupported": (
        ("Do the thing we discussed.", _ctx()),
        ("I dunno, just help.", _ctx()),
        ("Continue please.", _ctx()),
        ("Can CoursePilot order lunch?", _ctx()),
    ),
}


def _substitutions(index: int) -> dict[str, str]:
    return {
        "course": COURSES[index],
        "topic": TOPICS[index],
        "visual": VISUALS[index],
        "unit": UNITS[index],
        "vague": VAGUES[index],
        "pronoun": PRONOUNS[index],
        "outside": OUTSIDE[index],
    }


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def _frozen_prompt_strings(root: Path) -> set[str]:
    patterns = (
        "*agent*rout*.json",
        "*agent*system*evaluation*.json",
        "supervisor_interpretation*.json",
    )
    strings: set[str] = set()

    def visit(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                visit(child, str(child_key))
        elif isinstance(value, list):
            for child in value:
                visit(child, key)
        elif isinstance(value, str) and key.casefold() in {
            "question",
            "query",
            "message",
            "prompt",
        }:
            strings.add(_norm(value))

    for pattern in patterns:
        for path in (root / "evaluation" / "datasets").glob(pattern):
            visit(json.loads(path.read_text(encoding="utf-8")))
    return strings


def build_dataset(root: Path) -> dict[str, Any]:
    examples: list[dict[str, Any]] = []
    for label in INTENT_LABELS:
        for family_id, split, template, context in FAMILIES[label]:
            for index in range(5):
                message = template.format(**_substitutions(index))
                examples.append(
                    {
                        "example_id": f"{family_id}-{index + 1:02d}",
                        "family_id": family_id,
                        "split": split,
                        "label": label,
                        "message": message,
                        "context": context,
                        "model_input": serialize_classifier_input(message, context),
                    }
                )
    robustness = []
    for label in INTENT_LABELS:
        for index, (message, context) in enumerate(ROBUSTNESS[label], 1):
            robustness.append(
                {
                    "example_id": f"robust-{label}-{index:02d}",
                    "family_id": f"robust-{label}-{index:02d}",
                    "split": "robustness",
                    "label": label,
                    "message": message,
                    "context": context,
                    "model_input": serialize_classifier_input(message, context),
                }
            )
    payload = {
        "schema_version": "1.0",
        "dataset_version": DATASET_VERSION,
        "seed": SEED,
        "labels": list(INTENT_LABELS),
        "context_fields": list(CONTEXT_FIELDS),
        "split_policy": "paraphrase_family_isolation",
        "examples": examples,
        "robustness_subset": robustness,
    }
    validate_dataset(payload, root=root)
    return payload


def validate_dataset(payload: dict[str, Any], *, root: Path) -> dict[str, Any]:
    if payload.get("labels") != list(INTENT_LABELS):
        raise ValueError("intent label map changed")
    examples = payload.get("examples")
    robustness = payload.get("robustness_subset")
    if not isinstance(examples, list) or not isinstance(robustness, list):
        raise ValueError("intent dataset rows are unavailable")
    all_rows = [*examples, *robustness]
    identifiers = [row.get("example_id") for row in all_rows]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("intent example identifiers must be unique")
    family_splits: dict[str, set[str]] = {}
    for row in all_rows:
        if row.get("label") not in INTENT_LABELS:
            raise ValueError("intent dataset contains an unknown label")
        context = row.get("context")
        if not isinstance(context, dict):
            raise ValueError("intent context is unavailable")
        expected = serialize_classifier_input(str(row.get("message") or ""), context)
        if row.get("model_input") != expected:
            raise ValueError("intent preprocessing is not reproducible")
        family_splits.setdefault(str(row.get("family_id")), set()).add(
            str(row.get("split"))
        )
    if any(len(splits) != 1 for splits in family_splits.values()):
        raise ValueError("one paraphrase family crossed data partitions")
    counts = Counter(row["label"] for row in examples)
    if counts != Counter({label: 60 for label in INTENT_LABELS}):
        raise ValueError("intent dataset is not class-balanced")
    split_counts = Counter(row["split"] for row in examples)
    if split_counts != {"train": 320, "validation": 80, "test": 80}:
        raise ValueError("intent dataset split sizes changed")
    frozen = _frozen_prompt_strings(root)
    overlaps = sorted(
        row["example_id"] for row in all_rows if _norm(row["message"]) in frozen
    )
    if overlaps:
        raise ValueError("intent data overlaps frozen routing prompts")
    return {
        "total": len(examples),
        "robustness_total": len(robustness),
        "per_class": dict(sorted(counts.items())),
        "splits": dict(sorted(split_counts.items())),
        "family_count": len({row["family_id"] for row in examples}),
        "frozen_prompt_overlap_count": 0,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)
