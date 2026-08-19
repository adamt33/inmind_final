"""Deterministic, synthetic TutorConnect demo directory and matcher."""

from __future__ import annotations

import re
from dataclasses import dataclass

from services.tutor_connect.app.contracts import (
    FindTutoringOptionsInput,
    TutorMatchResult,
    TutorSessionCandidate,
)
from services.tutor_connect.app.course_catalog import normalize_course


@dataclass(frozen=True)
class DemoTutor:
    tutor_id: str
    display_name: str
    specialism: str
    courses: tuple[str, ...]
    topic_terms: tuple[str, ...]


DEMO_TUTORS: tuple[DemoTutor, ...] = (
    DemoTutor(
        tutor_id="demo-tutor-01",
        display_name="Tutor Alpha",
        specialism="Arabic narrative structure and literary elements",
        courses=("Arabic Narrative Elements",),
        topic_terms=("narrative", "plot", "character", "setting", "narrator"),
    ),
    DemoTutor(
        tutor_id="demo-tutor-02",
        display_name="Tutor Beta",
        specialism="Programming fundamentals and object-oriented development",
        courses=("Computer Programming",),
        topic_terms=("java", "variable", "loop", "function", "object"),
    ),
    DemoTutor(
        tutor_id="demo-tutor-03",
        display_name="Tutor Gamma",
        specialism="Data structures and algorithmic problem solving",
        courses=("Data Structures",),
        topic_terms=("stack", "queue", "tree", "graph", "hash", "algorithm"),
    ),
    DemoTutor(
        tutor_id="demo-tutor-04",
        display_name="Tutor Delta",
        specialism="Relational databases and data modeling",
        courses=("Database Systems",),
        topic_terms=("sql", "normalization", "transaction", "index", "er model"),
    ),
    DemoTutor(
        tutor_id="demo-tutor-05",
        display_name="Tutor Epsilon",
        specialism="Deep learning architectures and training",
        courses=("Deep Learning",),
        topic_terms=("cnn", "convolution", "pooling", "rnn", "transformer", "backpropagation"),
    ),
    DemoTutor(
        tutor_id="demo-tutor-06",
        display_name="Tutor Zeta",
        specialism="Electronic circuits and devices",
        courses=("Electronics",),
        topic_terms=("circuit", "diode", "transistor", "amplifier", "op amp"),
    ),
    DemoTutor(
        tutor_id="demo-tutor-07",
        display_name="Tutor Eta",
        specialism="Large language model foundations and applications",
        courses=("Large Language Models",),
        topic_terms=("transformer", "tokenization", "attention", "prompting", "embedding"),
    ),
    DemoTutor(
        tutor_id="demo-tutor-08",
        display_name="Tutor Theta",
        specialism="Machine learning methods and evaluation",
        courses=("Machine Learning",),
        topic_terms=("regression", "classification", "clustering", "svm", "decision tree"),
    ),
    DemoTutor(
        tutor_id="demo-tutor-09",
        display_name="Tutor Iota",
        specialism="Computer networking protocols and routing",
        courses=("Networks",),
        topic_terms=("routing", "tcp", "ip", "osi", "subnetting"),
    ),
    DemoTutor(
        tutor_id="demo-tutor-10",
        display_name="Tutor Kappa",
        specialism="Signals, transforms, and discrete-time systems",
        courses=("Signals and Systems",),
        topic_terms=(
            "z-transform",
            "fourier transform",
            "laplace transform",
            "convolution",
            "sampling",
        ),
    ),
    DemoTutor(
        tutor_id="demo-tutor-11",
        display_name="Tutor Lambda",
        specialism="Software requirements, design, and testing",
        courses=("Software Engineering",),
        topic_terms=("requirements", "uml", "testing", "design pattern", "agile"),
    ),
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


class DeterministicTutorMatcher:
    """Rank synthetic tutors without collecting personal information."""

    def __init__(self, tutors: tuple[DemoTutor, ...] = DEMO_TUTORS):
        self._tutors = tutors

    def find_options(
        self, request: FindTutoringOptionsInput, *, context_request_index: int
    ) -> TutorMatchResult:
        request_terms = _tokens(
            " ".join(
                [request.topic, *request.grounded_learning_objectives]
            )
        )
        canonical_course = normalize_course(request.course)
        scored: list[tuple[int, str, DemoTutor, list[str]]] = []
        for tutor in self._tutors:
            course_match = bool(
                canonical_course
                and canonical_course in tutor.courses
            )
            if not course_match:
                continue
            term_matches = sorted(
                term
                for term in tutor.topic_terms
                if _tokens(term).issubset(request_terms)
            )
            score = 10 + len(term_matches)
            reasons = [f"Supports {canonical_course}"]
            if term_matches:
                reasons.append(
                    "Topic overlap: " + ", ".join(term_matches[:4])
                )
            scored.append((-score, tutor.tutor_id, tutor, reasons))
        scored.sort()
        selected = scored[:3]
        candidates = [
            TutorSessionCandidate(
                tutor_id=tutor.tutor_id,
                tutor_display_name=tutor.display_name,
                tutor_specialism=tutor.specialism,
                supported_course=request.course,
                supported_topic=request.topic,
                proposed_duration_minutes=request.duration_minutes,
                availability_status="placeholder_unconfirmed",
                availability_description=(
                    "Synthetic demo availability only; a later scheduling "
                    "agent must confirm a real slot."
                ),
                timezone=request.timezone,
                match_reasons=reasons,
            )
            for _, _, tutor, reasons in selected
        ]
        limitations = [
            "Tutor identities and availability are synthetic fixtures.",
            "No calendar lookup, booking, email, payment, or academic teaching was performed.",
        ]
        if not candidates:
            limitations.append(
                "No synthetic directory entry matched the supplied course or topic."
            )
        return TutorMatchResult(
            student_session_id=request.student_session_id,
            candidate_options=candidates,
            assumptions=[
                "Learning objectives were already grounded by CoursePilot System A.",
                "Scheduling preferences are non-binding in this initial slice.",
            ],
            limitations=limitations,
            context_request_index=context_request_index,
        )
