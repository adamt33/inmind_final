"""Separate Streamlit entrypoint for the CoursePilot Oral Examination."""

from __future__ import annotations

from typing import Any

import httpx
import streamlit as st

from app.oral_exam_client import (
    OralExamApiUnavailable,
    apply_transcription_to_exam_state,
    get_question_audio,
    get_student_mastery,
    initialize_oral_exam_state,
    reset_oral_exam_state,
    set_current_exam_question,
    start_oral_exam,
    store_question_audio,
    submit_confirmed_answer,
    synthesize_question_audio,
)
from app.streamlit_client import (
    SpeechTranscriptionUnavailable,
    get_api_url,
    transcribe_wav_audio,
)


st.set_page_config(page_title="CoursePilot Oral Exam", page_icon="🎙️")
st.title("🎙️ CoursePilot Oral Exam")
st.caption(
    "A bounded oral examination grounded in your CoursePilot course materials."
)

initialize_oral_exam_state(st.session_state)


def display_citations(citations: Any, *, heading: str = "Sources") -> None:
    """Render only citation labels sanitized by the oral-exam client."""

    if not isinstance(citations, list) or not citations:
        return
    st.markdown(f"**{heading}**")
    for citation in citations:
        if isinstance(citation, dict) and isinstance(citation.get("label"), str):
            st.markdown(f"- {citation['label']}")


def display_grading(grading: Any) -> None:
    """Render the bounded rubric and student-facing feedback."""

    if not isinstance(grading, dict):
        return
    st.subheader("Previous answer feedback")
    st.metric("Score", f"{grading['total_score']}/10")
    scores = grading["scores"]
    first, second, third = st.columns(3)
    first.metric("Factual accuracy", f"{scores['factual_accuracy']}/4")
    second.metric("Completeness", f"{scores['completeness']}/3")
    third.metric(
        "Conceptual understanding",
        f"{scores['conceptual_understanding']}/3",
    )

    sections = (
        ("What was correct", grading.get("correct_points")),
        ("Missing or incorrect", grading.get("missing_or_incorrect_points")),
        ("Misconceptions", grading.get("misconceptions")),
    )
    for heading, items in sections:
        if isinstance(items, list) and items:
            st.markdown(f"**{heading}**")
            for item in items:
                st.markdown(f"- {item}")
    st.info(grading["improvement_feedback"])
    display_citations(grading.get("citations"), heading="Grading sources")


def display_final_report(report: Any) -> None:
    """Render the safe structured report returned by the exam backend."""

    if not isinstance(report, dict):
        return
    st.header("Final oral-exam report")
    st.metric("Overall score", f"{report['overall_score_percent']:.2f}%")
    st.write(report["overall_feedback"])

    per_question = report.get("per_question")
    if isinstance(per_question, list) and per_question:
        st.subheader("Per-question performance")
        for item in per_question:
            label = f"Question {item['question_number']}: {item['score']}/10"
            concept = item.get("concept")
            if concept:
                label += f" — {concept}"
            if item.get("adaptive_follow_up"):
                label += " (adaptive follow-up)"
            st.markdown(f"- {label}")

    report_sections = (
        ("Concepts demonstrated", report.get("concepts_demonstrated")),
        ("Weak concepts observed", report.get("weak_concepts_observed")),
        ("Recovered concepts", report.get("recovered_concepts")),
        ("Remaining weak concepts", report.get("remaining_weak_concepts")),
        ("Misconceptions observed", report.get("misconceptions")),
    )
    for heading, items in report_sections:
        if isinstance(items, list) and items:
            st.subheader(heading)
            for item in items:
                st.markdown(f"- {item}")

    adaptation = report.get("adaptation_history")
    if isinstance(adaptation, list) and adaptation:
        st.subheader("Adaptation history")
        for item in adaptation:
            targets = ", ".join(item.get("adaptive_target_concepts") or [])
            recovery_status = item.get("recovery_status")
            if recovery_status == "recovered":
                description = f"adaptive follow-up recovered: {targets}"
            elif recovery_status == "not_recovered":
                description = f"adaptive follow-up did not recover: {targets}"
            elif item.get("adaptive_follow_up"):
                description = f"adaptive follow-up targeting: {targets}"
            elif item.get("triggered_adaptive_follow_up"):
                description = "identified a weakness for the next question"
            else:
                description = "standard topic progression"
            st.markdown(f"- Question {item['question_number']}: {description}")
    display_citations(report.get("citations"), heading="Exam sources")


def display_updated_mastery(mastery: Any) -> None:
    """Render a compact deterministic mastery summary after exam completion."""

    if not isinstance(mastery, dict):
        return
    concepts = mastery.get("concepts")
    if not isinstance(concepts, list) or not concepts:
        return
    st.subheader("Updated mastery")
    for item in concepts:
        recovery = " — recovered" if item.get("recovered") else ""
        st.markdown(
            f"- **{item['concept']}**: {item['status']} "
            f"({item['mastery_estimate']:.2f}, "
            f"{item['observation_count']} observation(s)){recovery}"
        )


with st.sidebar:
    st.header("Oral Exam")
    if st.button("New Exam", use_container_width=True):
        reset_oral_exam_state(st.session_state)
        st.rerun()
    st.caption("This does not change your CoursePilot chat history.")


if st.session_state.oral_exam_id is None:
    st.subheader("Set up an examination")
    student_id = st.text_input(
        "Student ID",
        value=str(st.session_state.oral_exam_student_id or ""),
        placeholder="For example: student-001",
        help="This is separate from chat threads and exam IDs.",
    )
    course = st.text_input(
        "Course",
        placeholder="For example: Deep Learning",
    )
    topic = st.text_input(
        "Topic",
        placeholder="For example: convolutional neural networks and pooling",
    )
    question_count = st.number_input(
        "Number of questions",
        min_value=1,
        max_value=8,
        value=5,
        step=1,
        help="Adaptive follow-ups count toward this total.",
    )
    if st.button("Start Exam", type="primary"):
        try:
            api_url = get_api_url()
            timeout = httpx.Timeout(120.0, connect=5.0)
            with st.spinner("Preparing a grounded question..."):
                with httpx.Client(timeout=timeout) as client:
                    result = start_oral_exam(
                        client,
                        api_url=api_url,
                        student_id=student_id,
                        course=course,
                        topic=topic,
                        question_count=int(question_count),
                    )
        except (OralExamApiUnavailable, ValueError) as error:
            st.error(str(error))
        else:
            st.session_state.oral_exam_student_id = result["student_id"]
            st.session_state.oral_exam_id = result["exam_id"]
            set_current_exam_question(st.session_state, result["question"])
            st.session_state.oral_exam_progress = result["progress"]
            st.session_state.oral_exam_grading = None
            st.session_state.oral_exam_final_report = None
            st.session_state.oral_exam_mastery = None
            st.rerun()
else:
    progress = st.session_state.oral_exam_progress
    if isinstance(progress, dict):
        st.progress(
            min(
                progress["answered_questions"] / progress["requested_questions"],
                1.0,
            ),
            text=(
                f"Answered {progress['answered_questions']} of "
                f"{progress['requested_questions']} questions"
            ),
        )

    display_grading(st.session_state.oral_exam_grading)

    if st.session_state.oral_exam_final_report is not None:
        display_final_report(st.session_state.oral_exam_final_report)
        display_updated_mastery(st.session_state.oral_exam_mastery)
    else:
        question = st.session_state.oral_exam_question
        if not isinstance(question, dict):
            st.error("The current exam question is unavailable. Start a new exam.")
            st.stop()

        if question.get("adaptive_follow_up"):
            st.warning("Adaptive follow-up: this question targets an identified weakness.")
        question_number = int(question["question_number"])
        st.subheader(f"Question {question['question_number']}")
        st.write(question["question_text"])
        display_citations(question.get("citations"))

        if st.button(
            "🔊 Read question aloud",
            key=f"oral_exam_question_speech_{question_number}",
        ):
            try:
                api_url = get_api_url()
                timeout = httpx.Timeout(90.0, connect=5.0)
                with st.spinner("Preparing spoken question..."):
                    with httpx.Client(timeout=timeout) as client:
                        wav_audio = synthesize_question_audio(
                            client,
                            api_url=api_url,
                            exam_id=st.session_state.oral_exam_id,
                            question_number=question_number,
                        )
                store_question_audio(
                    st.session_state,
                    exam_id=st.session_state.oral_exam_id,
                    question=question,
                    wav_audio=wav_audio,
                )
            except (OralExamApiUnavailable, ValueError):
                st.error(
                    "CoursePilot could not read this question aloud. "
                    "You can continue using the written question."
                )

        question_audio = get_question_audio(
            st.session_state,
            exam_id=st.session_state.oral_exam_id,
            question=question,
        )
        if question_audio is not None:
            st.audio(question_audio, format="audio/wav")

        st.divider()
        st.subheader("Your answer")
        answer_mode = st.radio(
            "Answer method",
            ("Type", "Microphone"),
            horizontal=True,
        )
        editor_key = f"oral_exam_answer_editor_{question_number}"

        if answer_mode == "Microphone":
            language_label = st.selectbox(
                "Speech language",
                ("Auto", "English", "Arabic"),
                index=0,
            )
            language_hint = {
                "Auto": "auto",
                "English": "en",
                "Arabic": "ar",
            }[language_label]
            recording = st.audio_input(
                "Record your answer",
                sample_rate=16000,
                key=f"oral_exam_audio_{question_number}",
            )
            if st.button(
                "Transcribe recording",
                disabled=recording is None,
            ):
                try:
                    api_url = get_api_url()
                    timeout = httpx.Timeout(120.0, connect=5.0)
                    with st.spinner("Transcribing your recording..."):
                        with httpx.Client(timeout=timeout) as client:
                            transcription = transcribe_wav_audio(
                                client,
                                api_url=api_url,
                                wav_audio=recording.getvalue(),
                                language_hint=language_hint,
                            )
                    apply_transcription_to_exam_state(
                        st.session_state,
                        transcript=str(transcription["transcript"]),
                        language=transcription.get("language"),
                        question_number=question_number,
                    )
                except (SpeechTranscriptionUnavailable, ValueError):
                    st.error(
                        "CoursePilot could not transcribe this recording. "
                        "Please record it again or type your answer."
                    )

            transcription_language = (
                st.session_state.oral_exam_transcription_language
            )
            if transcription_language:
                st.caption(f"Transcription language: {transcription_language}")

        answer_text = st.text_area(
            "Editable answer transcript",
            value=str(st.session_state.oral_exam_answer_text or ""),
            height=160,
            key=editor_key,
            help="Typed text and transcribed speech can both be corrected here.",
        )
        st.session_state.oral_exam_answer_text = answer_text
        st.info(
            "Review and correct the transcript before submitting. "
            "Only the confirmed text will be graded."
        )
        confirmation_key = f"oral_exam_confirmed_{question_number}"
        confirmed = st.checkbox(
            "I reviewed this answer and confirm that it represents what I want graded.",
            key=confirmation_key,
        )
        if st.button("Submit confirmed answer", type="primary"):
            if not confirmed:
                st.warning("Confirm the reviewed answer before submitting it for grading.")
            else:
                try:
                    api_url = get_api_url()
                    timeout = httpx.Timeout(180.0, connect=5.0)
                    with st.spinner("Grading against CoursePilot evidence..."):
                        with httpx.Client(timeout=timeout) as client:
                            result = submit_confirmed_answer(
                                client,
                                api_url=api_url,
                                exam_id=st.session_state.oral_exam_id,
                                question_number=question_number,
                                answer_text=answer_text,
                                confirmed=confirmed,
                            )
                except (OralExamApiUnavailable, ValueError) as error:
                    st.error(str(error))
                else:
                    st.session_state.oral_exam_grading = result["grading"]
                    st.session_state.oral_exam_progress = result["progress"]
                    set_current_exam_question(
                        st.session_state,
                        result["next_question"],
                    )
                    st.session_state.oral_exam_final_report = result["final_report"]
                    st.session_state.oral_exam_answer_text = ""
                    st.session_state.oral_exam_transcription_language = None
                    if result["final_report"] is not None:
                        try:
                            with httpx.Client(
                                timeout=httpx.Timeout(20.0, connect=5.0)
                            ) as client:
                                mastery = get_student_mastery(
                                    client,
                                    api_url=get_api_url(),
                                    student_id=(
                                        st.session_state.oral_exam_student_id
                                    ),
                                )
                            affected = {
                                str(concept).casefold()
                                for key in (
                                    "concepts_demonstrated",
                                    "weak_concepts_observed",
                                    "recovered_concepts",
                                    "remaining_weak_concepts",
                                )
                                for concept in result["final_report"].get(key, [])
                            }
                            st.session_state.oral_exam_mastery = {
                                **mastery,
                                "concepts": [
                                    item
                                    for item in mastery["concepts"]
                                    if item["concept"].casefold() in affected
                                ],
                            }
                        except (OralExamApiUnavailable, ValueError):
                            st.session_state.oral_exam_mastery = None
                    st.rerun()
