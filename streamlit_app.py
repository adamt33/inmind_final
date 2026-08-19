"""Small Streamlit client for the CoursePilot conversational FastAPI API."""

from __future__ import annotations

import httpx
import streamlit as st

from app.streamlit_client import (
    BookingResumeUnavailable,
    AttachmentUploadUnavailable,
    CourseCatalogUnavailable,
    CourseThreadCreationUnavailable,
    ExamGeneratorUnavailable,
    SpeechSynthesisUnavailable,
    SpeechTranscriptionUnavailable,
    ThreadHistoryUnavailable,
    ThreadListUnavailable,
    booking_approval_pending,
    build_chat_payload,
    classify_booking_approval_text,
    clear_voice_transcript,
    create_course_thread,
    build_exam_request,
    download_exam_pdf,
    delete_chat_attachment,
    fetch_exam_answer_key,
    fetch_exam_capabilities,
    fetch_course_catalog,
    fetch_chat_threads,
    fetch_thread_snapshot,
    format_activity_event,
    get_api_url,
    generate_exam,
    move_new_voice_state_to_thread,
    parse_chat_response,
    pending_booking_approval_for_thread,
    remember_pending_booking_approval,
    remember_voice_audio,
    remember_voice_transcript,
    resume_booking_approval,
    resolve_pending_booking_approval,
    restore_chat_thread,
    select_tts_language,
    start_new_chat,
    synthesize_answer_audio,
    transcribe_wav_audio,
    upload_chat_attachment,
    voice_transcript_for_thread,
    voice_submission_requested,
)
from app.exam_presentation import (
    format_answer_key_markdown,
    format_student_exam_markdown,
)

st.set_page_config(page_title="CoursePilot", page_icon="🎓")
st.title("🎓 CoursePilot")
st.caption("Ask questions grounded in your CoursePilot course materials.")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_course" not in st.session_state:
    st.session_state.active_course = None
if "course_status" not in st.session_state:
    st.session_state.course_status = "missing"
if "course_change_requested" not in st.session_state:
    st.session_state.course_change_requested = False
if "booking_resume_in_progress" not in st.session_state:
    st.session_state.booking_resume_in_progress = False
if "pending_booking_approvals" not in st.session_state:
    st.session_state.pending_booking_approvals = {}
if "voice_thread_states" not in st.session_state:
    st.session_state.voice_thread_states = {}
if "exam_artifacts_by_thread" not in st.session_state:
    st.session_state.exam_artifacts_by_thread = {}
if "selected_attachment" not in st.session_state:
    st.session_state.selected_attachment = None
if "selected_attachment_signature" not in st.session_state:
    st.session_state.selected_attachment_signature = None
if "attachment_uploader_generation" not in st.session_state:
    st.session_state.attachment_uploader_generation = 0

try:
    api_url = get_api_url()
    with httpx.Client(timeout=httpx.Timeout(15.0, connect=5.0)) as catalog_client:
        course_options = fetch_course_catalog(catalog_client, api_url=api_url)
except (CourseCatalogUnavailable, ValueError):
    course_options = []

with st.sidebar:
    st.header("Chat settings")
    if st.button("New Chat", use_container_width=True):
        start_new_chat(st.session_state)
        st.rerun()
    st.divider()
    st.subheader("Previous chats")
    try:
        api_url = get_api_url()
        with httpx.Client(timeout=httpx.Timeout(15.0, connect=5.0)) as list_client:
            saved_threads = fetch_chat_threads(
                list_client,
                api_url=api_url,
            )
    except (ThreadListUnavailable, ValueError):
        saved_threads = []
        st.caption("Previous chats are temporarily unavailable.")
    if not saved_threads:
        st.caption("No saved chats yet.")
    for saved_thread in saved_threads:
        saved_thread_id = saved_thread.get("thread_id")
        saved_title = saved_thread.get("title")
        if not isinstance(saved_thread_id, str) or not isinstance(
            saved_title, str
        ):
            continue
        if st.button(
            saved_title,
            key=f"saved-chat-{saved_thread_id}",
            use_container_width=True,
        ):
            try:
                api_url = get_api_url()
                with httpx.Client(
                    timeout=httpx.Timeout(15.0, connect=5.0)
                ) as history_client:
                    snapshot = fetch_thread_snapshot(
                        history_client,
                        api_url=api_url,
                        thread_id=saved_thread_id,
                    )
            except (ThreadHistoryUnavailable, ValueError) as error:
                st.warning(str(error))
            else:
                restore_chat_thread(
                    st.session_state,
                    thread_id=saved_thread_id,
                    messages=snapshot["messages"],
                    active_course=snapshot["active_course"],
                    course_status=snapshot["course_status"],
                )
                st.rerun()


active_course = st.session_state.active_course
course_status = st.session_state.course_status
course_ready = (
    isinstance(active_course, str)
    and bool(active_course.strip())
    and course_status == "valid"
)

if not course_options:
    st.warning("Course selection is temporarily unavailable.")
elif not course_ready:
    if st.session_state.messages:
        if course_status == "conflicting":
            st.warning(
                "This legacy conversation contains conflicting course context. "
                "Its messages remain readable, but start a new course chat to continue."
            )
        else:
            st.warning(
                "This legacy conversation has no reliable active course. Its "
                "messages remain readable, but start a new course chat to continue."
            )
    st.subheader("What course would you like help with?")
    selected_course = st.selectbox(
        "Course",
        options=[None, *course_options],
        index=0,
        format_func=lambda value: "Select one course" if value is None else value,
        key="new_chat_course_selector",
    )
    if st.button(
        "Start course chat",
        disabled=selected_course is None,
        use_container_width=True,
    ):
        try:
            api_url = get_api_url()
            with httpx.Client(
                timeout=httpx.Timeout(15.0, connect=5.0)
            ) as thread_client:
                created = create_course_thread(
                    thread_client,
                    api_url=api_url,
                    course=str(selected_course),
                )
        except (CourseThreadCreationUnavailable, ValueError):
            st.error("CoursePilot could not create this course chat.")
        else:
            restore_chat_thread(
                st.session_state,
                thread_id=created["thread_id"],
                messages=[],
                active_course=created["active_course"],
                course_status="valid",
            )
            st.rerun()
else:
    st.success(f"Active course: {active_course}")
    if not st.session_state.course_change_requested:
        if st.button("Change course"):
            st.session_state.course_change_requested = True
            st.rerun()
    else:
        st.warning(
            "Changing course starts a new chat. The current conversation remains unchanged."
        )
        changed_course = st.selectbox(
            "New course",
            options=[course for course in course_options if course != active_course],
            key=f"change_course_{st.session_state.thread_id}",
        )
        confirm_change, cancel_change = st.columns(2)
        if confirm_change.button("Confirm new course"):
            try:
                api_url = get_api_url()
                with httpx.Client(
                    timeout=httpx.Timeout(15.0, connect=5.0)
                ) as thread_client:
                    created = create_course_thread(
                        thread_client,
                        api_url=api_url,
                        course=changed_course,
                    )
            except (CourseThreadCreationUnavailable, ValueError):
                st.error("CoursePilot could not create this course chat.")
            else:
                start_new_chat(st.session_state)
                restore_chat_thread(
                    st.session_state,
                    thread_id=created["thread_id"],
                    messages=[],
                    active_course=created["active_course"],
                    course_status="valid",
                )
                st.rerun()
        if cancel_change.button("Keep current course"):
            st.session_state.course_change_requested = False
            st.rerun()


if course_ready and isinstance(active_course, str):
    try:
        api_url = get_api_url()
        with httpx.Client(timeout=httpx.Timeout(15.0, connect=5.0)) as exam_client:
            exam_capabilities = fetch_exam_capabilities(
                exam_client,
                api_url=api_url,
                course=active_course,
            )
    except (ExamGeneratorUnavailable, ValueError):
        exam_capabilities = None
    if isinstance(exam_capabilities, dict) and exam_capabilities.get("enabled") is True:
        with st.expander("Generate Exam"):
            with st.form(f"exam_generator_form_{active_course}"):
                topics_text = st.text_input(
                    "Exam topics",
                    placeholder="Z-transform, convolution",
                )
                exam_question_count = st.number_input(
                    "Question count", min_value=1, max_value=50, value=3, step=1
                )
                exam_difficulty = st.selectbox(
                    "Exam difficulty",
                    options=exam_capabilities.get("difficulties", []),
                )
                exam_question_types = st.multiselect(
                    "Question types",
                    options=exam_capabilities.get("question_types", []),
                    default=[
                        value
                        for value in ("conceptual", "calculation")
                        if value in exam_capabilities.get("question_types", [])
                    ]
                    or list(exam_capabilities.get("question_types", []))[:1],
                )
                exam_duration = st.number_input(
                    "Requested duration (minutes)",
                    min_value=1,
                    max_value=600,
                    value=60,
                    step=5,
                    help="This is your requested duration, not a historical exam duration.",
                )
                specify_marks = st.checkbox("Specify total marks", value=False)
                exam_total_marks = st.number_input(
                    "Total marks",
                    min_value=1,
                    max_value=1000,
                    value=100,
                    disabled=not specify_marks,
                )
                if exam_capabilities.get("past_exam_style_available") is True:
                    past_exam_style = st.checkbox(
                        "Use audited past-exam structure", value=False
                    )
                else:
                    past_exam_style = False
                if exam_capabilities.get("assignment_style_available") is True:
                    assignment_style = st.checkbox(
                        "Use audited assignment practice structure", value=True
                    )
                else:
                    assignment_style = False
                submit_exam = st.form_submit_button("Generate Exam")
            if submit_exam:
                try:
                    payload = build_exam_request(
                        thread_id=str(st.session_state.thread_id),
                        course=str(active_course),
                        topics=[
                            item.strip()
                            for item in topics_text.split(",")
                            if item.strip()
                        ],
                        question_count=int(exam_question_count),
                        difficulty=str(exam_difficulty),
                        question_types=list(exam_question_types),
                        duration_minutes=int(exam_duration),
                        total_marks=(
                            int(exam_total_marks) if specify_marks else None
                        ),
                        past_exam_style=bool(past_exam_style),
                        assignment_style=bool(assignment_style),
                    )
                    api_url = get_api_url()
                    with httpx.Client(
                        timeout=httpx.Timeout(120.0, connect=5.0)
                    ) as exam_client:
                        generated_exam = generate_exam(
                            exam_client, api_url=api_url, payload=payload
                        )
                    artifacts = dict(st.session_state.exam_artifacts_by_thread)
                    artifacts[str(st.session_state.thread_id)] = {
                        **generated_exam,
                        "answer_key": None,
                        "answer_key_revealed": False,
                        "student_pdf": None,
                        "answer_key_pdf": None,
                    }
                    st.session_state.exam_artifacts_by_thread = artifacts
                except (ExamGeneratorUnavailable, ValueError):
                    st.error("CoursePilot could not create this exam safely.")
            current_exam = st.session_state.exam_artifacts_by_thread.get(
                str(st.session_state.thread_id)
            )
            if isinstance(current_exam, dict):
                metadata = current_exam.get("exam")
                student_exam = current_exam.get("student_exam")
                if isinstance(metadata, dict):
                    st.success("The validated structured exam is ready.")
                    safe_exam_activity = current_exam.get("activity")
                    if isinstance(safe_exam_activity, list) and safe_exam_activity:
                        with st.expander("Exam generation activity"):
                            for activity_name in safe_exam_activity:
                                label = str(activity_name).replace("_", " ").capitalize()
                                st.caption(f"✓ {label}")
                    if isinstance(student_exam, dict):
                        student_markdown = format_student_exam_markdown(student_exam)
                        st.markdown(student_markdown)
                        st.download_button(
                            "Download student exam (Markdown)",
                            data=student_markdown.encode("utf-8"),
                            file_name=f"coursepilot-{metadata.get('exam_id')}-student-exam.md",
                            mime="text/markdown",
                            key=f"student-exam-markdown-{metadata.get('exam_id')}",
                        )

                    answer_key_revealed = current_exam.get("answer_key_revealed") is True
                    answer_key = current_exam.get("answer_key")
                    if not answer_key_revealed or not isinstance(answer_key, dict):
                        st.caption("Answer key hidden")
                        if st.button(
                            "Reveal answer key",
                            key=f"reveal-answer-key-{metadata.get('exam_id')}",
                        ):
                            try:
                                api_url = get_api_url()
                                with httpx.Client(
                                    timeout=httpx.Timeout(30.0, connect=5.0)
                                ) as exam_client:
                                    protected = fetch_exam_answer_key(
                                        exam_client,
                                        api_url=api_url,
                                        exam_id=str(metadata.get("exam_id")),
                                        thread_id=str(st.session_state.thread_id),
                                    )
                                artifacts = dict(st.session_state.exam_artifacts_by_thread)
                                updated = dict(current_exam)
                                updated["answer_key"] = protected["answer_key"]
                                updated["answer_key_revealed"] = True
                                updated["pdf_availability"] = protected["pdf_availability"]
                                artifacts[str(st.session_state.thread_id)] = updated
                                st.session_state.exam_artifacts_by_thread = artifacts
                                st.rerun()
                            except (ExamGeneratorUnavailable, ValueError):
                                st.error("CoursePilot could not reveal this answer key safely.")
                    else:
                        answer_key_markdown = format_answer_key_markdown(answer_key)
                        st.markdown(answer_key_markdown)
                        st.download_button(
                            "Download answer key (Markdown)",
                            data=answer_key_markdown.encode("utf-8"),
                            file_name=f"coursepilot-{metadata.get('exam_id')}-answer-key.md",
                            mime="text/markdown",
                            key=f"answer-key-markdown-{metadata.get('exam_id')}",
                        )
                        if st.button(
                            "Hide answer key",
                            key=f"hide-answer-key-{metadata.get('exam_id')}",
                        ):
                            artifacts = dict(st.session_state.exam_artifacts_by_thread)
                            updated = dict(current_exam)
                            updated["answer_key"] = None
                            updated["answer_key_revealed"] = False
                            artifacts[str(st.session_state.thread_id)] = updated
                            st.session_state.exam_artifacts_by_thread = artifacts
                            st.rerun()

                    student_pdf = current_exam.get("student_pdf")
                    answer_key_pdf = current_exam.get("answer_key_pdf")
                    if isinstance(student_pdf, bytes) and isinstance(answer_key_pdf, bytes):
                        st.download_button(
                            "Download student exam (PDF)",
                            data=student_pdf,
                            file_name=str(metadata.get("student_filename")),
                            mime="application/pdf",
                            key=f"student-exam-pdf-{metadata.get('exam_id')}",
                        )
                        st.download_button(
                            "Download answer key (PDF)",
                            data=answer_key_pdf,
                            file_name=str(metadata.get("answer_key_filename")),
                            mime="application/pdf",
                            key=f"answer-key-pdf-{metadata.get('exam_id')}",
                        )
                    elif st.button(
                        "Prepare optional PDF exports",
                        key=f"prepare-exam-pdfs-{metadata.get('exam_id')}",
                    ):
                        try:
                            api_url = get_api_url()
                            with httpx.Client(
                                timeout=httpx.Timeout(60.0, connect=5.0)
                            ) as exam_client:
                                prepared_student = download_exam_pdf(
                                    exam_client,
                                    api_url=api_url,
                                    exam_id=str(metadata.get("exam_id")),
                                    thread_id=str(st.session_state.thread_id),
                                    kind="student",
                                )
                                prepared_key = download_exam_pdf(
                                    exam_client,
                                    api_url=api_url,
                                    exam_id=str(metadata.get("exam_id")),
                                    thread_id=str(st.session_state.thread_id),
                                    kind="answer-key",
                                )
                            artifacts = dict(st.session_state.exam_artifacts_by_thread)
                            updated = dict(current_exam)
                            updated["student_pdf"] = prepared_student
                            updated["answer_key_pdf"] = prepared_key
                            artifacts[str(st.session_state.thread_id)] = updated
                            st.session_state.exam_artifacts_by_thread = artifacts
                            st.rerun()
                        except (ExamGeneratorUnavailable, ValueError):
                            st.warning(
                                "The structured exam is ready, but optional PDFs are unavailable."
                            )


def display_assistant_details(message: dict[str, object]) -> None:
    """Render citations and safe activity; answer Markdown owns content."""

    plan = message.get("session_plan")
    concept_explanation = message.get("concept_explanation")
    exercise_set = message.get("exercise_set")
    citations = message.get("citations")
    if (
        not isinstance(plan, dict)
        and not isinstance(concept_explanation, dict)
        and not isinstance(exercise_set, dict)
        and isinstance(citations, list)
        and citations
    ):
        st.markdown("**Sources**")
        for citation in citations:
            st.markdown(f"- {citation}")

    activity = message.get("activity")
    if isinstance(activity, list) and activity:
        with st.expander("How CoursePilot handled this"):
            for event in activity:
                if not isinstance(event, dict):
                    continue
                line = format_activity_event(event)
                if line:
                    st.markdown(line)

    voice_audio = message.get("voice_audio")
    if isinstance(voice_audio, bytes):
        st.audio(voice_audio, format="audio/wav")


def add_spoken_answer(
    assistant_message: dict[str, object],
    *,
    thread_id: str,
    language: str,
) -> None:
    """Attach optional transient TTS without affecting the text chat result."""

    try:
        api_url = get_api_url()
        timeout = httpx.Timeout(90.0, connect=5.0)
        with st.spinner("Preparing spoken answer..."):
            with httpx.Client(timeout=timeout) as client:
                wav_audio = synthesize_answer_audio(
                    client,
                    api_url=api_url,
                    answer=str(assistant_message["content"]),
                    language=language,
                )
        assistant_message["voice_audio"] = wav_audio
        answer = str(assistant_message["content"])
        occurrence = sum(
            1
            for message in st.session_state.messages
            if message.get("role") == "assistant"
            and str(message.get("content") or "") == answer
        )
        remember_voice_audio(
            st.session_state,
            thread_id=thread_id,
            answer=answer,
            wav_audio=wav_audio,
            occurrence=occurrence,
        )
    except (SpeechSynthesisUnavailable, ValueError):
        st.warning(
            "CoursePilot could not prepare spoken playback. "
            "The complete text answer is still available."
        )


def submit_chat_message(
    prompt: str,
    course: str,
    *,
    voice_language: str | None = None,
) -> bool:
    """Submit typed or transcribed text through the unchanged chat endpoint."""

    user_message = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_message)
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = build_chat_payload(
        prompt,
        thread_id=st.session_state.thread_id,
        course=course,
        attachment_id=(
            str(st.session_state.selected_attachment.get("attachment_id"))
            if isinstance(st.session_state.selected_attachment, dict)
            else None
        ),
    )
    try:
        api_url = get_api_url()
        timeout = httpx.Timeout(120.0, connect=5.0)
        with st.spinner("CoursePilot is working..."):
            with httpx.Client(timeout=timeout) as client:
                response = client.post(f"{api_url}/chat", json=payload)
                response.raise_for_status()
                result = parse_chat_response(response.json())
    except (httpx.HTTPError, ValueError):
        st.error(
            "CoursePilot could not complete this request. "
            "Check that the FastAPI service is running, then try again."
        )
        return False

    previous_thread_id = st.session_state.thread_id
    st.session_state.thread_id = result["thread_id"]
    if previous_thread_id is None:
        move_new_voice_state_to_thread(
            st.session_state,
            thread_id=result["thread_id"],
        )
    assistant_message = {
        "role": "assistant",
        "content": result["answer"],
        "citations": result["citations"],
        "activity": result["activity"],
        "status": result["status"],
        "tutor_options": result["tutor_options"],
        "available_slots": result["available_slots"],
        "booking_workflow": result["booking_workflow"],
        "booking_result": result["booking_result"],
        "approval_required": result["approval_required"],
        "session_plan": result["session_plan"],
        "concept_explanation": result["concept_explanation"],
        "exercise_set": result["exercise_set"],
        "evidence_mode": result["evidence_mode"],
        "visual_units_used": result["visual_units_used"],
    }
    st.session_state.messages.append(assistant_message)
    if isinstance(st.session_state.selected_attachment, dict):
        st.session_state.selected_attachment = None
        st.session_state.selected_attachment_signature = None
        st.session_state.attachment_uploader_generation += 1
    if voice_language is not None:
        add_spoken_answer(
            assistant_message,
            thread_id=result["thread_id"],
            language=voice_language,
        )
    if booking_approval_pending(assistant_message):
        remember_pending_booking_approval(
            st.session_state,
            response={"thread_id": result["thread_id"], **assistant_message},
        )
    with st.chat_message("assistant"):
        st.markdown(result["answer"])
        display_assistant_details(assistant_message)
    return True


def submit_booking_decision(
    decision: str,
    *,
    thread_id: str,
    voice_language: str | None = None,
) -> bool:
    """Resume one paused booking without adding a synthetic user message."""

    if thread_id != st.session_state.thread_id:
        st.error("The pending booking conversation is unavailable.")
        return False
    if st.session_state.booking_resume_in_progress:
        return False
    st.session_state.booking_resume_in_progress = True
    try:
        api_url = get_api_url()
        timeout = httpx.Timeout(120.0, connect=5.0)
        with st.spinner("Applying your booking decision..."):
            with httpx.Client(timeout=timeout) as client:
                result = resume_booking_approval(
                    client,
                    api_url=api_url,
                    thread_id=thread_id,
                    decision=decision,
                )
    except (BookingResumeUnavailable, ValueError):
        st.error("CoursePilot could not apply this booking decision safely.")
        return False
    finally:
        st.session_state.booking_resume_in_progress = False

    assistant_message = {
        "role": "assistant",
        "content": result["answer"],
        "citations": result["citations"],
        "activity": result["activity"],
        "status": result["status"],
        "tutor_options": result["tutor_options"],
        "available_slots": result["available_slots"],
        "booking_workflow": result["booking_workflow"],
        "booking_result": result["booking_result"],
        "approval_required": result["approval_required"],
        "session_plan": result["session_plan"],
        "concept_explanation": result["concept_explanation"],
        "exercise_set": result["exercise_set"],
        "evidence_mode": result["evidence_mode"],
        "visual_units_used": result["visual_units_used"],
    }
    st.session_state.messages.append(assistant_message)
    if voice_language is not None:
        add_spoken_answer(
            assistant_message,
            thread_id=thread_id,
            language=voice_language,
        )
    resolve_pending_booking_approval(st.session_state, thread_id=thread_id)
    return True


for stored_message in st.session_state.messages:
    role = stored_message.get("role")
    if role not in {"user", "assistant"}:
        continue
    with st.chat_message(role):
        st.markdown(str(stored_message.get("content") or ""))
        if role == "assistant":
            display_assistant_details(stored_message)

latest_assistant = next(
    (
        item
        for item in reversed(st.session_state.messages)
        if item.get("role") == "assistant"
    ),
    None,
)

# Migrate a safe approval response already held by this Streamlit session. This
# also repairs a live session created before explicit approval UI state existed.
if (
    pending_booking_approval_for_thread(
        st.session_state,
        thread_id=st.session_state.thread_id,
    )
    is None
    and isinstance(latest_assistant, dict)
    and latest_assistant.get("status") == "approval_required"
    and isinstance(latest_assistant.get("booking_workflow"), dict)
):
    remember_pending_booking_approval(
        st.session_state,
        response={"thread_id": st.session_state.thread_id, **latest_assistant},
    )

pending_approval = pending_booking_approval_for_thread(
    st.session_state,
    thread_id=st.session_state.thread_id,
)

approval_pending = pending_approval is not None
if approval_pending:
    st.caption(
        "Type an exact confirmation/cancellation phrase, or ask an academic "
        "question without changing the pending booking."
    )
else:
    st.caption("Or ask by voice")

uploaded_attachment = st.file_uploader(
    "Attach image or PDF",
    type=["png", "jpg", "jpeg", "pdf"],
    accept_multiple_files=False,
    disabled=not course_ready,
    key=f"fresh_attachment_{st.session_state.attachment_uploader_generation}",
)
if uploaded_attachment is not None and course_ready:
    signature = (
        uploaded_attachment.name,
        uploaded_attachment.type,
        uploaded_attachment.size,
    )
    if signature != st.session_state.selected_attachment_signature:
        try:
            api_url = get_api_url()
            with httpx.Client(timeout=httpx.Timeout(30.0, connect=5.0)) as upload_client:
                metadata = upload_chat_attachment(
                    upload_client,
                    api_url=api_url,
                    thread_id=str(st.session_state.thread_id),
                    filename=uploaded_attachment.name,
                    media_type=uploaded_attachment.type,
                    content=uploaded_attachment.getvalue(),
                )
        except (AttachmentUploadUnavailable, ValueError) as error:
            st.error(str(error))
        else:
            st.session_state.selected_attachment = metadata
            st.session_state.selected_attachment_signature = signature

selected_attachment = st.session_state.selected_attachment
if isinstance(selected_attachment, dict):
    size_mib = int(selected_attachment["byte_size"]) / (1024 * 1024)
    details = (
        f"{selected_attachment['filename']} - {selected_attachment['media_type']} - "
        f"{size_mib:.2f} MiB"
    )
    if isinstance(selected_attachment.get("page_count"), int):
        details += f" - {selected_attachment['page_count']} page(s)"
    st.caption(f"Selected attachment: {details}")
    if st.button("Remove attachment", key="remove_fresh_attachment"):
        try:
            api_url = get_api_url()
            with httpx.Client(timeout=httpx.Timeout(15.0, connect=5.0)) as remove_client:
                delete_chat_attachment(
                    remove_client,
                    api_url=api_url,
                    thread_id=str(st.session_state.thread_id),
                    attachment_id=str(selected_attachment["attachment_id"]),
                )
        except AttachmentUploadUnavailable as error:
            st.warning(str(error))
        else:
            st.session_state.selected_attachment = None
            st.session_state.selected_attachment_signature = None
            st.session_state.attachment_uploader_generation += 1
            st.rerun()
speech_language_label = st.selectbox(
    "Speech language",
    ("Auto", "English", "Arabic"),
    index=0,
)
speech_language_hint = {
    "Auto": "auto",
    "English": "en",
    "Arabic": "ar",
}[speech_language_label]
voice_recording = st.audio_input(
    "Record a voice question",
    sample_rate=16000,
    disabled=not course_ready,
)
transcribe_voice = st.button(
    "Transcribe recording",
    disabled=voice_recording is None or not course_ready,
)
voice_prompt: str | None = None
voice_tts_language: str | None = None
if voice_submission_requested(
    has_recording=voice_recording is not None,
    send_clicked=transcribe_voice,
):
    try:
        api_url = get_api_url()
        timeout = httpx.Timeout(120.0, connect=5.0)
        with st.spinner("Transcribing your recording..."):
            with httpx.Client(timeout=timeout) as client:
                transcription = transcribe_wav_audio(
                    client,
                    api_url=api_url,
                    wav_audio=voice_recording.getvalue(),
                    language_hint=speech_language_hint,
                )
        detected_language = transcription.get("language")
        remember_voice_transcript(
            st.session_state,
            thread_id=st.session_state.thread_id,
            transcript=str(transcription["transcript"]),
            language=(
                str(detected_language)
                if isinstance(detected_language, str)
                else None
            ),
        )
        editor_thread = str(st.session_state.thread_id or "new")
        st.session_state[f"voice_transcript_editor_{editor_thread}"] = str(
            transcription["transcript"]
        )
    except (SpeechTranscriptionUnavailable, ValueError):
        st.error(
            "CoursePilot could not transcribe this recording. "
            "Please record it again or use text chat."
        )

voice_draft = voice_transcript_for_thread(
    st.session_state,
    thread_id=st.session_state.thread_id,
)
if voice_draft is not None:
    detected_language = voice_draft.get("language")
    if speech_language_hint == "auto" and detected_language:
        detected_label = {
            "en": "English",
            "ar": "Arabic",
        }.get(str(detected_language), str(detected_language))
        st.caption(f"Detected transcription language: {detected_label}")
    elif speech_language_hint != "auto":
        st.caption(f"Speech language hint: {speech_language_label}")
    editor_thread = str(st.session_state.thread_id or "new")
    reviewed_transcript = st.text_area(
        "Editable voice transcript",
        value=str(voice_draft["transcript"]),
        key=f"voice_transcript_editor_{editor_thread}",
        help="Review and correct this text before explicitly sending it.",
    )
    st.info(
        "Review and correct the transcript before submitting. "
        "Only the reviewed text will be sent to CoursePilot."
    )
    send_voice = st.button(
        "Send voice question",
        disabled=not reviewed_transcript.strip() or not course_ready,
    )
    if send_voice:
        remember_voice_transcript(
            st.session_state,
            thread_id=st.session_state.thread_id,
            transcript=reviewed_transcript,
            language=(
                str(detected_language)
                if isinstance(detected_language, str)
                else None
            ),
        )
        voice_prompt = reviewed_transcript.strip()
        voice_tts_language = select_tts_language(
            detected_language=(
                str(detected_language)
                if isinstance(detected_language, str)
                else None
            ),
        )

typed_prompt = st.chat_input(
    (
        "Type confirm or cancel"
        if approval_pending
        else "Ask CoursePilot a question"
        if course_ready
        else "Select a course to begin"
    ),
    disabled=(
        bool(st.session_state.booking_resume_in_progress) or not course_ready
    ),
)
prompt = voice_prompt or typed_prompt
if prompt:
    submitted_by_voice = voice_prompt is not None
    if approval_pending:
        pending_thread_id = str(pending_approval["thread_id"])
        booking_decision = classify_booking_approval_text(prompt)
        if booking_decision in {"confirm", "cancel"}:
            user_message = {"role": "user", "content": prompt}
            st.session_state.messages.append(user_message)
            with st.chat_message("user"):
                st.markdown(prompt)
            if submit_booking_decision(
                booking_decision,
                thread_id=pending_thread_id,
                voice_language=voice_tts_language,
            ):
                if submitted_by_voice:
                    clear_voice_transcript(
                        st.session_state,
                        thread_id=st.session_state.thread_id,
                    )
                st.rerun()
        elif booking_decision == "ambiguous":
            st.session_state.messages.extend(
                [
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "content": (
                            "I did not change the booking. Type an exact "
                            "confirmation phrase such as 'confirm', or an exact "
                            "cancellation phrase such as 'cancel'."
                        ),
                        "citations": [],
                        "activity": [],
                        "status": "approval_required",
                        "approval_required": True,
                        "booking_workflow": pending_approval["summary"],
                    },
                ]
            )
            if submitted_by_voice:
                clear_voice_transcript(
                    st.session_state,
                    thread_id=st.session_state.thread_id,
                )
            st.rerun()
        else:
            completed = submit_chat_message(
                prompt,
                str(active_course),
                voice_language=voice_tts_language,
            )
            if submitted_by_voice and completed:
                clear_voice_transcript(
                    st.session_state,
                    thread_id=st.session_state.thread_id,
                )
    else:
        completed = submit_chat_message(
            prompt,
            str(active_course),
            voice_language=voice_tts_language,
        )
        if submitted_by_voice and completed:
            clear_voice_transcript(
                st.session_state,
                thread_id=st.session_state.thread_id,
            )
