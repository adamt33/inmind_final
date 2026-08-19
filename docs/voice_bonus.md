# CoursePilot Voice Interface Bonus

## Architecture

The voice interface is a thin input/output layer around the existing CoursePilot
chat path. It does not add an agent or change routing, retrieval, scheduling, or
conversation persistence.

```text
Streamlit microphone
  -> POST /speech/transcribe
  -> Faster-Whisper small (CPU, INT8)
  -> editable per-thread transcript
  -> explicit Send voice question
  -> existing POST /chat or POST /chat/booking-resume
  -> existing LangGraph/MCP/RAG response
  -> POST /speech/synthesize
  -> Gemini 3.1 Flash TTS Preview (Kore voice)
  -> transient WAV audio player
```

Ordinary typed chat still uses `POST /chat` directly and does not invoke either
speech endpoint. Oral Exam continues to use its server-known question-only TTS
endpoint.

## User flow

1. Choose Auto, English, or Arabic as the speech-recognition hint.
2. Record a question with the built-in Streamlit microphone widget.
3. Click **Transcribe recording**.
4. Review and, if necessary, correct the **Editable voice transcript**.
5. Click **Send voice question**. Nothing is sent before this action.
6. CoursePilot processes the reviewed text through the normal chat path.
7. The grounded text answer and citations remain the primary response.
8. When answer speech succeeds, a WAV player appears beneath that assistant
   message. A TTS failure never removes or changes the text answer.

## Safety decisions

- Microphone WAV data is validated as uncompressed PCM WAV, with allowlisted
  MIME types, a 10 MiB limit, a 120-second duration limit, and a non-silence
  check before Faster-Whisper runs.
- Audio is processed in memory with `BytesIO`. CoursePilot creates no temporary
  recording file, so no audio file can be left behind.
- Raw microphone bytes never enter Streamlit chat messages, LangGraph state,
  MongoDB history, activity events, or logs.
- Voice drafts are text-only and scoped to the active Streamlit thread. Reruns
  do not retranscribe, resend, or resynthesize automatically.
- Exact reviewed `confirm` and `cancel` transcripts use the existing same-thread
  booking-resume endpoint. They never become LangGraph `HumanMessage` objects.
  Ambiguous approval language cannot authorize Calendar or Gmail side effects.
- Academic voice questions during a pending approval use normal chat and leave
  the approval pending.
- Spoken text is derived deterministically from the public assistant answer.
  Markdown formatting, `[S1]`-style markers, URLs, Sources, and the activity
  section are removed. No LLM rewrites the answer for speech.
- TTS input is bounded to 8,000 characters, execution is bounded to 90 seconds,
  and all provider failures are returned as one sanitized error.
- Generated WAV bytes are transient Streamlit session data associated with the
  exact assistant answer. Restoring backend history never regenerates audio.

## Start commands

From the repository root in separate PowerShell terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.chat_api:app --host 127.0.0.1 --port 8000
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The local Faster-Whisper model is loaded only on the first transcription. Answer
TTS uses the existing Google GenAI configuration and is called only after an
explicitly submitted voice turn.

## Exact live demonstration

1. Open `http://localhost:8501`.
2. Select **Signals and Systems** in the course field if desired.
3. Leave **Speech language** as **Auto** (or select English explicitly).
4. Record: “Explain the inverse Z-transform using the Signals and Systems
   materials.”
5. Click **Transcribe recording**.
6. Verify that the transcript is visible and editable; correct it if needed.
7. Click **Send voice question** exactly once.
8. Verify one grounded answer and its citations, then play the WAV audio.
9. Record a follow-up in the same chat, review it, and send it.
10. Verify that the returned answer uses the same thread and conversation
    context.

For the scheduling safety demonstration, pause a booking at approval, record the
word “confirm,” verify it visibly in the editor, and explicitly submit it. The
request must go to the dedicated booking-resume path exactly once. Repeat in a
fresh proposal with “cancel” to verify cancellation without provider side
effects.

## Verification and limitations

The deterministic test suite uses injected transcription, graph, TTS, Calendar,
and Gmail boundaries; it performs no external provider calls. It covers the real
FastAPI endpoints and the Streamlit review/rerun path. Browser microphone capture
and speaker playback cannot be automated reliably by Streamlit AppTest, so the
final microphone/playback demonstration remains a manual browser check.

The focused voice, speech, Streamlit, chat/SSE, graph, scheduling, TutorConnect,
MCP, and Oral Exam regression command completed with **275 passed** and **48
warnings** in **15.72 seconds**. The warnings are dependency deprecations from
Starlette/httpx and the A2A SDK; there were no test failures.

Faster-Whisper remains the `small` CPU/INT8 production ASR baseline. Its known
Arabic-English code-switch limitations remain. TTS uses one fixed Kore educator
voice; detected English or Arabic is passed safely, but pronunciation quality must
be verified manually. Generated speech is not persisted, so audio from a prior
process/session may be unavailable after restoration and is never regenerated
automatically. No latency or ASR-accuracy claim is made without a live measured
run or the separate frozen ASR benchmarks.
