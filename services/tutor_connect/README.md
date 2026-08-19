# TutorConnect

TutorConnect is the independent Google ADK Agent System B for CoursePilot. It
accepts objectives already grounded by System A and returns synthetic tutor and
session candidates through the official A2A 1.0 protocol. It does not answer
academic questions, access calendars, book appointments, or send email.

The initial `find_tutoring_options` skill uses a deterministic directory with
explicitly synthetic tutor identities and placeholder availability. Google ADK
`InMemoryRunner` sessions are keyed by the A2A context ID, while the A2A SDK's
`InMemoryTaskStore` maintains task state for the process lifetime.

## Run independently

From the CoursePilot repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn services.tutor_connect.app.main:app --host 127.0.0.1 --port 8010
```

Endpoints:

- Health: `http://127.0.0.1:8010/health`
- Agent Card: `http://127.0.0.1:8010/.well-known/agent-card.json`
- A2A JSON-RPC: `http://127.0.0.1:8010/a2a`

System A uses `app/tutor_connect_client.py` over HTTP/A2A. Neither system
imports the other system's implementation.

## Dependency boundary

Install the isolated service requirements with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r services\tutor_connect\requirements.txt
```

The implementation follows the official A2A Python SDK 1.x task lifecycle:
an initial `Task`, working status, structured `Artifact`, and a terminal status.

## Current limitations

- Availability is a safe fixture and is not a confirmed time slot.
- State is process-local for this first slice.
- Authentication, persistent task storage, Calendar, and Gmail are future work.
- The Dockerfile packages only TutorConnect; a full Compose deployment is not
  part of this slice.
