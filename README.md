# CoursePilot

CoursePilot is a grounded, multi-agent tutoring platform for university
students. It turns lecture material into cited explanations, practice
exercises, tutoring plans, visual explanations, tutor-matching workflows, and
optional structured exams. Its central rule is simple: academic responses must
be supported by the student's selected course material, and external actions
must remain under explicit human control.

The current system covers **11 courses**, **141 documents**, and **4,092 indexed
evidence units**. Signals and Systems is the flagship demonstration course, but
the same architecture and contracts operate across all supported courses,
including Arabic Narrative Elements.

## What CoursePilot can do

- Answer academic questions with page- or slide-level citations.
- Explain difficult concepts using structured objectives, equations, examples,
  misconceptions, and source references.
- Generate course-aware exercises, hints, and worked answers using the active
  course's supported skill profile.
- Build grounded tutoring-session plans with objectives, agendas, practice, and
  sources.
- Interpret an explicitly requested figure, plot, circuit, table, or slide using
  the exact retrieved visual unit.
- Find synthetic tutor options through an independent Google ADK/A2A agent.
- List availability and create a Calendar event and Gmail confirmation only
  after explicit human approval.
- Maintain conversation, mastery, and workflow state in MongoDB.
- Support English and Arabic text, voice input/output, and an Oral Exam mode.
- Generate an optional validated student exam and separate answer key using
  lecture evidence plus course-authorized past-exam and assignment structure.

CoursePilot is intended for students who need course-specific help and for
instructors or reviewers who need to inspect where each answer came from. It is
not a general-purpose search engine, and it does not treat model output as an
academic authority.

## Architecture

```mermaid
flowchart LR
    Student[Student] --> UI[Streamlit UI\n:8501]

    subgraph SystemA[Agent System A - FastAPI + LangGraph :8000]
        Guard[Input / output guards]
        Supervisor[Gemini Supervisor]
        Specialists[Academic, planning,\nmultimodal and scheduling specialists]
        HITL[Human approval checkpoint]
        Guard --> Supervisor --> Specialists --> HITL
    end

    UI --> Guard
    Specialists --> MCP[MCP server\n:8002]
    MCP --> Qdrant[(Qdrant Corpus v2\n:6333)]
    MCP --> Embed[Ollama embeddings\nNomic + BGE-M3\n:11434]
    Specialists --> B[Agent System B\nTutorConnect ADK/A2A\n:8010]
    Specialists --> Mongo[(MongoDB\nthreads, mastery, checkpoints)]
    Specialists --> Terra[GPT-5.6 Terra\nprimary academic generation]
    Supervisor --> Gemini[Gemini\nsupervision and bounded fallback]
    HITL -->|approved booking tools| MCP
    MCP --> Google[Google Calendar + Gmail\noptional approved side effects]
```

### Request flow

1. Streamlit sends a message and stable thread ID to Agent System A.
2. The input guard checks the request before any specialist or tool runs.
3. The Gemini Supervisor selects a validated route; it does not answer the
   academic question itself.
4. Retrieval runs through the networked MCP server and returns at most five
   course-filtered evidence units from Qdrant.
5. The selected specialist creates a structured result. GPT-5.6 Terra is the
   primary academic generator, with one bounded Gemini fallback for a technical
   or structured-output failure.
6. Local schemas, citation checks, course checks, and output guards remain
   authoritative before the answer reaches the student.
7. MongoDB preserves the thread and LangGraph checkpoint. Scheduling side
   effects occur only after a deterministic confirm/cancel decision resumes the
   same checkpoint.

TutorConnect is a genuinely independent service reached through A2A over HTTP;
the MCP server is also a separate process. Agent System A does not import either
service as an in-process shortcut.

## Repository structure

| Path | Purpose |
|---|---|
| `app/` | Agent System A, LangGraph, specialists, retrieval clients, MCP tools, validation, persistence, speech, exams, and API code |
| `services/tutor_connect/` | Independent Google ADK/A2A TutorConnect service |
| `streamlit_app.py` | Main student interface |
| `oral_exam_app.py` | Separate Oral Exam interface |
| `docker/` | Dockerfiles and deterministic bootstrap services |
| `docker-compose.yml` | Complete multi-container deployment |
| `configs/` | Course aliases and validated course-skill profiles |
| `tests/` | Deterministic unit, contract, integration, and regression tests |
| `evaluation/` | Frozen datasets, runners, and curated result artifacts |
| `docs/` | Architecture, Docker, feature, and implementation documentation |
| `CoursePilot_EVALUATION_Final.md` | Final human-readable evaluation report |

## Run the complete system with Docker Compose

### Prerequisites

- Docker Desktop with Docker Compose v2.
- Git.
- A MongoDB deployment reachable from Docker (Atlas or an equivalent MongoDB
  URI).
- A Gemini API key for supervision and bounded generation fallback.
- An OpenAI API key for the final Terra academic path. The optional Exam
  Generator also uses the separately configured GPT-5.6 Sol model.
- The private Corpus v2 runtime pack described below.

The first startup pulls the pinned container images and the Nomic and BGE-M3
embedding models, so it takes longer than later restarts.

### 1. Clone and configure

```powershell
git clone https://github.com/adamt33/inmind_final.git
Set-Location inmind_final
Copy-Item .env.example .env
```

Edit `.env` and set, at minimum:

```dotenv
GEMINI_API_KEY=your_gemini_key
OPENAI_API_KEY=your_openai_key
MONGODB_URI=your_mongodb_connection_string
MONGODB_DATABASE=coursepilot
MCP_BEARER_TOKEN=use_a_long_random_local_token
```

Keep the existing model, collection, port, and feature defaults unless you are
deliberately reproducing an evaluated configuration. Never commit `.env`.

### 2. Supply the private runtime data

University source material, local Qdrant data, OAuth tokens, and model caches
are intentionally excluded from Git. For the full grounded demo, place the
maintainer-provided runtime pack at these repository-relative paths:

```text
data/
|-- corpus_v2_staging/          # safe chunk and route metadata
|-- qdrant_corpus_v2_staging/   # frozen Corpus v2 vector snapshot
|-- source_documents/           # required only for explicit visual evidence
|-- normalized_documents/       # required only for normalized visual evidence
`-- docker_runtime/             # generated bootstrap status
```

The Compose bootstrap copies the frozen Nomic collection into server-mode
Qdrant without modifying the source snapshot. It then creates or reuses the
dedicated Arabic BGE-M3 collection idempotently. Do not add the private runtime
pack to Git.

### 3. Validate and start

```powershell
docker compose config --quiet
docker compose up --build -d
docker compose ps --all
```

The five project services are:

| Service | Host address | Purpose |
|---|---|---|
| `agent-system-a` | `http://127.0.0.1:8000` | Main FastAPI/LangGraph application |
| `agent-system-b` | `http://127.0.0.1:8010` | TutorConnect ADK/A2A agent |
| `mcp-server` | `http://127.0.0.1:8002` | Networked MCP tools and resources |
| `vector-db` | `http://127.0.0.1:6333` | Qdrant vector database |
| `chatbot-ui` | `http://127.0.0.1:8501` | Streamlit user interface |

The embedding runtime and one-shot model/vector initializers are supporting
containers. It is normal for successful initializer jobs to show `Exited (0)`
in `docker compose ps --all`.

### 4. Verify health

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/courses
Invoke-RestMethod http://127.0.0.1:8010/health
Invoke-RestMethod http://127.0.0.1:8010/.well-known/agent-card.json
Invoke-RestMethod http://127.0.0.1:8002/health
Invoke-RestMethod http://127.0.0.1:6333/readyz
Invoke-WebRequest http://127.0.0.1:8501/_stcore/health -UseBasicParsing
```

Open `http://127.0.0.1:8501`, select a course, create a thread, and ask a
course-grounded question. Swagger documentation is available at
`http://127.0.0.1:8000/docs`.

If a service is unhealthy, inspect bounded logs without printing `.env`:

```powershell
docker compose logs --tail 100 agent-system-a agent-system-b mcp-server chatbot-ui
```

### 5. Stop safely

```powershell
docker compose down
```

Do not add `-v`: the named Qdrant and Ollama volumes contain persistent runtime
state and downloaded embedding models.

For a container-by-container explanation, see
[the Docker Compose guide](docs/docker-compose.md).

## Optional integrations

### Google Calendar and Gmail

Ordinary academic chat and tutor discovery do not require Google credentials.
Calendar availability and email confirmation require an OAuth desktop-client
file and a user-authorized token at the ignored paths below:

```text
data/google/credentials.json
data/google/token.json
```

After completing OAuth authorization locally, start the narrow credential-mount
override:

```powershell
docker compose -f docker-compose.yml -f docker-compose.google-workspace.yml up --build -d
```

CoursePilot will still require explicit confirmation before creating an event
or sending email. Never commit either Google file.

### Exam Generator

The Exam Generator is disabled by default because it is slower and more costly
than ordinary tutoring. To demonstrate it, configure the OpenAI exam settings
from `.env.example`, set `EXAM_GENERATOR_ENABLED=true`, restart Agent System A
and the UI, and use a supported course thread. It produces separate student and
answer-key PDFs only after strict blueprint, marks, citation, answer-leakage,
mathematical-format, and similarity validation succeeds.

### Local development and tests

Docker Compose is the reproducible full-system path. For focused local work:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
```

Provider-dependent tests use injected fakes unless a live evaluation runner is
explicitly authorized. Do not run evaluation runners merely to start the app.

## Technical decisions and why they were made

| Decision | Rationale |
|---|---|
| LangGraph Supervisor plus validated specialists | Makes routing, state transitions, retries, and human-interrupt restoration explicit and testable. |
| Gemini for supervision; Terra for academic generation | Keeps the proven routing model while using the stronger evaluated academic generator. One bounded Gemini fallback improves availability without weakening local validation. |
| Dense retrieval with final `K=5` | It was the most reliable evaluated production configuration. Hybrid BM25, multi-query, graph retrieval, expansion, and reranking experiments did not pass their promotion gates. |
| Course selection is authoritative | Prevents cross-course evidence leakage and gives retrieval an exact metadata filter instead of guessing the student's course. |
| Nomic plus a dedicated Arabic BGE-M3 route | Preserves the stable English-course index while improving Arabic retrieval with a multilingual 1,024-dimensional model. |
| Page/slide provenance in every evidence unit | Lets a student verify an answer against the exact source location, including normalized legacy presentations. |
| Strict structured artifacts and local validation | Model text is not trusted blindly; citations, fields, mathematics, marks, course identity, and scheduling state are checked before use. |
| MCP and A2A as real network boundaries | Demonstrates interoperable tools and a genuinely independent second agent service rather than hidden Python imports. |
| Human-in-the-loop scheduling | Calendar and Gmail side effects can occur only after exact same-thread confirmation and remain idempotent on retry. |
| Explicit rather than automatic multimodal use | Avoids unnecessary image calls while still supporting questions that genuinely require a figure, plot, circuit, table, or slide. |
| Course skill profiles for exercise generation | Different subjects expose different legitimate exercise families; unsupported types are clarified instead of being silently mislabeled. |
| Fail-open optional observability | Langfuse can record sanitized traces, but tracing failure never blocks the student's request or exposes evidence and secrets. |
| Dockerized independent services | Reproduces networking, startup order, health checks, security restrictions, and persistence without relying on hidden host processes. |

## Evaluation highlights

The final report explains the datasets, formulas, failure analysis, rejected
experiments, and limitations in full. Headline results are:

| Area | Result |
|---|---:|
| Retrieval Precision@5 | **55.33%** |
| Required-fact Recall@5 | **87.36%** |
| Complete evidence in the final five | **48/60 (80.00%)** |
| Course purity and citation validity | **100%** |
| Terra generation faithfulness | **4.92/5** |
| Terra generation correctness | **4.45/5** |
| Terra generation relevance | **4.65/5** |
| Agent first-route accuracy | **100%** |
| Exact agent trajectory accuracy | **97.56%** |
| Unauthorized scheduling side effects | **0** |
| Blinded human/model ratings within one point | **98.89%** |

See [CoursePilot_EVALUATION_Final.md](CoursePilot_EVALUATION_Final.md) for the
complete evaluation. Historical experiments remain evidence of engineering
decisions; they are not silently presented as production improvements.

## Known limitations

- The final 60-question benchmark covers all 11 courses but is still modest
  relative to the size and variety of the complete corpus.
- Multi-document and cross-course questions remain harder than single-source
  questions. The final retriever found complete evidence for 48 of 60 cases.
- Four source-answerable questions in the final generation run produced safe
  abstentions rather than unsupported answers.
- Explicit multimodal questions require the original or normalized local source
  unit; those university documents cannot be published in this repository.
- Arabic retrieval is strong, but English/Arabic code-switched speech remains
  harder for the local ASR model than clean single-language audio.
- The optional Exam Generator is slower, has provider cost, and passed five of
  six frozen acceptance cases; it therefore remains a bounded demonstration,
  not an infallible assessment authority.
- Tutor identities and availability are synthetic demo data. Real Calendar and
  Gmail behavior additionally requires local OAuth authorization.
- External academic generation, MongoDB Atlas, and Google Workspace features
  depend on network availability and correctly configured credentials. Failures
  are surfaced safely but cannot be eliminated by application code.
- Private course documents, vector snapshots, OAuth files, and model caches are
  intentionally excluded from Git. A maintainer must supply the private runtime
  pack for the full grounded demo.
- Knowledge Graph retrieval, automatic multi-query retrieval, automatic visual
  routing, and classifier-driven routing remain disabled because evaluation did
  not justify replacing the simpler production behavior.

## Security and submission hygiene

The repository ignores `.env`, OAuth credentials and tokens, private course
documents, Qdrant databases, downloaded models, virtual environments, caches,
and generated runtime artifacts. Use `.env.example` only as a template. Never
place real credentials in documentation, commands, commits, screenshots, or
evaluation artifacts.

## Further documentation

- [Final evaluation report](CoursePilot_EVALUATION_Final.md)
- [Docker Compose deployment](docs/docker-compose.md)
- [Course skill profiles](docs/course_skills_foundation_v1.md)
- [Fine-tuned classifier bonus](docs/fine_tuned_classifier_bonus.md)
- [Voice-interface bonus](docs/voice_bonus.md)
