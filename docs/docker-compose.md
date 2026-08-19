# CoursePilot Docker Compose guide

The root `docker-compose.yml` runs the complete CoursePilot project with one
command. Five services are the mandatory submission containers. Five bounded
support services run the local embedding runtime, initialize the Nomic and
BGE-M3 models, copy the frozen Corpus v2 vectors into server-mode Qdrant, and
initialize the dedicated Arabic BGE-M3 collection without deleting unrelated
data.

## Five required containers

| Compose service | CoursePilot role | Framework/runtime | Container port | Host URL | Health |
|---|---|---|---:|---|---|
| `agent-system-a` | Primary LangGraph graph and public API | FastAPI, LangGraph | 8000 | `http://127.0.0.1:8000` | `/health` |
| `agent-system-b` | Independent TutorConnect agent | Google ADK, A2A 1.0, FastAPI | 8010 | `http://127.0.0.1:8010` | `/health` |
| `mcp-server` | Standalone CoursePilot tools/resources | FastMCP streamable HTTP | 8002 | `http://127.0.0.1:8002` | `/health` |
| `vector-db` | Corpus v2 vector database | Qdrant 1.18.0 | 6333 | `http://127.0.0.1:6333` | `/readyz` |
| `chatbot-ui` | Student chat interface | Streamlit | 8501 | `http://127.0.0.1:8501` | `/_stcore/health` |

TutorConnect is a genuine second agent system, not a placeholder. It owns a
Google ADK runtime and exposes its own A2A Agent Card and JSON-RPC endpoint.
The MCP service is also its own process; System A reaches it over authenticated
streamable HTTP rather than importing the server in-process.

Support services are `embedding-runtime` (Ollama), `embedding-model-init`
(one-shot Nomic pull), `embedding-bge-model-init` (one-shot BGE-M3 pull),
`qdrant-bootstrap` (one-shot non-destructive vector copy), and
`arabic-bge-init` (one-shot idempotent Arabic collection initialization). They
are operational dependencies of the five required containers, not additional
agent systems.

## Prerequisites and runtime variables

- Docker Desktop with Docker Compose v2.
- The ignored local `.env`, based on `.env.example`.
- The frozen embedded store at `data/qdrant_corpus_v2_staging`.
- Safe Corpus v2 metadata at `data/corpus_v2_staging`.
- Source/normalized documents only when the existing explicit multimodal mode
  is demonstrated.

Required variable names for the ordinary grounded stack are:

- `GEMINI_API_KEY`
- `MONGODB_URI`
- `MONGODB_DATABASE`
- `MCP_BEARER_TOKEN`

Optional Google Workspace variables remain `GOOGLE_OAUTH_CREDENTIALS_PATH`,
`GOOGLE_OAUTH_TOKEN_PATH`, `GOOGLE_CALENDAR_ID`, and
`GOOGLE_GMAIL_SENDER`. Credentials are runtime mounts/variables only. They are
never copied into images or written into Compose.

## Build and single-command startup

```powershell
docker compose config --quiet
docker compose build
docker compose up --build -d
docker compose ps
```

Each mandatory image is independently buildable:

```powershell
docker compose build agent-system-a
docker compose build agent-system-b
docker compose build mcp-server
docker compose build vector-db
docker compose build chatbot-ui
```

An independently startable image owns its executable, source, dependencies,
and entrypoint. Full business health can still require declared services such
as Qdrant, Ollama, MongoDB Atlas, or Gemini.

## Internal Docker network

Compose DNS replaces host loopback for every inter-container boundary:

- `chatbot-ui` -> `http://agent-system-a:8000`
- `agent-system-a` -> `http://mcp-server:8002/mcp`
- `agent-system-a` -> `http://agent-system-b:8010`
- MCP retrieval -> `http://vector-db:6333`
- MCP retrieval -> `http://embedding-runtime:11434`

`127.0.0.1` inside health checks intentionally means the service's own
container. It is never used to reach another service.

## Health and boundary verification

```powershell
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/courses
Invoke-RestMethod http://127.0.0.1:8010/health
Invoke-RestMethod http://127.0.0.1:8010/.well-known/agent-card.json
Invoke-RestMethod http://127.0.0.1:8002/health
Invoke-RestMethod http://127.0.0.1:6333/readyz
Invoke-RestMethod http://127.0.0.1:6333/collections/coursepilot_corpus_v2_nomic
Invoke-WebRequest http://127.0.0.1:8501/_stcore/health -UseBasicParsing
```

Use sanitized service logs when troubleshooting:

```powershell
docker compose logs --tail 100 agent-system-a agent-system-b mcp-server chatbot-ui
```

## Persistence and restart

`coursepilot-qdrant-v2-data` persists server-mode Qdrant. The bootstrap reads
the frozen embedded source through a read-only bind mount, creates the target
only when absent, resumes only matching partial state, and refuses conflicts.
`coursepilot-ollama-models` persists both embedding models. A normal restart
does not delete either volume:

```powershell
docker compose restart
docker compose ps
```

MongoDB Atlas remains the managed persistence layer for checkpoints, chat
discovery, mastery, and scheduling workflow state.

## Optional Google Workspace mounts

Calendar and Gmail are not needed for ordinary academic chat. To enable their
existing implementation, add the narrow credential-mount override:

```powershell
docker compose -f docker-compose.yml -f docker-compose.google-workspace.yml up --build -d
```

## Troubleshooting

- If image/model downloads fail, restore network access and rebuild only the
  affected service; do not prune Docker globally.
- If Qdrant bootstrap reports a conflict, stop and inspect the named volume;
  never delete/recreate it as an automatic repair.
- If academic chat is unavailable while local health checks pass, verify the
  variable names above and Atlas network access without printing values.
- If MCP is unauthorized, verify both MCP services receive the same nonblank
  `MCP_BEARER_TOKEN` at runtime.
- First startup may be slower while Docker pulls the pinned images and the
  Nomic and BGE-M3 models.

## Safe shutdown

```powershell
docker compose down
```

Do not add `-v`; that would delete the named persistence volumes.

