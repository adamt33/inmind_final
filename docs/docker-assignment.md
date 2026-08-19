# CoursePilot Docker assignment

CoursePilot has two deployment methods for the same architecture. Both run the same images, service commands, environment contract, persistent volumes, internal URLs, and health endpoints. The manual method makes initializer ordering explicit; Compose uses only the dependency conditions currently declared in `docker-compose.yml`.

## Method 1 — Manual network, build, and run commands

Method 1 is fully documented and live-verified in [docker-manual.md](docker-manual.md). It performs these operations explicitly:

1. Creates `coursepilot-manual-network` with `docker network create`.
2. Creates or reuses the four named volumes with `docker volume create`.
3. Builds seven images with `docker build` from the Dockerfiles declared by Compose.
4. Starts `vector-db` and `embedding-runtime` with `docker run -d`.
5. Runs the Nomic/BGE model initializers, `qdrant-bootstrap`, and the idempotent Arabic BGE collection initializer with one-shot `docker run --rm` commands.
6. Starts `agent-system-b`, `mcp-server`, `agent-system-a`, and `chatbot-ui` individually in dependency order.
7. Replaces Compose dependency conditions with bounded Docker health polling.
8. Verifies host endpoints and Docker-DNS communication with `docker ps`, `docker network inspect`, `docker exec`, and HTTP requests.
9. Stops and removes only the explicitly named manual containers and network. Images and persistent volumes remain intact.

The five mandatory project containers are `vector-db`, `agent-system-b`, `mcp-server`, `agent-system-a`, and `chatbot-ui`. `embedding-runtime` is a required supporting runtime. `embedding-model-init`, `embedding-bge-model-init`, `qdrant-bootstrap`, and `arabic-bge-init` are required one-shot initializers.

## Method 2 — Existing Docker Compose deployment

Method 2 uses the existing source-of-truth configuration:

```powershell
$secureToken = Read-Host "Temporary MCP bearer token" -AsSecureString
$env:MCP_BEARER_TOKEN = [System.Net.NetworkCredential]::new("", $secureToken).Password
docker compose up --build -d
docker compose ps
```

Safe shutdown preserves all named volumes:

```powershell
docker compose down
```

Compose maps directly to the manual operations:

| Manual responsibility | Compose replacement |
|---|---|
| `docker network create` and `--network` on every run | `networks: coursepilot-internal` |
| Repeated `docker volume create`, `-v`, and `--mount` | top-level `volumes:` plus service mounts |
| Repeated `-e` environment arguments | each service `environment:` block |
| Manual image tags and Dockerfile paths | each service `build:` and `image:` block |
| Manual dependency ordering and polling | `depends_on` with health/completion conditions where explicitly declared |
| Repeated health flags | each service `healthcheck:` block |
| Repeated restart flags | each service `restart:` policy |
| Explicit host and internal ports | each service `ports:` and Docker DNS service name |
| One-shot `docker run --rm` initializers | Nomic/BGE model, Qdrant, and Arabic BGE collection initializer services |

Compose therefore replaces repeated manual networking, environment, volume, most dependency-order, health, and restart commands. The current manual procedure runs `arabic-bge-init` synchronously before starting `mcp-server`. Compose declares and runs the same idempotent initializer after Qdrant bootstrap and BGE model initialization, but `mcp-server` is not currently completion-gated on `arabic-bge-init`. This is an honest ordering difference in the existing working Compose configuration, not a different runtime architecture. It does not change CoursePilot's services or data flow.

## Verified equivalence

The manual deployment independently produced healthy Agent A, TutorConnect, MCP, Qdrant, Ollama, and Streamlit containers. Docker-DNS checks passed from UI to Agent A, Agent A to TutorConnect and MCP, and MCP to Qdrant and Ollama. A grounded Deep Learning query returned four valid citations and a completed MCP retrieval activity event. A TutorConnect request returned one structured A2A candidate. The manual containers/network were then removed without deleting volumes, and the Compose deployment was restored to verify that both methods use the same persistent runtime safely.
