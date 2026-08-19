# CoursePilot manual Docker deployment

This document is the verified manual equivalent of `docker-compose.yml`. Method 1 uses ordinary `docker build`, `docker network create`, `docker volume create`, and `docker run` commands. Docker Compose is used only to stop the pre-existing stack before Method 1 and to restore Method 2 after Method 1 has been removed.

Run the commands from the repository root in PowerShell. Secret values are never written here. Create an ignored, temporary runtime environment file without displaying the token:

```powershell
$secureToken = Read-Host "Temporary MCP bearer token" -AsSecureString
$runtimeToken = [System.Net.NetworkCredential]::new("", $secureToken).Password
[System.IO.File]::WriteAllText(
    (Join-Path (Get-Location) "docker-manual-runtime.env.tmp"),
    "MCP_BEARER_TOKEN=$runtimeToken`n",
    [System.Text.UTF8Encoding]::new($false)
)
git check-ignore -v -- docker-manual-runtime.env.tmp
```

The bind-mount examples below use `<REPOSITORY_PATH_WITH_FORWARD_SLASHES>` as a placeholder. Replace it with the local repository path expressed with forward slashes. Do not commit `.env` or the token.

## Complete dependency graph

Five mandatory project containers:

1. `vector-db` — Qdrant server and persisted Corpus v2 collection.
2. `agent-system-b` — independent TutorConnect FastAPI/A2A service.
3. `mcp-server` — authenticated HTTP MCP server.
4. `agent-system-a` — CoursePilot FastAPI/LangGraph application.
5. `chatbot-ui` — Streamlit frontend.

Supporting runtime and initializer containers:

- `embedding-runtime` — Ollama runtime for Nomic and BGE-M3 query embeddings.
- `embedding-model-init` and `embedding-bge-model-init` — one-shot model availability initializers; they exit and remove themselves.
- `qdrant-bootstrap` — one-shot Corpus v2 copy-or-verify initializer; on the verified volume it reports `verified_existing` and does not mutate the source.
- `arabic-bge-init` — one-shot, idempotent initializer for the 21-point Arabic BGE-M3 collection.

Dependency order:

```text
vector-db ------> qdrant-bootstrap --------------------------+
                                                            |
embedding-runtime -> embedding-model-init -------------------> mcp-server --+
                  -> embedding-bge-model-init -> arabic-bge-init          |
                                                              +--> agent-system-a --> chatbot-ui
agent-system-b -----------------------------------------------+
```

## 1. Stop Method 2 safely and preflight ports

This command stops only the existing Compose containers and network. It does not delete named volumes.

```powershell
docker compose down
```

Inspect the assignment ports and stop a process only after confirming that it is a known CoursePilot runtime:

```powershell
$ports = 8000, 8002, 8010, 6333, 8501, 11434
foreach ($port in $ports) {
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object LocalAddress, LocalPort, OwningProcess
}
```

During verification, the local CoursePilot Ollama tray/serve processes owned port 11434. Their identities were checked before they were stopped:

```powershell
Get-CimInstance Win32_Process |
    Where-Object {
        ($_.Name -eq "ollama.exe" -and $_.CommandLine -match "ollama\.exe serve") -or
        $_.Name -eq "ollama app.exe"
    } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
```

## 2. Create the manual network and reuse persistent volumes

```powershell
docker network create coursepilot-manual-network
docker volume create coursepilot_coursepilot-qdrant-v2-data
docker volume create coursepilot_coursepilot-ollama-models
docker volume create coursepilot_coursepilot-speech-model-cache
docker volume create coursepilot_coursepilot-multimodal-cache
```

`docker volume create` is idempotent for an existing named volume. These commands do not erase its contents.

## 3. Build all images from the Compose Dockerfiles

```powershell
docker build -f docker/vector-db/Dockerfile -t coursepilot-vector-db:local .
docker build -f docker/embedding-runtime/Dockerfile -t coursepilot-embedding-runtime:local .
docker build -f docker/qdrant-bootstrap/Dockerfile -t coursepilot-qdrant-bootstrap:local .
docker build -f docker/mcp-server/Dockerfile -t coursepilot-mcp-server:local .
docker build -f services/tutor_connect/Dockerfile -t coursepilot-tutor-connect:local .
docker build -f docker/agent-system-a/Dockerfile -t coursepilot-agent-system-a:local .
docker build -f docker/chatbot-ui/Dockerfile -t coursepilot-chatbot-ui:local .
```

## 4. Start dependencies

PowerShell's `--%` token passes the quoted health command to Docker unchanged.

```powershell
docker --% run -d --name vector-db --network coursepilot-manual-network -e QDRANT__STORAGE__STORAGE_PATH=/qdrant/storage -e QDRANT__TELEMETRY_DISABLED=true -p 127.0.0.1:6333:6333 -v coursepilot_coursepilot-qdrant-v2-data:/qdrant/storage --health-cmd "bash -ec \"exec 3<>/dev/tcp/127.0.0.1/6333; printf 'GET /readyz HTTP/1.0\r\nHost: localhost\r\n\r\n' >&3; grep -q '200 OK' <&3\"" --health-interval 10s --health-timeout 5s --health-start-period 15s --health-retries 5 --restart on-failure:3 coursepilot-vector-db:local

docker --% run -d --name embedding-runtime --network coursepilot-manual-network -e OLLAMA_HOST=0.0.0.0:11434 -p 127.0.0.1:11434:11434 -v coursepilot_coursepilot-ollama-models:/root/.ollama --health-cmd "ollama list" --health-interval 10s --health-timeout 5s --health-start-period 20s --health-retries 5 --restart on-failure:3 coursepilot-embedding-runtime:local
```

Bounded polling replaces Compose `depends_on: condition: service_healthy`:

```powershell
$deadline = (Get-Date).AddMinutes(3)
do {
    $qdrantHealth = docker inspect -f '{{.State.Health.Status}}' vector-db
    $embeddingHealth = docker inspect -f '{{.State.Health.Status}}' embedding-runtime
    if ($qdrantHealth -eq "healthy" -and $embeddingHealth -eq "healthy") { break }
    if ((Get-Date) -ge $deadline) { throw "Dependency health timeout" }
    Start-Sleep -Seconds 5
} while ($true)
```

Run the four one-shot initializers in dependency order:

```powershell
docker run --rm --name embedding-model-init --network coursepilot-manual-network -e OLLAMA_HOST=http://embedding-runtime:11434 -v coursepilot_coursepilot-ollama-models:/root/.ollama coursepilot-embedding-runtime:local pull nomic-embed-text:latest

docker run --rm --name embedding-bge-model-init --network coursepilot-manual-network -e OLLAMA_HOST=http://embedding-runtime:11434 -v coursepilot_coursepilot-ollama-models:/root/.ollama coursepilot-embedding-runtime:local pull bge-m3:latest

docker run --rm --name qdrant-bootstrap --network coursepilot-manual-network --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/data/qdrant_corpus_v2_staging,target=/source-qdrant,readonly --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/data/docker_runtime,target=/artifacts --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true coursepilot-qdrant-bootstrap:local --source-path /source-qdrant --target-url http://vector-db:6333 --collection coursepilot_corpus_v2_nomic --expected-points 4092 --expected-documents 141 --expected-dimension 768 --expected-distance Cosine --artifact /artifacts/corpus_v2_qdrant_server_bootstrap.json

docker run --rm --name arabic-bge-init --network coursepilot-manual-network --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/data/docker_runtime,target=/artifacts --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true --entrypoint python coursepilot-mcp-server:local -m app.arabic_bge_m3 --source-collection coursepilot_corpus_v2_nomic --target-collection coursepilot_corpus_v2_arabic_bge_m3 --expected-points 21 --qdrant-url http://vector-db:6333 --ollama-base-url http://embedding-runtime:11434 --embedding-model bge-m3:latest --artifact /artifacts/coursepilot_arabic_bge_m3_initialization.json
```

## 5. Start the five mandatory containers

TutorConnect is independent and starts before Agent A:

```powershell
docker --% run -d --name agent-system-b --network coursepilot-manual-network -e TUTOR_CONNECT_PUBLIC_URL=http://agent-system-b:8010 -p 127.0.0.1:8010:8010 --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true --health-cmd "python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=3)\"" --health-interval 10s --health-timeout 5s --health-start-period 20s --health-retries 4 --restart on-failure:3 coursepilot-tutor-connect:local
```

Start MCP. The ignored runtime file is read by Docker and is not mounted into the container:

```powershell
docker --% run -d --name mcp-server --network coursepilot-manual-network --env-file docker-manual-runtime.env.tmp -e CORPUS_VERSION=v2 -e CORPUS_DOCUMENT_COUNT=141 -e QDRANT_PATH=/disabled/embedded-qdrant -e QDRANT_URL=http://vector-db:6333 -e QDRANT_COLLECTION=coursepilot_corpus_v2_nomic -e OLLAMA_BASE_URL=http://embedding-runtime:11434 -e OLLAMA_EMBED_MODEL=nomic-embed-text:latest -e BGE_EMBED_MODEL=bge-m3:latest -e ARABIC_BGE_M3_ENABLED=true -e ARABIC_BGE_M3_COLLECTION=coursepilot_corpus_v2_arabic_bge_m3 -e ROUTING_REGISTRY_PATH=/runtime-metadata/document_routes.json -e CHUNKS_DIR=/runtime-metadata/chunks -e MCP_HTTP_HOST=0.0.0.0 -e MCP_HTTP_PORT=8002 -e MCP_HTTP_PATH=/mcp -e GOOGLE_OAUTH_CREDENTIALS_PATH=/run/secrets/google/credentials.json -e GOOGLE_OAUTH_TOKEN_PATH=/run/secrets/google/token.json -p 127.0.0.1:8002:8002 --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/.env,target=/app/.env,readonly --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/data/corpus_v2_staging,target=/runtime-metadata,readonly --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true --health-cmd "python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=3)\"" --health-interval 10s --health-timeout 5s --health-start-period 20s --health-retries 4 --restart on-failure:3 coursepilot-mcp-server:local
```

Start Agent System A with the same token and all Compose mounts:

```powershell
docker --% run -d --name agent-system-a --network coursepilot-manual-network --env-file docker-manual-runtime.env.tmp -e CORPUS_VERSION=v2 -e CORPUS_DOCUMENT_COUNT=141 -e QDRANT_PATH=/disabled/embedded-qdrant -e QDRANT_URL=http://vector-db:6333 -e QDRANT_COLLECTION=coursepilot_corpus_v2_nomic -e OLLAMA_BASE_URL=http://embedding-runtime:11434 -e OLLAMA_EMBED_MODEL=nomic-embed-text:latest -e BGE_EMBED_MODEL=bge-m3:latest -e ARABIC_BGE_M3_ENABLED=true -e ARABIC_BGE_M3_COLLECTION=coursepilot_corpus_v2_arabic_bge_m3 -e ROUTING_REGISTRY_PATH=/runtime-metadata/document_routes.json -e CHUNKS_DIR=/runtime-metadata/chunks -e MCP_TRANSPORT=streamable_http -e MCP_HTTP_URL=http://mcp-server:8002/mcp -e TUTOR_CONNECT_BASE_URL=http://agent-system-b:8010 -e MULTIMODAL_ACADEMIC_ENABLED=true -e MULTIMODAL_MANIFEST_PATH=/visual-metadata/coursepilot_corpus_v2_manifest.json -e MULTIMODAL_ASSET_ROOT=/visual-assets -e MULTIMODAL_RUNTIME_CACHE_DIR=/runtime-multimodal -e GOOGLE_OAUTH_CREDENTIALS_PATH=/run/secrets/google/credentials.json -e GOOGLE_OAUTH_TOKEN_PATH=/run/secrets/google/token.json -p 127.0.0.1:8000:8000 --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/.env,target=/app/.env,readonly --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/data/corpus_v2_staging,target=/runtime-metadata,readonly --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/data/source_documents,target=/visual-assets/data/source_documents,readonly --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/data/normalized_documents,target=/visual-assets/data/normalized_documents,readonly --mount type=bind,source=<REPOSITORY_PATH_WITH_FORWARD_SLASHES>/evaluation/results/coursepilot_corpus_v2_manifest.json,target=/visual-metadata/coursepilot_corpus_v2_manifest.json,readonly -v coursepilot_coursepilot-speech-model-cache:/home/coursepilot/.cache -v coursepilot_coursepilot-multimodal-cache:/runtime-multimodal --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true --health-cmd "python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)\"" --health-interval 15s --health-timeout 5s --health-start-period 30s --health-retries 4 --restart on-failure:3 coursepilot-agent-system-a:local
```

Start Streamlit:

```powershell
docker --% run -d --name chatbot-ui --network coursepilot-manual-network -e COURSEPILOT_API_URL=http://agent-system-a:8000 -p 127.0.0.1:8501:8501 --read-only --tmpfs /tmp --tmpfs /home/coursepilot/.streamlit --cap-drop ALL --security-opt no-new-privileges:true --health-cmd "python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)\"" --health-interval 10s --health-timeout 5s --health-start-period 20s --health-retries 4 --restart on-failure:3 coursepilot-chatbot-ui:local

Remove the temporary token file after both authenticated containers have read it:

```powershell
Remove-Item -LiteralPath docker-manual-runtime.env.tmp -Force
```
```

Use the same bounded polling pattern after each service. The dependency health order is `agent-system-b`, `mcp-server`, `agent-system-a`, then `chatbot-ui`.

## 6. Verification commands

```powershell
docker ps --filter network=coursepilot-manual-network --format "table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"
docker network inspect coursepilot-manual-network --format '{{range .Containers}}{{.Name}} {{end}}'

Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8010/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8002/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:6333/readyz
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8501/_stcore/health

docker --% exec chatbot-ui python -c "import urllib.request; print(urllib.request.urlopen('http://agent-system-a:8000/health',timeout=5).status)"
docker --% exec agent-system-a python -c "import urllib.request; print(urllib.request.urlopen('http://agent-system-b:8010/health',timeout=5).status)"
docker --% exec agent-system-a python -c "import urllib.request; print(urllib.request.urlopen('http://mcp-server:8002/health',timeout=5).status)"
docker --% exec mcp-server python -c "import urllib.request; print(urllib.request.urlopen('http://vector-db:6333/readyz',timeout=5).status)"
docker --% exec mcp-server python -c "import urllib.request; print(urllib.request.urlopen('http://embedding-runtime:11434/api/tags',timeout=5).status)"
```

Grounded chat request:

```powershell
$body = @{
    message = "What does a pooling layer do in a convolutional neural network?"
    thread_id = "docker-manual-demo"
    course = "Deep Learning"
    response_language = "en"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -ContentType application/json -Body $body
```

The verified response returned HTTP 200, used `retrieve_course_evidence`, ran the Answer Specialist, and included four page citations from `L5- Convolutional Neural Network.pdf`.

## 7. Clean up only Method 1

```powershell
docker stop chatbot-ui agent-system-a mcp-server agent-system-b embedding-runtime vector-db
docker rm chatbot-ui agent-system-a mcp-server agent-system-b embedding-runtime vector-db
docker network rm coursepilot-manual-network
Remove-Item -LiteralPath docker-manual-runtime.env.tmp -Force -ErrorAction SilentlyContinue
```

Do not add `-v` to `docker rm`, and do not run `docker volume rm` or `docker image rm`.

## 8. Restore Method 2

```powershell
$secureToken = Read-Host "Temporary MCP bearer token" -AsSecureString
$env:MCP_BEARER_TOKEN = [System.Net.NetworkCredential]::new("", $secureToken).Password
docker compose up --build -d
docker compose ps
```

Restoring Compose is not part of Method 1. It verifies that the manual run did not damage the normal deployment or its persistent data.

