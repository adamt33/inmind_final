# CoursePilot Chatbot UI CI/CD Assignment

## What this pipeline does

CoursePilot uses the existing `chatbot-ui` image for this assignment because it
is a bounded student-facing service with one port and one clear health endpoint.
It already uses Python 3.12 slim, runs as the non-root `coursepilot` user, starts
`streamlit_app.py`, exposes port 8501, and preserves the
`COURSEPILOT_API_URL` backend contract.

```text
Developer PR / push
        ↓
   GitHub Actions
        ↓
Tests → Docker Build → Health Smoke Test
        ↓
PR: validation only
Main/tag/manual: login using GitHub Secrets
        ↓
Publish versioned image to Docker Hub
        ↓
Image available for pull / rollback
```

**Continuous integration (CI)** means every relevant pull request or push runs
the same frontend tests, dependency check, Docker build, and temporary-container
health check. A failure stops the workflow.

**Continuous delivery** means a successful main-branch, `v*` tag, or manual run
also publishes a ready-to-use image to Docker Hub. This is
not continuous deployment: the workflow does not connect to or update a
deployment server.

## Triggers and checks

`.github/workflows/chatbot-ui-ci-cd.yml` runs automatically for:

- pull requests that change the UI, its shared contracts, Docker inputs, focused
  tests, or the workflow;
- relevant pushes to `main`;
- version tags such as `v1.0.0`;
- any explicit `workflow_dispatch` run.

Unrelated evaluation-result changes do not trigger it. Manual dispatch always
remains available.

The CI job installs `docker/chatbot-ui/requirements.txt` plus test-only `pytest`
and `PyYAML`, then runs:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\test_streamlit_frontend.py `
  tests\test_exam_generator_frontend.py `
  tests\test_chatbot_ui_ci_cd.py -q
.\.venv\Scripts\python.exe -m pip check
```

The workflow builds only `docker/chatbot-ui/Dockerfile`. It starts a uniquely
named temporary container on a dynamically selected host port, polls
`/_stcore/health`, requires HTTP 200, prints only bounded Streamlit logs on
failure, and removes that temporary container through an exit trap. It does not
need a backend, Qdrant, Ollama, model download, or real secret.

Docker Buildx stores reusable build layers in the GitHub Actions cache. This
reduces later build time without caching application secrets or runtime data.

## Docker Hub delivery and tags

Publishing runs only after the CI job passes and never runs for pull requests.
The image name is derived from a GitHub repository secret rather than hardcoded:

```text
<dockerhub-username>/coursepilot-chatbot-ui
```

The repository owner creates two GitHub Actions secrets:

- `DOCKERHUB_USERNAME`: the Docker Hub username.
- `DOCKERHUB_TOKEN`: a Docker Hub access token, never the account password.

The workflow passes those secrets directly to `docker/login-action`. No
credential is stored in the repository or printed by the workflow. Workflow
permissions are limited to `contents: read`.

Published tags are:

- `sha-<short-commit-sha>` for traceable rollback;
- semantic versions such as `1.0.0` and `1.0` for a `v1.0.0` Git tag;
- `latest` only when the run is on the repository's default branch.

To roll back, select a previously passing SHA or version in Docker Hub and pull that
immutable version instead of `latest`:

```powershell
docker pull <dockerhub-username>/coursepilot-chatbot-ui:sha-<known-good-sha>
```

## Exact local verification

These commands do not use Compose and do not affect the normal Compose stack:

```powershell
Set-Location <COURSEPILOT_REPOSITORY_PATH>

.\.venv\Scripts\python.exe -m pytest `
  tests\test_streamlit_frontend.py `
  tests\test_exam_generator_frontend.py `
  tests\test_chatbot_ui_ci_cd.py -q
.\.venv\Scripts\python.exe -m pip check

.\.venv\Scripts\python.exe -c "import pathlib,yaml; yaml.load(pathlib.Path('.github/workflows/chatbot-ui-ci-cd.yml').read_text(encoding='utf-8'), Loader=yaml.BaseLoader); print('workflow YAML: PASS')"

$ciImage = "coursepilot-chatbot-ui:ci-local"
$ciContainer = "coursepilot-chatbot-ui-ci-local"
$ciPort = 18501

docker build --file docker/chatbot-ui/Dockerfile --tag $ciImage .
docker image inspect $ciImage --format 'bytes={{.Size}}'
docker image inspect $ciImage --format 'user={{json .Config.User}} cmd={{json .Config.Cmd}} ports={{json .Config.ExposedPorts}} health={{json .Config.Healthcheck.Test}}'

try {
    docker run --detach --name $ciContainer `
      --publish "127.0.0.1:${ciPort}:8501" `
      --env COURSEPILOT_API_URL=http://127.0.0.1:8000 `
      $ciImage

    $healthy = $false
    1..30 | ForEach-Object {
        if (-not $healthy) {
            try {
                $response = Invoke-WebRequest -UseBasicParsing `
                  "http://127.0.0.1:${ciPort}/_stcore/health" -TimeoutSec 3
                $healthy = $response.StatusCode -eq 200
            } catch {
                Start-Sleep -Seconds 2
            }
        }
    }
    if (-not $healthy) {
        docker logs --tail 100 $ciContainer
        throw "Streamlit health smoke test failed"
    }
    Write-Output "Streamlit health smoke test: HTTP 200"
} finally {
    docker rm --force $ciContainer 2>$null
}
```

The placeholder API URL is harmless: the smoke test verifies Streamlit startup,
not a live academic request.

## What to do after pushing

1. Create a feature branch and add only the workflow, documentation, test, and
   any reviewed Docker-file changes.
2. Commit and push that branch to GitHub.
3. In the GitHub repository, create Actions secrets named `DOCKERHUB_USERNAME`
   and `DOCKERHUB_TOKEN`. Use a Docker Hub access token, not a password.
4. Open a pull request and capture the successful **Test, build, and smoke
   test** job. Confirm there is no publish job for the PR.
5. Merge the reviewed pull request into `main`. Open the Actions run and confirm
   the validation job passes before the Docker Hub login/publish job.
6. Open Docker Hub and confirm the `coursepilot-chatbot-ui` repository contains
   the `sha-*` and `latest` tags. Copy its exact `docker pull` command.
7. Pull the SHA-tagged image locally, run it on a temporary host port, and verify
   `/_stcore/health` returns HTTP 200.
8. Optionally create and push a version tag, for example `v1.0.0`, then confirm
   Docker Hub also contains `1.0.0` and `1.0`.
9. Demonstrate rollback by pulling and running an older SHA or semantic-version tag.
10. A manual run can be started from **Actions → Chatbot UI CI/CD → Run
   workflow**.

The real GitHub runner, GitHub Secrets, Docker Hub authentication, repository
creation, and published tag list can only be verified after committing and pushing.

## Screenshot checklist

- Pull-request checks showing the validation job passed and no image was pushed.
- Focused test and `pip check` steps in GitHub Actions.
- Docker Buildx image-build step.
- Streamlit health smoke-test step showing HTTP 200.
- Main/tag/manual run showing Docker Hub login and publish after validation.
- Docker Hub repository showing `sha-*`, version, and permitted `latest` tags.
- Local terminal showing a SHA-tagged image pull, run, and health check.
- Optional local terminal showing image inspection and HTTP 200 health output.

## Failure behavior

A test, dependency, image-build, or health failure prevents publishing. The
temporary container is still removed. Existing Compose containers, images,
networks, volumes, Qdrant data, and model caches are not modified.
