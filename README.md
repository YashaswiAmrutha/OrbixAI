# OrbixAI

OrbixAI is a privacy-focused, context-aware personal AI assistant designed to transform natural language commands into intelligent actions. It combines LLM-powered intent recognition, persistent memory, and API orchestration to automate everyday tasks such as email management, meeting scheduling, travel planning, and reminders. By connecting user context with multiple services, OrbixAI enables personalized assistance and seamless execution of complex, multi-step workflows.

![OrbixAI on-device architecture and integration boundary](orbixAI_archi.png)

## Contents

- [What it does](#what-it-does)
- [Privacy and local processing](#privacy-and-local-processing)
- [Architecture](#architecture)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Quick start with Docker](#quick-start-with-docker)
- [Run locally](#run-locally)
- [Configuration](#configuration)
- [Connect Google](#connect-google)
- [Integrations and travel](#integrations-and-travel)
- [Using the interface](#using-the-interface)
- [API reference](#api-reference)
- [Project structure](#project-structure)
- [Memory and persistence](#memory-and-persistence)
- [Testing and evaluation](#testing-and-evaluation)
- [Troubleshooting](#troubleshooting)
- [Development notes](#development-notes)

## What it does

| Capability | Description |
| --- | --- |
| Chat | Converse with a locally served model, with streamed progress and session context. |
| Memory | Recall relevant facts and relationships from a Neo4j graph. SQLite keeps recent conversation context and queues memory work. |
| Email | Read recent Gmail messages and compose or send email through Google OAuth. |
| Calendar and meetings | View and manage calendar events and create Google Meet meetings when Google is connected. The interface also exposes a local calendar event API. |
| Travel | Build itineraries and look up flights, accommodation and places using available travel providers. Requests may need clarification when dates or locations are missing. |
| Voice | Record audio in the browser for transcription using faster-whisper. The browser interface also supports voice interaction. |
| Tool integrations | Connect tools through the Model Context Protocol (MCP), with available integrations controlled from the interface. |
| Model selection | Choose the active Ollama model at runtime. The next turn uses the selected model, provided it is available in Ollama. |

Availability depends on the model, enabled integrations, credentials and network access. External services may receive data needed to fulfill a request. Local model inference alone does not make every workflow offline.

## Privacy and local processing

**OrbixAI is a local-first AI assistant with optional external integrations.** With Ollama, Neo4j, SQLite and the backend running on your own device, language-model inference and stored memory can remain on that device. The default architecture supports this arrangement. Privacy depends on the deployment and the tools used for each request.

| Data or operation | Where it can go |
| --- | --- |
| Chat and model inference | Sent to the configured Ollama host. A remote Ollama host places inference outside the device. |
| Conversation and session state | Stored in the backend's SQLite database. |
| Long-term facts and relationships | Stored in the configured Neo4j instance. A hosted instance stores data off-device. |
| Voice | Voice input becomes a chat message. It does not automatically trigger web search. The local path sends audio to the backend for faster-whisper; when the browser uses its own speech-recognition service, the browser vendor may process the audio online. |
| Email, calendar and Drive | Google services receive data needed for the requested operation when connected. |
| Travel and web tools | Requests may go to travel, search, maps or website providers. |
| Other connected services | Enabled integrations such as Slack, Notion or GitHub communicate with their respective services when used. |

### Local APIs and external APIs

The OrbixAI FastAPI endpoint runs wherever you start the backend. If you run it on your own device, requests to that local endpoint stay on the device. If you host it on a server, requests travel to that server.

An API being available only to an authorized user does not determine where its data is processed. For example, sending an email through a connected Gmail account sends the recipient and message to Google. Asking for live flight prices can send the route and dates to a travel provider. These services can be private to an account while processing data outside the device.

Voice input and web search are separate features. Saying “What is the weather?” produces a chat message. If the assistant uses a web or weather-related tool to answer, that tool may send a query to its provider. Local transcription itself does not require a web search.

Model and dependency downloads also require network access unless already available locally. The interface loads fonts from Google Fonts. Review the active integrations and configured service locations when deciding whether a workflow meets your privacy needs.

## Architecture

The diagram shows the intended on-device boundary and the external integrations that can be used for particular tasks.

- **Input and routing:** Text or voice enters the backend. Routing uses rules by default, with an optional LLM classifier.
- **Agent and tools:** The shared agent loop chooses tools and receives their results. The presentation adapter supports native tool schemas and a text-based format for models that need it.
- **Memory:** SQLite holds recent transcripts and session state. Neo4j holds durable facts and relationships. Memory can be read before a turn and updated through background processing.
- **External services:** Mail, calendar, travel and web requests can cross the device boundary when the corresponding integration is used.

The image is stored in `Docs/OrbixAI-architecture.png` and embedded near the top of this README. GitHub renders the following Markdown when both files are committed with that exact path.

```markdown
![OrbixAI architecture](Docs/OrbixAI-architecture.png)
```

In a Markdown source editor you see the image syntax. Use the editor's Preview tab or open the rendered README on GitHub to see the picture.

The diagram is a conceptual view. Its seven-server label describes the illustrated setup; the current integration registry contains more entries and the enabled set can change. The general and travel branches summarize the workflow, which also has dedicated handling for some common actions. The diagram's on-device voice path describes local transcription; browser speech recognition has the privacy considerations above.

## How it works

1. The browser sends a message and session ID to the FastAPI backend.
2. The LangGraph workflow prepares recent session context and routes the request to chat, travel or action handling.
3. The agent uses Ollama and available MCP tools or service-specific paths to fulfill the request.
4. Progress and the response stream back to the browser using server-sent events.
5. Conversation data is recorded in SQLite. Background processing promotes selected facts and action memories to Neo4j.

The MCP host starts configured tool servers and communicates with them over standard input/output. Some workflows have dedicated routing paths for common requests such as email, meetings, calendar reads and flight searches. The codebase also retains older chat endpoints for compatibility.

## Requirements

Choose Docker Compose or a local Python environment.

- **Docker route:** Docker with Compose, sufficient disk space for images and model weights, and enough RAM for the chosen model.
- **Local route:** Python 3.11 is used by the container build, plus pip, Ollama and a reachable Neo4j instance for persistent graph memory.
- **Optional:** Google Cloud OAuth credentials for Gmail, Calendar and Drive; travel-provider credentials for live travel data; Node.js and a compatible browser for the Playwright MCP integration.
- **Voice:** A browser with microphone permission and a working audio input. The backend uses faster-whisper and downloads its speech model on first use if not already cached.

## Quick start with Docker

From the repository root:

1. Create or update the local `.env` file with a Neo4j password. Preserve any existing settings and use your own value.

   ```dotenv
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=replace-with-your-local-password
   ```

2. Build and start the services.

   ```bash
   docker compose up -d --build
   ```

3. Download the default language model into the Ollama container.

   ```bash
   docker compose exec ollama ollama pull llama3.1:8b
   ```

4. Open [http://localhost:8001](http://localhost:8001). Check [http://localhost:8001/health](http://localhost:8001/health) for backend liveness.

The Compose stack includes the backend, Neo4j and Ollama. The first build and model download can take a while. Neo4j Browser is available at [http://localhost:7474](http://localhost:7474) with Bolt on port 7687 by default. The Compose file allows overriding the Neo4j host ports through `NEO4J_HTTP_PORT` and `NEO4J_BOLT_PORT`.

Compose bind-mounts `backend/credentials.json` even when Google is unused. Prepare a valid client file before starting, or remove that mount from your local Compose configuration if you do not need Google. See [Connect Google](#connect-google).

Useful commands

```bash
docker compose ps
docker compose logs -f backend
docker compose down
```

Named volumes retain graph data and downloaded models when the stack is stopped. Removing volumes deletes their stored data.

## Run locally

From the repository root, create a virtual environment and install dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start Ollama and pull the model in a separate terminal.

```bash
ollama serve
# In another terminal
ollama pull llama3.1:8b
```

If Ollama is already running, use the existing instance. Start Neo4j separately and set its connection values in the root `.env` or your process environment.

```dotenv
NEO4J_URI=neo4j://127.0.0.1:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=replace-with-your-local-password
```

Launch the app from the root.

```bash
python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8001 --reload
```

Open [http://127.0.0.1:8001](http://127.0.0.1:8001). The included macOS/zsh script `./RUN_OPTIMIZED.sh` starts a development server on port 8002 with additional model settings. When using it, adjust the Google callback URI to match the port.

The backend attempts startup even if optional services are unavailable. Check the relevant service health and logs before relying on memory or integrations.

## Configuration

Environment variables can be supplied by the process. The backend also reads `backend/.env` at startup, while the Neo4j connection module reads the root `.env`. For settings needed before modules load, export them in the process environment before starting the app. Docker Compose reads the root `.env` for substitution and passes the variables explicitly listed in `docker-compose.yml` to containers.

| Variable | Purpose |
| --- | --- |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` | Graph database connection. The graph module also accepts `neo4j_connection_url`, `neo4j_username` and `neo4j_password`. |
| `NEO4J_USER` | Compose username, defaults to `neo4j`. |
| `OLLAMA_HOST` | Ollama address. The local default is normally `http://localhost:11434`; Compose points to its Ollama service. |
| `ORBIX_AGENT_MODEL` | Default agent model, normally `llama3.1:8b`. A saved model selection takes precedence. |
| `ORBIX_AGENT_MAX_STEPS`, `ORBIX_AGENT_NUM_CTX`, `ORBIX_AGENT_NUM_PREDICT`, `ORBIX_AGENT_KEEP_ALIVE` | Agent iteration and Ollama generation settings. |
| `GOOGLE_REDIRECT_URI` | OAuth callback URL. The code defaults to `http://127.0.0.1:8000/auth/callback`; set it to the URL and port used for the app. |
| `AMADEUS_CLIENT_ID`, `AMADEUS_CLIENT_SECRET`, `SERPAPI_KEY` | Credentials for travel provider requests. Provider availability and quotas apply. |
| `ORBIX_GOOGLE_TIMEOUT_S`, `ORBIX_SERPAPI_TIMEOUT_S` | Time limits for external provider requests. |
| `ORBIX_MAINTENANCE_INTERVAL_S` | Background maintenance interval in seconds, default 900. |

For Compose, add any additional variables needed by the backend to its `environment` section. Keep personal credentials and tokens out of shared files. Model and integration selections are persisted in backend state files.

## Connect Google

1. In Google Cloud, create an OAuth client for a web application and enable the APIs you intend to use, including Gmail and Google Calendar. Drive access is requested for the Drive integration.
2. Download the client JSON as `backend/credentials.json`.
3. Register the exact callback URI for your running instance, such as `http://127.0.0.1:8001/auth/callback`.
4. Set `GOOGLE_REDIRECT_URI` to that same URI in the backend environment. For Compose, include it in the backend service's `environment` section and recreate the service.
5. Open the application and select the Google connection option, or visit `/auth/login`. Complete consent in the browser.

The default Gmail client stores its token in `backend/token.json`. Keep this file private. In the supplied Compose configuration, the OAuth volume is mounted at `/app/backend/oauth`, while the client defaults to `/app/backend/token.json`. The default token therefore does not persist in that volume across container recreation. If scopes change, reconnect Google to grant the additional permissions. Check `/auth/status` to see whether the client is authenticated.

## Integrations and travel

The integration catalog lives in `backend/mcp_host/registry.py`. It defines server commands, descriptions, defaults and configuration fields. The integration screen can enable or disable supported servers and save their settings.

The repository includes servers for graph memory, Google Workspace, web search, files, tasks, Git, GitHub, Slack, Notion, Drive and other services. Availability varies with configuration and installed dependencies. The Playwright entry currently specifies a macOS Chrome executable path, which may need adjustment on other platforms.

Travel planning combines extracted trip details with provider results and model-generated itineraries. Flights, hotels and attractions depend on provider access and may use fallback paths. Review live prices and availability directly with the provider before booking.

## Using the interface

- Use the central chat to ask questions or request actions. Examples include “Show my recent emails,” “Plan a three-day trip to Paris,” or “What is on my calendar tomorrow?”
- Use the calendar panel to browse dates and manage displayed events.
- Use the microphone control to record a message, subject to browser permissions.
- Open the model selector to switch between available models. Pull the desired model into Ollama first.
- Open Integrations to inspect available tools and their setup requirements.
- Start a new conversation to use a fresh session ID. Long-term graph memory may still be recalled.

Requests that send email, create meetings or modify data can have real effects through connected services. Review the requested recipients, dates and other details.

## API reference

FastAPI exposes interactive documentation at `/docs` and the OpenAPI schema at `/openapi.json`.

| Method and path | Purpose |
| --- | --- |
| `GET /` | Serve the browser interface. |
| `GET /health` | Backend liveness response. |
| `GET /memory/health` | Inspect memory availability. |
| `POST /workflow/chat` | Run the routed workflow with streamed events. |
| `POST /chat/stream`, `POST /chat`, `POST /agent/chat` | Alternative chat interfaces retained in the backend. |
| `POST /process-intent` | Process an intent request. |
| `POST /voice` | Upload audio as multipart form data; optional fields include `session_id` and `transcribe_only`. |
| `GET /auth/status`, `GET /auth/profile` | Inspect Google authentication and profile. |
| `GET /auth/login`, `GET /auth/callback` | Start and complete Google OAuth. |
| `GET /emails/latest`, `POST /emails/send` | Read recent email or send a message. |
| `POST /mail/generate-content` | Generate email subject and body. |
| `POST /meetings/create` | Create a Google Meet and optionally send an email. |
| `GET /calendar/events`, `POST /calendar/events` | List or create calendar events. |
| `POST /calendar/events/bulk` | Create multiple events. |
| `PUT /calendar/events/{event_id}`, `DELETE /calendar/events/{event_id}` | Update or remove an event. |
| `GET /model/list`, `POST /model/active` | Inspect or change the active model. |
| `GET /mcp/servers`, `POST /mcp/servers/{server_id}` | Inspect or update integration settings. |
| `POST /workflow/cleanup` | Trigger maintenance. |

Example streamed chat request

```bash
curl -N http://127.0.0.1:8001/workflow/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Hello, what can you help me with?","session_id":"demo-session"}'
```

The response is an SSE stream with JSON event data. Reuse a session ID for follow-up messages. Example model selection body

```json
{"model":"llama3.1:8b"}
```

## Project structure

```text
backend/
  main.py                 FastAPI routes and application lifecycle
  orchestration/          LangGraph workflow, routing and action handling
  intent_workflow/        Intent classification and multi-step execution
  llm/                    Ollama client, prompts and model registry
  mcp_host/               MCP client, registry, agent and startup
  mcp_servers/            Individual MCP tool servers
  google_service/         Gmail, mail generation and travel services
  graph/                  Neo4j memory, schema and SQLite working memory
  calendar_store.py       Local calendar event operations
  benchmark.py            Benchmark support
  eval_harness.py         Evaluation support
frontend/
  index.html              Browser interface
  script.js               Chat, calendar and integration UI behavior
  voice-input.js          Browser voice input
  style.css               Interface styling
voice/                    Standalone speech and wake-word scripts
tests/                    Python and JavaScript tests
Docs/                     Architecture diagrams and profile intake file
Dockerfile                Backend container build
docker-compose.yml        Local multi-service stack
requirements*.txt         Host, container and test dependencies
```

## Memory and persistence

SQLite working memory lives in `backend/graph/session.db` and holds sessions, messages, extraction queues and session context. Neo4j stores longer-lived entities and relationships. Maintenance retries pending memory work and cleans up expired messages. A temporary graph outage can delay long-term recall or writes.

Other state includes local calendar events in `backend/events.json`, integration settings in `backend/mcp_state.json`, model selection in `backend/model_state.json` and metrics under `backend/metrics/`. The Compose file mounts a state volume at `/app/backend/state`; the default file paths above and the SQLite database are outside that mount. Container recreation can discard state that is not separately persisted. Back up the data you need before deleting state or container volumes. Avoid publishing personal profiles, credentials, tokens or conversation databases.

## Testing and evaluation

Install test dependencies and run the Python suite from the repository root.

```bash
python -m pip install -r requirements-test.txt
python -m pytest
```

Run a focused test with `python -m pytest tests/test_calendar_read.py`. JavaScript tests use Node's built-in test runner.

```bash
node --test tests/*.cjs
```

Tests cover routing, memory lifecycle, email and meeting flows, travel clarification, model selection, API behavior and voice input. Some integration tests may need additional services or configuration. The backend also includes `benchmark.py`, `eval_harness.py` and per-turn metrics support for evaluating behavior and latency. These evaluations can run real workflows, so use a suitable test environment. For available options, run `python backend/eval_harness.py --help` or `python backend/benchmark.py --help`.

## Troubleshooting

| Symptom | Things to check |
| --- | --- |
| Backend does not start | Check Python dependencies or `docker compose logs backend`. Confirm the selected port is available. |
| Chat is slow or fails | Check Ollama is running and the selected model is downloaded. The first model load can take time and requires adequate RAM. |
| Memory is unavailable | Check Neo4j connectivity and credentials, then inspect `/memory/health`. For an existing Compose volume, changing the password in `.env` alone does not reset the database password. |
| Google login fails | Verify the OAuth client file, enabled APIs and exact redirect URI. Check the consent screen's test-user settings if the app is in testing. |
| Gmail or Drive is unavailable | Check `/auth/status` and reconnect if the token lacks required scopes. |
| Travel results are missing | Check provider credentials, quotas, connectivity and whether the request includes dates and locations. |
| Voice transcription fails | Check microphone permissions, audio input and backend logs. The first transcription may download the Whisper model. |
| An integration does not appear | Check the integration's enabled state, dependencies and configuration in the Integrations screen. |

## Development notes

- Start with `backend/orchestration/workflow.py` for the main workflow and `backend/orchestration/routing.py` for routing behavior.
- Add MCP integrations through the registry and corresponding server implementation, then add focused tests.
- The model registry includes native and legacy tool-call handling. Model behavior varies by template and available tools.
- `MODULES.md`, `PHASE2_SUMMARY.md` and `IMPLEMENTATION_COMPLETE.md` record earlier implementation milestones. Consult current source for the latest behavior.
- This repository is oriented toward a local, single-user assistant. Review deployment requirements before exposing it to other users or networks.
- No license file is included in this checkout. Consult the repository owner for licensing terms.
