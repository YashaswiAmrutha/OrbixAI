# Installing OrbixAI

OrbixAI is a local-first assistant. The language model, the knowledge graph and the
app all run on your own machine — nothing is sent to a hosted LLM.

Two ways to install. Pick one:

| | [Path A — Desktop app](#path-a--desktop-app-recommended) | [Path B — Docker](#path-b--docker) |
|---|---|---|
| Best for | normal use, voice, microphone | servers, clean isolation |
| Needs | Python 3.11, Ollama | Docker Desktop only |
| Microphone / voice | yes | no (no audio device in container) |
| Setup | guided window, picks a model for your RAM | one command |

---

## Before you start (both paths)

- **Disk:** ~10 GB (the language model is 2–5 GB of that).
- **RAM:** 8 GB minimum, 16 GB recommended. The setup screen hides models that
  will not fit your machine.
- **OS:** Windows 10/11, macOS or Linux.

Get the code:

```bash
git clone https://github.com/YashaswiAmrutha/OrbixAI.git
cd OrbixAI
```

---

## Path A — Desktop app (recommended)

### 1. Install Ollama

Download from <https://ollama.com/download> and run the installer. This is what runs
the language model locally. **Required** — OrbixAI will not start without it.

### 2. Install Python 3.11

From <https://www.python.org/downloads/> (3.11 or newer). On Windows, tick
**"Add python.exe to PATH"** in the installer.

### 3. Install the Python dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. (Optional) Install Neo4j for long-term memory

Without Neo4j the assistant works, but forgets everything between sessions.

Download **Neo4j Desktop** from <https://neo4j.com/download/>, create a local
database, and start it. Then create a `.env` file in the project root:

```ini
NEO4J_URI=neo4j://127.0.0.1:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-database-password
```

Create the graph indexes **once**:

```bash
python backend/graph/init_schema.py
```

### 5. Launch

```bash
python desktop.py
```

A setup window opens and checks what is present:

- **Ollama** — offers to start it if installed but not running.
- **Neo4j** — reports its state; optional, so you can continue without it.
- **Language model** — lists models with sizes, marking any that need more RAM
  than you have. Pick one and press **Download** (one-time, a few GB).

Then press **Start OrbixAI**. The first start is slow (a minute or two) because
models load from cold. After that the window is the app.

To see the same checks as plain text without opening a window:

```bash
python desktop.py --check
```

### Which model to pick

| Model | Size | RAM | Notes |
|---|---|---|---|
| `llama3.2:3b` | 2.0 GB | 8 GB | smallest |
| `gemma3:4b` | 3.3 GB | 8 GB | fastest end-to-end |
| `mistral:7b-instruct` | 4.4 GB | 16 GB | weakest tool selection |
| `qwen2.5:7b-instruct` | 4.7 GB | 16 GB | highest task success |
| `llama3.1:8b` | 4.9 GB | 16 GB | best tool selection |

Memory extraction (what writes facts into the graph) uses `llama3.1:8b` by default.
On an 8 GB machine that model will not fit, so point extraction at the model you
actually downloaded — otherwise the setup screen warns *"Memory extractor missing"*
and nothing is ever remembered:

```ini
# .env
ORBIX_EXTRACT_MODEL=llama3.2:3b
```

---

## Path B — Docker

Needs Docker Desktop (<https://www.docker.com/products/docker-desktop/>) and nothing else.

```bash
cp .env.docker.example .env      # then edit it and set NEO4J_PASSWORD
docker compose up -d
```

Open <http://localhost:8001>.

Pull a model into the Ollama container once the stack is up:

```bash
docker exec -it orbix-ollama ollama pull llama3.1:8b
```

Create the graph indexes once:

```bash
docker exec -it orbix-backend python backend/graph/init_schema.py
```

Notes:

- `NEO4J_PASSWORD` is applied only when the database volume is **first** created.
  Changing it later does nothing unless you run `docker compose down -v` (which
  deletes the graph).
- The project directory is mounted at `/workspace` — that is the container's entire
  view of your disk, and what the file and git tools can reach. Narrow it in
  `docker-compose.yml` if that is more than you want exposed.
- No microphone. Voice input needs Path A.

---

## Optional: Gmail, Calendar and Meet

Skip this and everything else still works; Gmail features show a "not set up" notice.

1. Open <https://console.cloud.google.com/> and create a project.
2. **APIs & Services → Library**: enable **Gmail API** and **Google Calendar API**.
3. **APIs & Services → OAuth consent screen**: set it up as **External**, and add
   your own Google account under **Test users**.
4. **APIs & Services → Credentials → Create credentials → OAuth client ID**:
   - Application type: **Web application**
   - Authorized redirect URI: `http://127.0.0.1:8001/auth/callback`
5. Download the JSON and save it as **`backend/credentials.json`**.
6. Restart OrbixAI, then visit <http://127.0.0.1:8001/auth/login> and sign in once.

`credentials.json` and the `token.json` it produces are gitignored — they are your
own credentials and must never be committed.

If the redirect URI in Google Cloud does not match the port the app serves on, sign-in
fails with `redirect_uri_mismatch`. The app serves on **8001**. To use a different
port, set `GOOGLE_REDIRECT_URI` in `.env` to match what you registered.

---

## Optional: other integrations

All optional. Add to `.env` only the ones you want; each is inert without its key.

```ini
ORBIX_GITHUB_TOKEN=        # GitHub repo tools
ORBIX_NOTION_TOKEN=        # Notion search
ORBIX_SLACK_BOT_TOKEN=     # Slack channels
ORBIX_MAPS_API_KEY=        # maps and places
SERPAPI_API_KEY=           # web search, hotel search
AMADEUS_CLIENT_ID=         # flight search
AMADEUS_CLIENT_SECRET=

ORBIX_FILES_ROOTS=         # folders the file tools may read (default: project dir)
ORBIX_GIT_ROOTS=           # local git clones the git tools may read
```

---

## Troubleshooting

**Setup window says Ollama is not installed, but it is.**
Ollama is not on `PATH`. Close the window, open a new terminal, confirm
`ollama --version` works, then relaunch.

**"Backend exited with code 1".**
Read `backend.log` in the project root — the real error is at the end of it. The
window shows only the last few lines.

**Port 8001 already in use.**
Something else is on it. Stop that, or run the backend directly on another port —
but then also update `GOOGLE_REDIRECT_URI` and the URI registered in Google Cloud.

**Neo4j shows "installed but not running" and the Start button is missing.**
Neo4j Desktop has no supported command line, so it cannot be started for you. Open
Neo4j Desktop, press **Start** on your database, then press **Re-check**.

**The assistant never remembers anything across sessions.**
Either Neo4j is not running, or the extraction model is not installed. Both are
reported on the setup screen. See `ORBIX_EXTRACT_MODEL` above.

**First reply takes a minute.**
Expected on a cold start — the model is being loaded into memory. Later replies are
much faster.
