"""
OrbixAI desktop launcher.

The app is already a local web app (backend/main.py serves the frontend on
127.0.0.1:8001). This wraps it in a native window and gates launch behind a
setup screen that checks prerequisites the user must install themselves.

    python desktop.py            # launch
    python desktop.py --check    # print preflight status, run self-checks, exit

Nothing here reimplements startup: once the gate passes, backend/main.py runs
run_startup() as it always has.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import webview

# The backend reads Neo4j/Ollama settings from the root .env via python-dotenv.
# The setup screen must read the same file or it reports on a different server
# than the app will actually connect to.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
BACKEND_LOG = ROOT / "backend.log"
# Keeps `ollama serve` and the backend from flashing a console window.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
APP_URL = "http://127.0.0.1:8001"
APP_PORT = 8001
NEO4J_BOLT = ("127.0.0.1", 7687)

OLLAMA_URL = "https://ollama.com/download"
NEO4J_URL = "https://neo4j.com/download/"
ALLOWED_URLS = {OLLAMA_URL, NEO4J_URL}

# Verified on-disk sizes (Q4_K_M). min_ram is the model plus headroom for the
# 3B extractor, Neo4j and the OS -- measured peak for the whole system was
# 8.5-12.4 GB across these models on a 16 GB machine.
MODELS = [
    {"id": "llama3.2:3b",         "gb": 2.0, "min_ram": 8,  "note": "smallest"},
    {"id": "gemma3:4b",           "gb": 3.3, "min_ram": 8,  "note": "fastest end-to-end"},
    {"id": "mistral:7b-instruct", "gb": 4.4, "min_ram": 16, "note": "weakest tool selection"},
    {"id": "qwen2.5:7b-instruct", "gb": 4.7, "min_ram": 16, "note": "highest task success"},
    {"id": "llama3.1:8b",         "gb": 4.9, "min_ram": 16, "note": "best tool selection"},
]
MODEL_IDS = {m["id"] for m in MODELS}
# Must match backend/mcp_host/extractor.py:EXTRACT_MODEL. If this model is not
# installed, extraction silently returns nothing and the graph stays empty.
EXTRACTOR = os.environ.get("ORBIX_EXTRACT_MODEL", "llama3.1:8b")


def total_ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except Exception:
        return 0.0


def models_for_ram(ram_gb: float) -> list[dict]:
    """Models that fit, plus why. ram_gb <= 0 means unknown -> offer everything."""
    if ram_gb <= 0:
        return [dict(m, fits=True) for m in MODELS]
    # Reported RAM runs under nominal (a "16 GB" machine reports ~15.7), so allow
    # a small margin or every 16 GB model hides on exactly the laptop we demo on.
    return [dict(m, fits=ram_gb + 0.5 >= m["min_ram"]) for m in MODELS]


def pct_from_layers(seen: dict[str, tuple[int, int]]) -> int:
    """Percent across a whole pull. Ollama reports progress per layer, not per
    model, so each layer must be summed or the bar resets several times."""
    if not seen:
        return 0
    total = sum(t for _, t in seen.values())
    if not total:
        return 0
    return int(100 * sum(c for c, _ in seen.values()) / total)


def _log_tail(lines: int = 3) -> str:
    """Last few lines of the backend log, for the error shown in the window."""
    try:
        tail = BACKEND_LOG.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return ""
    return " / ".join(tail[-lines:]) if tail else ""


def _port_open(host: str, port: int, timeout: float = 0.6) -> bool:
    with socket.socket() as s:
        s.settimeout(timeout)
        return s.connect_ex((host, port)) == 0


def _ollama_models() -> list[str] | None:
    """Installed model names, or None if the Ollama server isn't answering."""
    try:
        import ollama
        resp = ollama.list()
    except Exception:
        return None
    out = []
    for m in resp.get("models", []):
        name = m.get("model") or m.get("name")
        if name:
            out.append(name)
    return out


def _bolt_target() -> tuple[str, int]:
    """Host/port the app will actually connect to, from the same env the backend
    reads. Probing a hardcoded 7687 reports "not running" for anyone who moved
    the port (or runs the docker stack on an alternate host port)."""
    uri = (os.environ.get("neo4j_connection_url")
           or os.environ.get("NEO4J_URI") or "")
    if uri:
        parts = urlsplit(uri if "//" in uri else f"//{uri}")
        if parts.hostname:
            return parts.hostname, parts.port or NEO4J_BOLT[1]
    return NEO4J_BOLT


def _installed_from_registry() -> bool:
    """Any Neo4j entry in the Windows uninstall registry.

    Matching on folder names does not survive Neo4j's own renames: Desktop 2
    installs to "Neo4j Desktop 2", not "Neo4j Desktop", so a path list silently
    reported "not installed" on a machine that had it. The registry is what the
    installer itself writes, so it holds for Desktop 1, 2 and whatever is next.
    """
    if sys.platform != "win32":
        return False
    try:
        import winreg
    except ImportError:
        return False
    roots = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    ]
    for hive, path in roots:
        try:
            with winreg.OpenKey(hive, path) as key:
                for i in range(winreg.QueryInfoKey(key)[0]):
                    try:
                        with winreg.OpenKey(key, winreg.EnumKey(key, i)) as sub:
                            name, _ = winreg.QueryValueEx(sub, "DisplayName")
                    except OSError:
                        continue
                    if "neo4j" in str(name).lower():
                        return True
        except OSError:
            continue
    return False


def neo4j_state() -> dict:
    """Running, and whether we could start it ourselves.

    Neo4j Desktop has no supported command line, so it can only be detected and
    pointed at. A Community/Enterprise server install puts `neo4j` on PATH and
    can be started for the user.
    """
    cli = shutil.which("neo4j")
    # Any versioned Program Files folder, for a portable/zip install that neither
    # registers itself nor lands on PATH.
    globbed = any(
        True
        for root in (os.environ.get("ProgramFiles", ""),
                     os.environ.get("ProgramFiles(x86)", ""),
                     str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs"))
        if root and Path(root).is_dir()
        for _ in Path(root).glob("Neo4j*")
    )
    return {
        "running": _port_open(*_bolt_target()),
        "can_start": cli is not None,
        "installed": cli is not None or _installed_from_registry() or globbed,
    }


def preflight() -> dict:
    """Probe everything the setup screen reports on. Never raises."""
    installed = shutil.which("ollama") is not None
    models = _ollama_models() if installed else None
    ram = total_ram_gb()
    return {
        "ollama_installed": installed,
        "ollama_running": models is not None,
        "models": models or [],
        "extractor": EXTRACTOR,
        "has_extractor": EXTRACTOR in (models or []),
        "neo4j": neo4j_state(),
        "ram_gb": round(ram, 1),
        "catalog": models_for_ram(ram),
        # Ollama is required; Neo4j only degrades long-term memory.
        "can_start": bool(models),
    }


class Api:
    """Exposed to the setup page as window.pywebview.api.*

    The page can still reach this bridge after the window navigates to the app,
    and the app renders model replies and email bodies via innerHTML. So every
    method here must be safe to call with attacker-chosen arguments: open_url
    and pull both check against fixed allowlists rather than trusting input.

    Long operations run on a worker thread and report through task_status(), so
    the window never blocks waiting on a download or a backend boot.
    """

    def __init__(self) -> None:
        self._task: dict = {"name": None, "status": "idle", "pct": 0, "error": None}
        self._backend: subprocess.Popen | None = None

    # -- probes ----------------------------------------------------------
    def check(self) -> dict:
        return preflight()

    def open_url(self, url: str) -> bool:
        if url not in ALLOWED_URLS:
            return False
        import webbrowser
        webbrowser.open(url)
        return True

    # -- background tasks --------------------------------------------------
    def task_status(self) -> dict:
        return dict(self._task)

    def _start(self, name: str, fn) -> dict:
        if self._task["status"] == "running":
            return {"ok": False, "error": "another task is already running"}
        self._task = {"name": name, "status": "running", "pct": 0, "error": None}
        threading.Thread(target=self._run, args=(fn,), daemon=True).start()
        return {"ok": True}

    def _run(self, fn) -> None:
        try:
            fn()
            self._task["pct"] = 100
            self._task["status"] = "done"
        except Exception as e:  # noqa: BLE001 - surfaced in the UI
            self._task["status"] = "error"
            self._task["error"] = str(e)

    def start_ollama(self) -> dict:
        return self._start("ollama", self._do_start_ollama)

    def start_neo4j(self) -> dict:
        if not shutil.which("neo4j"):
            return {"ok": False, "error": "Neo4j Desktop cannot be started from here — "
                                          "open it and press Start on your database."}
        return self._start("neo4j", self._do_start_neo4j)

    def pull(self, model: str) -> dict:
        if model not in MODEL_IDS:
            return {"ok": False, "error": "unknown model"}
        return self._start("pull", lambda: self._do_pull(model))

    def start_app(self) -> dict:
        return self._start("app", self._do_start_app)

    # -- task bodies -------------------------------------------------------
    def _do_start_ollama(self) -> None:
        """shortcut: duplicates mcp_host.startup.ensure_ollama rather than importing
        it, because that module imports working_memory at module level and the setup
        screen must survive a backend that cannot be imported. Keep the two in sync
        if the detached-process flags change; merge them if a third caller appears."""
        if not shutil.which("ollama"):
            raise RuntimeError("ollama is not on PATH")
        flags = 0
        kw: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0)
        else:
            kw["start_new_session"] = True
        subprocess.Popen(["ollama", "serve"], creationflags=flags | NO_WINDOW, **kw)
        for i in range(30):
            time.sleep(1)
            self._task["pct"] = int(100 * i / 30)
            if _ollama_models() is not None:
                return
        raise RuntimeError("ollama did not become ready in 30s")

    def _do_start_neo4j(self) -> None:
        subprocess.Popen(["neo4j", "start"], creationflags=NO_WINDOW,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for i in range(60):  # Neo4j is slower to accept connections than Ollama
            time.sleep(1)
            self._task["pct"] = int(100 * i / 60)
            if _port_open(*NEO4J_BOLT):
                return
        raise RuntimeError("Neo4j did not start listening on 7687 within 60s")

    def _do_pull(self, model: str) -> None:
        import ollama
        seen: dict[str, tuple[int, int]] = {}
        for ev in ollama.pull(model, stream=True):
            digest, total = ev.get("digest"), ev.get("total")
            if digest and total:
                seen[digest] = (ev.get("completed") or 0, total)
                self._task["pct"] = pct_from_layers(seen)

    def _do_start_app(self) -> None:
        """Boot backend/main.py as a subprocess. A subprocess (rather than uvicorn
        in a thread) keeps main.py's own sys.path setup intact, and a backend crash
        cannot take the window down with it. The page navigates once this finishes."""
        if _port_open("127.0.0.1", APP_PORT):
            return
        # Capture output: without this a crash surfaces only as an exit code,
        # which tells the user nothing about what actually went wrong.
        log = open(BACKEND_LOG, "w", encoding="utf-8", errors="replace")
        self._backend = subprocess.Popen(
            [sys.executable, "main.py"], cwd=str(BACKEND),
            stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
        )
        for i in range(180):  # first run loads models from cold; be patient
            time.sleep(1)
            self._task["pct"] = int(100 * i / 180)
            if _port_open("127.0.0.1", APP_PORT):
                return
            if self._backend.poll() is not None:
                raise RuntimeError(
                    f"backend exited with code {self._backend.returncode}. "
                    f"{_log_tail()} (full log: {BACKEND_LOG})")
        raise RuntimeError(f"backend did not start in 180s. {_log_tail()}")

    def shutdown(self) -> None:
        if self._backend and self._backend.poll() is None:
            self._backend.terminate()


SETUP_HTML = """<!doctype html><html><head><meta charset="utf-8">
<style>
 :root{--bg:#faf9f7;--fg:#1a1a1a;--mut:#6b6b6b;--ok:#1a7f37;--bad:#b42318;--line:#e3e0dc;--acc:#2f5fd0}
 @media(prefers-color-scheme:dark){:root{--bg:#17181a;--fg:#ededed;--mut:#9a9a9a;--line:#2e3034;--acc:#7aa2f7}}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);
  font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;padding:28px 32px}
 h1{font-size:20px;margin:0 0 2px} .sub{color:var(--mut);margin-bottom:22px}
 .row{display:flex;align-items:center;gap:10px;padding:11px 0;border-bottom:1px solid var(--line)}
 .row:last-of-type{border-bottom:0} .grow{flex:1;min-width:0}
 .dot{width:9px;height:9px;border-radius:50%;flex:none}
 .ok{background:var(--ok)} .bad{background:var(--bad)} .warn{background:#b58900}
 .hint{color:var(--mut);font-size:12.5px}
 button{font:inherit;padding:6px 13px;border:1px solid var(--line);border-radius:7px;
  background:transparent;color:var(--fg);cursor:pointer} button:hover{border-color:var(--acc)}
 button:disabled{opacity:.45;cursor:default} .primary{background:var(--acc);color:#fff;border-color:var(--acc)}
 h2{font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:var(--mut);margin:26px 0 6px}
 select{font:inherit;padding:6px;border-radius:7px;border:1px solid var(--line);
  background:transparent;color:var(--fg);max-width:330px}
 .bar{height:5px;background:var(--line);border-radius:3px;overflow:hidden;margin-top:9px;display:none}
 .bar i{display:block;height:100%;width:0;background:var(--acc);transition:width .3s}
 .err{color:var(--bad);font-size:12.5px;margin-top:8px;display:none}
 footer{margin-top:26px;display:flex;gap:10px;align-items:center}
</style></head><body>
<h1>OrbixAI</h1><div class="sub">Local-first assistant. Checking what it needs.</div>
<div id="checks"></div>
<h2>Language model</h2>
<div class="hint" id="ramline"></div>
<div class="row"><select id="sel" class="grow"></select><button id="pullbtn">Download</button></div>
<div class="bar" id="bar"><i id="fill"></i></div>
<div class="err" id="err"></div>
<footer><button class="primary" id="start" disabled>Start OrbixAI</button>
<button id="recheck">Re-check</button><span class="hint" id="note"></span></footer>
<script>
const APP_URL="__APP_URL__";
const api=()=>window.pywebview.api;
const $=id=>document.getElementById(id);
function showErr(m){$('err').textContent=m;$('err').style.display='block'}
function row(cls,label,hint,btn){return `<div class="row"><span class="dot ${cls}"></span>
 <div class="grow"><div>${label}</div><div class="hint">${hint}</div></div>${btn||''}</div>`}

// Every long action runs on a Python worker thread; we poll instead of waiting,
// so the window stays responsive and shows progress.
function watch(onDone){
 $('bar').style.display='block'; $('err').style.display='none';
 const t=setInterval(async()=>{
  const p=await api().task_status();
  $('fill').style.width=(p.pct||0)+'%';
  if(p.status==='done'){clearInterval(t);$('bar').style.display='none';onDone()}
  if(p.status==='error'){clearInterval(t);$('bar').style.display='none';showErr(p.error);reset()}
 },500);
}
function reset(){
 $('pullbtn').disabled=false;
 const s=$('start'); s.disabled=false; s.textContent='Start OrbixAI';
}
async function refresh(){
 const s=await api().check();
 let h='';
 if(!s.ollama_installed) h+=row('bad','Ollama — not installed',
   'Required. Runs the language model on your machine.',
   '<button onclick="go(this)" data-url="ollama">Get Ollama</button>');
 else if(!s.ollama_running) h+=row('warn','Ollama — installed but not running','',
   '<button onclick="startOllama(this)">Start it</button>');
 else h+=row('ok','Ollama — running',s.models.length+' model(s) installed');
 const n=s.neo4j;
 if(n.running) h+=row('ok','Neo4j — running','Long-term memory across sessions.');
 else if(!n.installed) h+=row('warn','Neo4j — not installed',
   'Optional. Without it the assistant forgets between sessions.',
   '<button onclick="go(this)" data-url="neo4j">Get Neo4j</button>');
 else if(n.can_start) h+=row('warn','Neo4j — installed but not running','',
   '<button onclick="startNeo4j(this)">Start it</button>');
 else h+=row('warn','Neo4j — installed but not running',
   'Open Neo4j Desktop and press Start on your database, then Re-check.','');
 if(s.ollama_running&&!s.has_extractor) h+=row('warn','Memory extractor missing',
   s.extractor+' writes facts to the graph. Without it, nothing is remembered.','');
 $('checks').innerHTML=h;
 $('ramline').textContent = s.ram_gb
  ? s.ram_gb+' GB RAM detected — models needing more are marked.' : 'RAM unknown — all models listed.';
 $('sel').innerHTML=s.catalog.map(m=>`<option value="${m.id}" ${m.fits?'':'disabled'}>`
  +`${m.id} · ${m.gb} GB · ${m.note}${s.models.includes(m.id)?' · installed':''}`
  +`${m.fits?'':' · needs '+m.min_ram+' GB RAM'}</option>`).join('');
 $('start').disabled=!s.can_start;
 $('note').textContent=s.can_start?'':'Install Ollama and one model to continue.';
}
function go(b){api().open_url(b.dataset.url==='ollama'
 ?'https://ollama.com/download':'https://neo4j.com/download/')}
async function startOllama(b){
 b.disabled=true; b.textContent='Starting…';
 const r=await api().start_ollama(); if(!r.ok){showErr(r.error);return}
 watch(refresh);
}
async function startNeo4j(b){
 b.disabled=true; b.textContent='Starting…';
 const r=await api().start_neo4j(); if(!r.ok){showErr(r.error);b.disabled=false;b.textContent='Start it';return}
 watch(refresh);
}
$('pullbtn').onclick=async()=>{
 $('pullbtn').disabled=true;
 const r=await api().pull($('sel').value);
 if(!r.ok){showErr(r.error);$('pullbtn').disabled=false;return}
 watch(()=>{$('pullbtn').disabled=false;refresh()});
};
$('recheck').onclick=refresh;
$('start').onclick=async()=>{
 const s=$('start'); s.disabled=true; s.textContent='Starting…';
 const r=await api().start_app();
 if(!r.ok){showErr(r.error);reset();return}
 watch(()=>{location.href=APP_URL});
};
window.addEventListener('pywebviewready',refresh);
</script></body></html>"""


def _self_check() -> None:
    assert all(m["fits"] for m in models_for_ram(0)), "unknown RAM must offer everything"
    assert not any(m["fits"] for m in models_for_ram(4) if m["min_ram"] == 16), \
        "4 GB machine must not be offered 16 GB models"
    assert all(m["fits"] for m in models_for_ram(32)), "32 GB must fit everything"
    assert all(m["fits"] for m in models_for_ram(15.7) if m["min_ram"] == 16), \
        "a 16 GB machine reporting 15.7 must still be offered 16 GB models"

    assert pct_from_layers({}) == 0
    assert pct_from_layers({"a": (0, 10)}) == 0
    # two layers, half of the total done -> 50, not 100 then reset
    assert pct_from_layers({"a": (10, 10), "b": (0, 10)}) == 50
    assert pct_from_layers({"a": (10, 10), "b": (10, 10)}) == 100
    assert pct_from_layers({"a": (0, 0)}) == 0, "zero-size layer must not divide by zero"

    # Port probed must follow the env the backend uses, not a hardcoded 7687.
    for var in ("neo4j_connection_url", "NEO4J_URI"):
        os.environ.pop(var, None)
    assert _bolt_target() == NEO4J_BOLT, "no env -> default bolt target"
    os.environ["NEO4J_URI"] = "neo4j://10.0.0.5:7999"
    assert _bolt_target() == ("10.0.0.5", 7999), "must honour NEO4J_URI host and port"
    os.environ["NEO4J_URI"] = "neo4j://example.test"
    assert _bolt_target() == ("example.test", 7687), "URI without a port -> default port"
    del os.environ["NEO4J_URI"]

    api = Api()
    assert api.open_url("https://evil.example/x") is False, "open_url must reject unlisted URLs"
    assert api.pull("evil-model")["ok"] is False, "pull must reject unlisted models"
    assert api.pull("../../etc/passwd")["ok"] is False
    assert api.task_status()["status"] == "idle", "a rejected pull must not start a task"
    print("self-check ok")


def main() -> int:
    if "--check" in sys.argv:
        print(json.dumps(preflight(), indent=2))
        _self_check()
        return 0

    api = Api()
    webview.create_window("OrbixAI", html=SETUP_HTML.replace("__APP_URL__", APP_URL),
                          js_api=api, width=820, height=720, min_size=(640, 560))
    try:
        webview.start()
    finally:
        api.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
