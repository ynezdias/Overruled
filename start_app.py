"""
Start the website on your own computer (Mac, Windows or Linux).

    Mac/Linux:  python3 start_app.py
    Windows:    py start_app.py

The first run makes a private Python folder (.app_venv) and installs what the app
needs. Press Ctrl+C to stop. Options: --port 8001, --no-browser
"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGENT = ROOT / "data_pipeline" / "agent"
DATA = Path(os.environ.get("OVERRULED_DATA", ROOT / "data_pipeline" / "data")).resolve()
VENV = ROOT / ".app_venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")


def install() -> None:
    """Make the private Python folder, and install packages when the list changes."""
    req = AGENT / "requirements.txt"
    want = hashlib.sha256(req.read_bytes()).hexdigest()
    done = VENV / "installed.txt"
    if PY.exists() and done.exists() and done.read_text() == want:
        return
    print("Installing what the app needs (first run only, needs internet)...", flush=True)
    if not PY.exists():
        venv.create(VENV, with_pip=True)
    subprocess.run([str(PY), "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", str(req)], check=True)
    done.write_text(want)


def check_model() -> None:
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=3) as r:
            names = {m.get("name") for m in json.load(r).get("models", [])}
    except (OSError, ValueError):
        print("Live AI: OFF. Ollama isn't running. To turn it on, install Ollama from https://ollama.com/download,\n"
              f"         open it, and run:  ollama pull {MODEL}\n"
              "         The app still works without it, by matching your words.")
        return
    if {MODEL, f"{MODEL}:latest"} & names:
        print(f"Live AI: ON ({MODEL})")
    else:
        print(f"Live AI: OFF. Ollama is running but the model isn't downloaded. Run:  ollama pull {MODEL}")


def port_is_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def open_when_ready(url: str) -> None:
    for _ in range(120):
        try:
            urllib.request.urlopen(f"{url}/api/health", timeout=5).close()
            webbrowser.open(url)
            return
        except OSError:
            time.sleep(0.5)


def main() -> int:
    ap = argparse.ArgumentParser(description="Start the Overruled, Eventually website on this computer.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    if sys.version_info < (3, 10):
        print(f"This needs Python 3.10 or newer (you have {sys.version.split()[0]}). Get it from https://www.python.org/downloads/")
        return 1
    missing = [f for f in ("search_index.json", "explorer_data.json") if not (DATA / f).exists()]
    if missing:
        print(f"Missing from {DATA}: {', '.join(missing)}\nGet the latest version of the project (git pull) and try again.")
        return 1
    if not port_is_free(a.port):
        print(f"Port {a.port} is already in use. The app may already be running at http://localhost:{a.port}\n"
              f"If not, use another port: start_app.py --port {a.port + 1}")
        return 1
    try:
        install()
    except subprocess.CalledProcessError:
        print("The install failed. Check your internet connection, then run this again.")
        return 1

    check_model()
    if not (DATA / "treatments.json").exists():
        print("Treatment labels: NOT READY. Dissents will say \"Not fully checked\".")
    url = f"http://localhost:{a.port}"
    print(f"\nWebsite: {url}\nPress Ctrl+C to stop it.\n", flush=True)
    if not a.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    env = {**os.environ, "PYTHONUTF8": "1", "OVERRULED_DATA": str(DATA)}
    try:
        return subprocess.run([str(PY), "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", str(a.port),
                               "--log-level", "warning"], cwd=AGENT, env=env).returncode
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
