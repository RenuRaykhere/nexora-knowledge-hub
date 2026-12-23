"""Single entry point for the Nexora Knowledge Hub.

    python run.py              set up anything missing, then start API + UI and open the browser
                               (add --no-browser to skip opening the browser)
    python run.py backend      API only (http://localhost:8000/docs)
    python run.py frontend     Streamlit UI only (http://localhost:8501)
    python run.py ingest       incremental ingestion of data/documents
    python run.py eval         retrieval/answer benchmark
    python run.py test         run the test suite

First run: creates .venv, installs pinned dependencies (CPU torch), writes .env with a generated JWT secret and
generated demo passwords, and creates the fictional sample documents if data/documents is empty.
"""
from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
API_PORT = int(os.getenv("API_PORT", "8000"))
UI_PORT = int(os.getenv("UI_PORT", "8501"))


def auth_enabled() -> bool:
    """Read AUTH_ENABLED the way the backend does: environment first, then .env, default true."""
    value = os.getenv("AUTH_ENABLED")
    env_path = ROOT / ".env"
    if value is None and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("AUTH_ENABLED="):
                value = line.split("=", 1)[1]
    return (value or "true").strip().lower() in {"1", "true", "yes", "on"}


def log(message: str) -> None:
    print(f"[nexora] {message}", flush=True)


def in_project_venv() -> bool:
    return Path(sys.prefix).resolve() == VENV.resolve()


def ensure_venv() -> None:
    """Create .venv and install dependencies, then re-run this script inside it."""
    if in_project_venv():
        return
    if not VENV_PYTHON.exists():
        log("Creating virtual environment in .venv ...")
        venv.EnvBuilder(with_pip=True).create(VENV)
        pip = [str(VENV_PYTHON), "-m", "pip", "install", "--disable-pip-version-check"]
        subprocess.check_call([*pip, "--upgrade", "pip"])
        torch_pin = next(line for line in (ROOT / "requirements.txt").read_text().splitlines() if line.startswith("torch=="))
        log("Installing CPU-only PyTorch (one-time, large download) ...")
        subprocess.check_call([*pip, torch_pin, "--index-url", TORCH_INDEX])
        log("Installing project dependencies ...")
        subprocess.check_call([*pip, "-r", str(ROOT / "requirements.txt")])
    try:
        sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]]))
    except KeyboardInterrupt:
        sys.exit(0)


def ensure_env_file() -> None:
    env_path = ROOT / ".env"
    if env_path.exists():
        return
    admin_password = secrets.token_urlsafe(9)
    employee_password = secrets.token_urlsafe(9)
    lines = []
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith("JWT_SECRET_KEY="):
            line = f"JWT_SECRET_KEY={secrets.token_urlsafe(48)}"
        elif line.startswith("BOOTSTRAP_ADMIN_PASSWORD="):
            line = f"BOOTSTRAP_ADMIN_PASSWORD={admin_password}"
        elif line.startswith("BOOTSTRAP_EMPLOYEE_PASSWORD="):
            line = f"BOOTSTRAP_EMPLOYEE_PASSWORD={employee_password}"
        lines.append(line)
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("Created .env with a generated JWT secret and demo accounts:")
    log(f"    admin    / {admin_password}")
    log(f"    employee / {employee_password}")
    log("    (stored in .env - change them there; existing users keep their password)")


def ensure_sample_documents() -> None:
    sys.path.insert(0, str(ROOT))
    from backend.app.core.config import get_settings

    docs_dir = get_settings().documents_dir
    if docs_dir.exists() and any(p.is_file() for p in docs_dir.rglob("*")):
        return
    log("Document library is empty - generating the fictional Nexora sample documents ...")
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "create_sample_documents.py")])


def models_cached() -> bool:
    """True when the configured embedding and reranker weights are already in the Hugging Face cache."""
    try:
        from huggingface_hub import try_to_load_from_cache

        from backend.app.core.config import get_settings

        settings = get_settings()
        repos = [settings.embedding_model] + ([settings.reranker_model] if settings.reranker_enabled else [])
        return all(isinstance(try_to_load_from_cache(repo, "model.safetensors"), str) for repo in repos)
    except Exception:
        return False


def child_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    env.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTP downloads are more reliable on some networks
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if models_cached():
        env.setdefault("HF_HUB_OFFLINE", "1")  # skip update checks once models are downloaded
    env["API_BASE_URL"] = f"http://localhost:{API_PORT}"
    env["PYTHONPATH"] = str(ROOT)
    return env


def backend_cmd() -> list[str]:
    return [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", str(API_PORT)]


def frontend_cmd() -> list[str]:
    return [sys.executable, "-m", "streamlit", "run", str(ROOT / "frontend" / "app.py"),
            "--server.port", str(UI_PORT), "--server.address", "127.0.0.1"]


def wait_for(url: str, seconds: int) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                if response.status == 200:
                    return True
        except OSError:
            time.sleep(1)
    return False


def run_all(open_browser: bool = True) -> int:
    env = child_env()
    log(f"Starting API on http://localhost:{API_PORT} ...")
    backend = subprocess.Popen(backend_cmd(), cwd=ROOT, env=env)
    processes = [backend]
    try:
        if not wait_for(f"http://localhost:{API_PORT}/api/v1/health", 180):
            log("API did not become healthy - see the log output above.")
            return 1
        log(f"Starting UI on http://localhost:{UI_PORT} ...")
        processes.append(subprocess.Popen(frontend_cmd(), cwd=ROOT, env=env))
        if wait_for(f"http://localhost:{UI_PORT}/_stcore/health", 120):
            log(f"Ready: http://localhost:{UI_PORT}   (API docs: http://localhost:{API_PORT}/docs)  - Ctrl+C to stop")
            log("Indexing and model warm-up continue in the background on first start.")
            if auth_enabled():
                log("Sign in as 'admin' or 'employee' - passwords are BOOTSTRAP_*_PASSWORD in .env")
            if open_browser:
                webbrowser.open(f"http://localhost:{UI_PORT}")
        while all(p.poll() is None for p in processes):
            time.sleep(1)
        return next((p.returncode for p in processes if p.poll() is not None), 0) or 0
    except KeyboardInterrupt:
        log("Stopping ...")
        return 0
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


def main() -> int:
    ensure_venv()
    os.chdir(ROOT)
    positional = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    command = positional[0] if positional else "all"
    ensure_env_file()
    env = child_env()
    os.environ.update({k: v for k, v in env.items() if k.startswith(("HF_", "TOKENIZERS", "PYTHONPATH"))})

    if command in ("all", "backend", "ingest", "eval"):
        ensure_sample_documents()
    if command == "all":
        return run_all(open_browser="--no-browser" not in sys.argv)
    if command == "backend":
        return subprocess.call(backend_cmd(), cwd=ROOT, env=env)
    if command == "frontend":
        return subprocess.call(frontend_cmd(), cwd=ROOT, env=env)
    if command == "ingest":
        return subprocess.call([sys.executable, str(ROOT / "scripts" / "ingest_documents.py"), *sys.argv[2:]], cwd=ROOT, env=env)
    if command == "eval":
        return subprocess.call([sys.executable, "-m", "evaluation.evaluate", *sys.argv[2:]], cwd=ROOT, env=env)
    if command == "test":
        return subprocess.call([sys.executable, "-m", "pytest", *sys.argv[2:]], cwd=ROOT, env=env)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
