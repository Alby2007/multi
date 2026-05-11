"""
LLM client — Groq (preferred) or Ollama fallback.
All LLM calls go through complete() so the backend is swappable.

Priority:
  1. GROQ_API_KEY set → use Groq API (fast, free tier)
  2. Otherwise        → use Ollama at OLLAMA_URL

Groq model default : llama-3.1-8b-instant  (fast, free)
Ollama model default: qwen2.5:14b
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
import urllib.error

# ---------------------------------------------------------------------------
# Load .env if present (simple parser, no external deps)
# ---------------------------------------------------------------------------
def _load_dotenv() -> None:
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

_load_dotenv()

GROQ_API_URL   = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL     = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
OLLAMA_MODEL   = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b")
DEFAULT_MODEL  = GROQ_MODEL  # used by is_available()


def _groq_complete(system: str, user: str, max_tokens: int, temperature: float) -> str:
    api_key = os.environ.get("GROQ_API_KEY", "")
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        GROQ_API_URL,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "python-requests/2.31.0",
        },
        method="POST",
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            err_body = e.read().decode()
            if e.code == 429:
                wait = 20 * (attempt + 1)
                print(f"[GROQ] rate limited — waiting {wait}s (attempt {attempt+1}/5)")
                time.sleep(wait)
                continue
            raise RuntimeError(f"Groq API error {e.code}: {err_body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Groq unreachable: {e}") from e
    raise RuntimeError("Groq rate limit: max retries exceeded")


def _ollama_complete(system: str, user: str, max_tokens: int, temperature: float) -> str:
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": f"<system>{system}</system>\n\n{user}",
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body.get("response", "").strip()
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama unreachable at {url}: {e}") from e


def complete(
    system: str,
    user: str,
    max_tokens: int = 512,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
) -> str:
    """Route to Groq if API key present, else Ollama."""
    if os.environ.get("GROQ_API_KEY"):
        return _groq_complete(system, user, max_tokens, temperature)
    return _ollama_complete(system, user, max_tokens, temperature)


def is_available(model: str = DEFAULT_MODEL) -> bool:
    """Returns True if the active backend is reachable."""
    if os.environ.get("GROQ_API_KEY"):
        try:
            _groq_complete("You are a test.", "Reply with the single word: ok", 5, 0.0)
            return True
        except Exception:
            return False
    # Ollama fallback
    try:
        url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
        payload = json.dumps({"model": OLLAMA_MODEL, "prompt": "hi",
                               "stream": False, "options": {"num_predict": 1}}).encode()
        req = urllib.request.Request(url, data=payload,
                                      headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=60):
            return True
    except Exception:
        return False
