"""Start the project-local Instruct model on the configured loopback endpoint."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from insight_agent.config import Settings


ROOT = Path(__file__).resolve().parent.parent
MODEL_FOLDERS = {
    "qwen2.5-coder-3b-instruct-q4_k_m": "qwen2.5-coder-3b-instruct",
    "qwen2.5-coder-7b-instruct-q4_k_m": "qwen2.5-coder-7b-instruct",
}
SERVER = ROOT / "models/runtime/llama-b12602-vulkan/llama-server.exe"
RUNTIME_PROFILE = "llama-b12602-vulkan-ctx8192-cache256-slots1"


def main() -> None:
    settings = Settings(_env_file=ROOT / ".env")
    endpoint = urlsplit(str(settings.llm_base_url or ""))
    if (endpoint.scheme, endpoint.hostname, endpoint.path.rstrip("/")) != ("http", "127.0.0.1", "/v1") or (
        endpoint.port is None or endpoint.username is not None or endpoint.query or endpoint.fragment
        or not settings.llm_model or settings.llm_api_key is None
    ):
        raise SystemExit("Configure a port on http://127.0.0.1:<port>/v1, a model ID and a local API key in .env.")

    folder = MODEL_FOLDERS.get(settings.llm_model)
    if folder is None:
        raise SystemExit("The configured model ID has no project-local GGUF mapping.")
    model_dir = ROOT / "models" / folder
    weights = model_dir / f"{settings.llm_model}.gguf"
    if not weights.is_file() or not SERVER.is_file():
        raise SystemExit("The project-local GGUF or llama.cpp server is missing under models/.")
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if weights.name != manifest["filename"] or digest != manifest["sha256"] or weights.stat().st_size != manifest["bytes"]:
        raise SystemExit("The project-local GGUF does not match its publisher metadata.")

    environment = os.environ.copy()
    environment["LLAMA_API_KEY"] = settings.llm_api_key.get_secret_value()
    command = [str(SERVER), "-m", str(weights), "--host", "127.0.0.1", "--port", str(endpoint.port),
               "--alias", settings.llm_model, "--ctx-size", "8192", "--parallel", "1", "--n-gpu-layers", "99",
               "--cache-ram", "256", "--no-cache-idle-slots", "--reasoning", "off", "--no-webui",
               "--no-webui-mcp-proxy", "--verbosity", "1"]
    print(f"Starting {settings.llm_model} with {RUNTIME_PROFILE} (model SHA-256 {digest}).", flush=True)
    with subprocess.Popen(command, env=environment, cwd=ROOT) as server:
        try:
            raise SystemExit(server.wait())
        except KeyboardInterrupt:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            raise SystemExit(130) from None


if __name__ == "__main__":
    main()
