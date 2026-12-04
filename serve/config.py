from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


def _str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return default if raw is None or raw.strip() == "" else raw.strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_str(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_str(name, str(default)))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_root() -> Path:
    override = os.environ.get("SERVE_WORK_DIR")
    if override:
        return Path(override).expanduser().resolve()
    kaggle = Path("/kaggle/working")
    if kaggle.is_dir():
        return kaggle
    return (Path.cwd() / ".serve").resolve()


# Kaggle's scratch disk. It is not part of every image, so it is created on
# demand and only used when it is actually roomier than the working disk.
_SCRATCH = Path("/kaggle/tmp")


def _big_dir(root: Path, state: Path) -> Path:
    """Where weights and the Hugging Face cache go.

    Kaggle caps the working disk at 20 GB, which a 20 GB checkpoint cannot
    share with the install and the logs. The scratch disk is the node's own
    storage and is usually far larger; fall back to the state dir when it is
    missing or no roomier.
    """
    try:
        _SCRATCH.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(_SCRATCH).free
    except OSError:
        return state
    return _SCRATCH if free >= shutil.disk_usage(root).free else state


@dataclass(frozen=True)
class Config:
    """Everything the two halves of serve need to know about their host.

    On Kaggle the root is ``/kaggle/working``. On the Raspberry Pi it is a
    local ``.serve`` directory. Models, logs and the opentunnel identity all
    live under ``<root>/serve-state``.
    """

    root: Path
    state_dir: Path
    models_dir: Path
    logs_dir: Path
    hf_home: Path
    # Persistent virtualenv that holds the engine (vLLM) and its packages.
    # On Kaggle it lives on the working disk, so the "persistence" setting
    # keeps the multi-GB install between sessions and the ~4 min reinstall is
    # skipped. ``None`` uses the running interpreter (the Pi, the test suite).
    venv_dir: Path | None
    engine_port: int
    idle_timeout: float
    vllm_version: str
    omni_version: str
    llamacpp_build: str
    llamacpp_cuda: str
    # A git URL with an optional ``@ref`` (commit, tag or branch). When set it
    # overrides the preset's ``engine_version`` and installs vLLM from source,
    # which is how a fork pin reaches the T4s.
    vllm_source: str | None
    # The published wheel whose compiled extensions a git pin reuses, and the
    # CUDA variant to fetch. Building vLLM's kernels on a Kaggle node takes
    # hours, so a fork install sets VLLM_USE_PRECOMPILED and takes the .so
    # files from this wheel.
    vllm_precompiled_commit: str
    vllm_precompiled_variant: str
    # Where a ``nightly`` engine_version fetches its wheels.
    vllm_nightly_index: str
    hf_token: str | None
    allow_exit: bool
    max_model_len_cap: int
    stage_models: bool

    # The model the Kaggle node installs and serves without a dashboard.
    model_key: str
    # The Pi's persistent opentunnel WebSocket URL (wss://.../kaggle).
    relay_url: str
    # Optional shared secret for the public WebSocket endpoint. This is not
    # the harness API key; the harness talks to the Pi over the LAN only.
    relay_token: str | None

    # Pi-side listeners: HTTP for the local harness, WebSocket for Kaggle.
    pi_http_host: str
    pi_http_port: int
    pi_ws_host: str
    pi_ws_port: int
    pi_ws_path: str
    pi_tunnel: bool
    pi_tunnel_name: str
    pi_tunnel_url_file: Path

    @classmethod
    def from_env(cls) -> "Config":
        root = _default_root()
        state = root / "serve-state"
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or None
        on_kaggle = Path("/kaggle/working").is_dir()
        # Kaggle's working disk is capped at 20 GB, which a 20 GB checkpoint
        # cannot share with the install and the logs. /kaggle/tmp is much
        # larger (it is the node's scratch disk) and is where the big
        # downloads belong; only the small state stays in the working dir.
        big = _big_dir(root, state)
        # The engine install is the one thing worth persisting: it is several
        # GB and takes minutes, and the working disk is the only part of a
        # Kaggle run the "persistence" setting keeps. An explicit
        # SERVE_VENV_DIR overrides the default; setting it to a sentinel such
        # as "none"/"off"/"system" opts out entirely and installs into the
        # running interpreter, exactly as before. Elsewhere there is no venv.
        venv_override = _str("SERVE_VENV_DIR", "")
        if venv_override.lower() in {"none", "off", "system", "0", "false"}:
            venv_dir: Path | None = None
        elif venv_override:
            venv_dir = Path(venv_override).expanduser()
        elif on_kaggle:
            venv_dir = state / "venv"
        else:
            venv_dir = None
        return cls(
            root=root,
            state_dir=state,
            models_dir=Path(
                _str("SERVE_MODELS_DIR", str(big / "serve-models"))
            ).expanduser(),
            logs_dir=state / "logs",
            hf_home=Path(
                _str("HF_HOME", str(big / "serve-hf"))
            ).expanduser(),
            venv_dir=venv_dir,
            engine_port=_int("SERVE_ENGINE_PORT", 8001),
            idle_timeout=_float("SERVE_IDLE_TIMEOUT", 600.0),
            vllm_version=_str("SERVE_VLLM_VERSION", "0.32.0"),
            omni_version=_str("SERVE_OMNI_VERSION", "0.32.0"),
            llamacpp_build=_str("SERVE_LLAMACPP_BUILD", "b12973"),
            llamacpp_cuda=_str("SERVE_LLAMACPP_CUDA", "cuda-12.8"),
            vllm_source=_str("SERVE_VLLM_SOURCE", "") or None,
            vllm_precompiled_commit=_str(
                "SERVE_VLLM_PRECOMPILED_COMMIT",
                "8c97cff059fc0d142cbc4acef9fbba62c0e08aed",
            ),
            vllm_precompiled_variant=_str(
                "SERVE_VLLM_PRECOMPILED_VARIANT", "cu132"
            ),
            vllm_nightly_index=_str(
                "SERVE_VLLM_NIGHTLY_INDEX", "https://wheels.vllm.ai/nightly"
            ),
            hf_token=hf_token,
            allow_exit=_bool("SERVE_ALLOW_EXIT", on_kaggle),
            max_model_len_cap=_int("SERVE_MAX_MODEL_LEN", 32768),
            stage_models=_bool("SERVE_STAGE_MODELS", True),
            model_key=_str("SERVE_MODEL", "inkling-2-mini-vllm"),
            relay_url=_str("SERVE_RELAY_URL", "ws://127.0.0.1:8787/kaggle"),
            relay_token=os.environ.get("SERVE_RELAY_TOKEN") or None,
            pi_http_host=_str("SERVE_PI_HTTP_HOST", "0.0.0.0"),
            pi_http_port=_int("SERVE_PI_HTTP_PORT", 8080),
            pi_ws_host=_str("SERVE_PI_WS_HOST", "0.0.0.0"),
            pi_ws_port=_int("SERVE_PI_WS_PORT", 8787),
            pi_ws_path=_str("SERVE_PI_WS_PATH", "/kaggle"),
            pi_tunnel=_bool("SERVE_PI_TUNNEL", True),
            pi_tunnel_name=_str("SERVE_PI_TUNNEL_NAME", "serve-relay"),
            pi_tunnel_url_file=Path(
                _str("SERVE_PI_TUNNEL_URL_FILE", str(state / "pi-tunnel-url.txt"))
            ).expanduser(),
        )

    # -- derived paths -----------------------------------------------------

    @property
    def runtime_python(self) -> str:
        """The interpreter the engine runs under and that has vLLM installed.

        With a persistent venv this is ``<venv>/bin/python``; otherwise it is
        the interpreter running serve itself.
        """
        if self.venv_dir is not None:
            return str(self.venv_dir / "bin" / "python")
        return sys.executable

    @property
    def runtime_site_packages(self) -> list[Path]:
        """The venv's ``site-packages`` directories, or empty without a venv."""
        if self.venv_dir is None:
            return []
        try:
            return sorted(self.venv_dir.glob("lib/python*/site-packages"))
        except OSError:
            return []

    @property
    def custom_models_file(self) -> Path:
        return self.state_dir / "custom-models.json"

    @property
    def opentunnel_dir(self) -> Path:
        return self.state_dir / "opentunnel"

    @property
    def opentunnel_data(self) -> Path:
        return self.opentunnel_dir / "data"

    @property
    def opentunnel_config(self) -> Path:
        return self.opentunnel_dir / "config"

    @property
    def opentunnel_state(self) -> Path:
        return self.opentunnel_dir / "state"

    @property
    def opentunnel_runtime(self) -> Path:
        return self.opentunnel_dir / "runtime"

    def ensure(self) -> "Config":
        for path in (
            self.state_dir,
            self.models_dir,
            self.logs_dir,
            self.hf_home,
            self.opentunnel_data,
            self.opentunnel_config,
            self.opentunnel_state,
            self.opentunnel_runtime,
        ):
            path.mkdir(parents=True, exist_ok=True)
        # opentunnel refuses a runtime directory that is not private.
        try:
            self.opentunnel_runtime.chmod(0o700)
        except OSError:
            pass
        return self

    def opentunnel_env(self) -> dict[str, str]:
        env = dict(os.environ)
        # Only Linux gets private XDG dirs. macOS starts the daemon through
        # launchd, whose plist carries just OPENTUNNEL_DAEMON, so a CLI that
        # points at project-local state leaves the daemon looking for the
        # tunnel identity in the default location; it exits EX_CONFIG before
        # it can write a log. Sharing the default dirs keeps both halves in
        # the same place.
        if sys.platform != "darwin":
            env.update(
                {
                    "XDG_DATA_HOME": str(self.opentunnel_data),
                    "XDG_CONFIG_HOME": str(self.opentunnel_config),
                    "XDG_STATE_HOME": str(self.opentunnel_state),
                    "XDG_RUNTIME_DIR": str(self.opentunnel_runtime),
                }
            )
        env["PATH"] = os.pathsep.join(
            [str(Path.home() / ".local" / "bin"), env.get("PATH", "")]
        )
        return env
