from __future__ import annotations

import asyncio
import importlib.metadata
import os
import re
import shutil
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from . import llamacpp
from .catalog import vllm_executable
from .config import Config
from .util import human_bytes, one_line

PACKAGE_FOR_ENGINE = {
    "vllm": ("vllm",),
    "vllm-omni": ("vllm", "vllm-omni"),
    # llama.cpp is a downloaded binary, not a pip package, so it has no
    # distribution version to look up.
    "llamacpp": (),
}

# Import the modules the `vllm serve` CLI touches before it reads any config.
# A version number on disk is not proof that the tree is importable: a stale
# module left by an earlier install (or a dependency downgraded by another
# package) only shows up here.
IMPORT_PROBE = (
    "import vllm, vllm.config.model, vllm.engine.arg_utils, "
    "vllm.entrypoints.serve.utils.api_utils; "
    "print('import ok', vllm.__version__)"
)


def installed_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _normalize_dist(name: str) -> str:
    """PEP 503 name normalisation, so ``vllm-omni`` == ``vllm_omni``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _dist_name_version(metadata: Path) -> tuple[str, str] | None:
    """Read ``Name``/``Version`` from a ``*.dist-info/METADATA`` file.

    Parsing the file rather than the directory name is unambiguous: both the
    name and the version may contain dots and dashes (``vllm`` at
    ``0.1.dev1+g771e541d``), so the ``.dist-info`` suffix cannot be split
    reliably.
    """
    name = version = None
    try:
        with metadata.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("Name:"):
                    name = line.split(":", 1)[1].strip()
                elif line.startswith("Version:"):
                    version = line.split(":", 1)[1].strip()
                elif not line.strip():  # headers end at the first blank line
                    break
    except OSError:
        return None
    return (name, version) if name and version else None


def installed_in(site_dirs: list[Path], package: str) -> str | None:
    """Version of ``package`` inside the given ``site-packages`` directories.

    The engine may run under a different interpreter than serve itself (a
    persistent venv on Kaggle), so the running process's metadata cannot see
    it; read the venv's installed distributions off disk instead.
    """
    want = _normalize_dist(package)
    for site in site_dirs:
        try:
            dist_infos = list(site.glob("*.dist-info"))
        except OSError:
            continue
        for dist_info in dist_infos:
            found = _dist_name_version(dist_info / "METADATA")
            if found and _normalize_dist(found[0]) == want:
                return found[1]
    return None


def version_matches(want: str, have: str | None) -> bool:
    """A channel is satisfied by a wheel built from it, not a literal string.

    ``nightly`` takes any dev wheel. A ``git+`` pin takes the wheel built from
    that commit, which setuptools_scm records as ``+g<sha>`` in the local
    version segment.
    """
    if have is None:
        return False
    if want.startswith("git+"):
        ref = want.rsplit("@", 1)[1] if "@" in want else ""
        return bool(ref) and f"+g{ref[:7]}" in have
    if want == "nightly":
        return "dev" in have or have.startswith("0.35")
    return have == want


@dataclass
class RuntimeState:
    engine: str
    installed: bool
    version: str | None
    installing: bool = False
    error: str | None = None


class RuntimeManager:
    """Installs vLLM / vLLM-Omni into the running Python environment.

    Installation is deliberately a first-class, visible action instead of
    something the kernel launcher does silently: on Kaggle it takes several
    minutes and several GB, and the node should still log progress while it
    runs.
    """

    def __init__(self, cfg: Config, log):
        self.cfg = cfg
        self.log = log
        self._tasks: dict[str, asyncio.Task] = {}
        self._errors: dict[str, str] = {}
        self._lines: deque[str] = deque(maxlen=300)
        self._verified: dict[str, str] = {}
        self.log_path = cfg.logs_dir / "install.log"

    # -- status ------------------------------------------------------------

    def status(self, engine: str, version: str | None = None) -> RuntimeState:
        task = self._tasks.get(engine)
        installing = bool(task and not task.done())
        if engine == "llamacpp":
            found = llamacpp.binary(self.cfg)
            return RuntimeState(
                engine=engine,
                installed=bool(found),
                version=self.cfg.llamacpp_build if found else None,
                installing=installing,
                error=self._errors.get(engine),
            )
        packages = PACKAGE_FOR_ENGINE.get(engine, ())
        versions = {p: self._installed(p) for p in packages}
        installed = all(versions.values()) if versions else False
        return RuntimeState(
            engine=engine,
            installed=installed,
            version=versions.get("vllm-omni") or versions.get("vllm"),
            installing=installing,
            error=self._errors.get(engine),
        )

    def all_status(self) -> list[dict]:
        return [self.status(engine).__dict__ for engine in PACKAGE_FOR_ENGINE]

    def lines(self, limit: int = 60) -> list[str]:
        return list(self._lines)[-limit:]

    # -- install -----------------------------------------------------------

    def _installed(self, package: str) -> str | None:
        """Version of ``package`` in the environment the engine will use.

        With a persistent venv the engine runs from the venv, so only the
        venv's packages count; the image's own vLLM is irrelevant. Without a
        venv the running interpreter is the runtime.
        """
        if self.cfg.venv_dir is None:
            return installed_version(package)
        return installed_in(self.cfg.runtime_site_packages, package)

    async def ensure(self, engine: str, version: str | None = None) -> None:
        if self.status(engine, version).installed:
            return
        await self._ensure_install(engine, version=version)

    async def _ensure_install(
        self, engine: str, reinstall: bool = False, version: str | None = None
    ) -> None:
        task = self._tasks.get(engine)
        if task and not task.done():
            await asyncio.gather(task, return_exceptions=True)
            if not reinstall:
                return
        task = asyncio.create_task(
            self._install(engine, reinstall=reinstall, version=version)
        )
        self._tasks[engine] = task
        await task

    async def prepare(self, engine: str, version: str | None = None) -> None:
        """Make sure the engine is installed *and* can actually start.

        Kaggle images ship their own vLLM, and a half-overwritten install still
        reports the new version number while some modules are old. Both cases
        end as ``engine exited with code 1`` inside ``import vllm``, so check
        the import here where we can reinstall instead of guessing. For
        llama.cpp the equivalent failure is a binary that cannot see CUDA.
        """
        if engine == "llamacpp":
            if llamacpp.binary(self.cfg) is None:
                self._emit(f"llama.cpp {self.cfg.llamacpp_build} is missing; installing")
                await self._ensure_install(engine, version=version)
            if self._verified.get(engine) == self.cfg.llamacpp_build:
                return
            ok, output = await llamacpp.verify(self.cfg)
            if not ok:
                for line in output.splitlines()[:20]:
                    self._emit(f"  {line}")
                self._emit("llama.cpp cannot see the GPU; fetching the CUDA runtime it needs")
                await self._ensure_install(engine, reinstall=True, version=version)
                ok, output = await llamacpp.verify(self.cfg)
                if not ok:
                    for line in output.splitlines()[:20]:
                        self._emit(f"  {line}")
                    raise RuntimeError(
                        f"llama.cpp {self.cfg.llamacpp_build} is installed but CUDA is not "
                        f"available: {output}"
                    )
            self._verified[engine] = self.cfg.llamacpp_build
            self._emit(f"llama.cpp check passed: {' '.join(output.split())}")
            return

        default = self.cfg.omni_version if engine == "vllm-omni" else self.cfg.vllm_version
        want = version or default
        have = self._installed("vllm")
        if not version_matches(want, have):
            self._emit(f"vllm {have or 'is missing'}, want {want}; reinstalling")
            await self._ensure_install(engine, reinstall=True, version=version)
        elif self._verified.get(engine) == want:
            return

        ok, output = await self.verify()
        if not ok:
            self._emit("the vllm install cannot be imported; reinstalling cleanly")
            await self._ensure_install(engine, reinstall=True, version=version)
            ok, output = await self.verify()
            if not ok:
                raise RuntimeError(
                    f"vllm {self._installed('vllm')} is installed but cannot be imported:\n"
                    + output
                )
        self._verified[engine] = self._installed("vllm") or want

    async def verify(self) -> tuple[bool, str]:
        """Run the engine CLI's import stack in a throwaway process.

        The ``vllm`` console script imports every subcommand before it looks at
        arguments, so ``serve --help`` reproduces exactly what the engine does
        at startup, using the same interpreter the engine will use.
        """
        executable = vllm_executable(self.cfg.runtime_python)
        argv = (
            [executable, "serve", "--help"]
            if executable
            else [self.cfg.runtime_python, "-c", IMPORT_PROBE]
        )
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=dict(os.environ),
        )
        assert proc.stdout is not None
        try:
            raw = await asyncio.wait_for(proc.stdout.read(), timeout=600)
            code = await asyncio.wait_for(proc.wait(), timeout=60)
        except asyncio.TimeoutError:
            proc.kill()
            return False, "the vllm CLI did not answer within 600s"
        text = raw.decode("utf-8", errors="replace").strip()
        if code == 0:
            self._emit("import check passed")
            return True, text
        for line in text.splitlines()[-25:]:
            self._emit(line)
        self._emit(f"import check failed with exit code {code}")
        return False, text

    def start(self, engine: str) -> None:
        """Kick off an install without waiting for it."""
        if self.status(engine).installed:
            return
        task = self._tasks.get(engine)
        if task and not task.done():
            return
        self._tasks[engine] = asyncio.create_task(self._install(engine))

    async def _install(
        self, engine: str, reinstall: bool = False, version: str | None = None
    ) -> None:
        self._errors.pop(engine, None)
        self._emit(f"preparing {engine}")
        try:
            await self._check_space(engine)
            if engine == "llamacpp":
                # install() fetches only what is missing, so a retry after a
                # failed CUDA check downloads the bundled runtime instead of
                # the 17 GB model or the binary again.
                found = await llamacpp.install(self.cfg, self._emit, force_cudart=reinstall)
                self._emit(f"llama.cpp {self.cfg.llamacpp_build} is ready at {found}")
                return
            await self._ensure_uv()
            await self._ensure_venv()
            steps = self._commands(engine, reinstall=reinstall, version=version)
            extra = self._build_env(version)
            for argv in steps:
                self._emit("$ " + " ".join(argv))
                await self._run(argv, extra)
            state = self.status(engine)
            if not state.installed:
                raise RuntimeError(
                    f"{engine} finished installing but the package is still missing"
                )
            self._emit(f"{engine} is ready ({state.version})")
        except Exception as exc:  # surfaced in the install log
            message = one_line(str(exc), 500)
            self._errors[engine] = message
            self._emit(f"install failed: {message}")
            self.log.warning("runtime install failed for %s: %s", engine, exc)
            raise

    def _commands(
        self, engine: str, reinstall: bool = False, version: str | None = None
    ) -> list[list[str]]:
        python = self.cfg.runtime_python
        uv = shutil.which("uv") or str(Path(sys.executable).with_name("uv"))
        steps: list[list[str]] = []
        if reinstall:
            # Remove the old files first. `uv pip install --reinstall` only
            # replaces what its own RECORD knows about, and Kaggle images ship
            # vLLM installed by pip, so a plain reinstall can leave modules
            # from the image behind and keep the import broken.
            packages = ["vllm"] if engine == "vllm" else ["vllm", "vllm-omni"]
            if self.cfg.venv_dir is not None:
                # A uv-created venv has no pip; uninstall through uv all the
                # same, pointed at the venv's interpreter.
                steps.append([uv, "pip", "uninstall", "--python", python, *packages])
            else:
                steps.append([python, "-m", "pip", "uninstall", "-y", *packages])
        default = self.cfg.omni_version if engine == "vllm-omni" else self.cfg.vllm_version
        want = version or default
        git = want.startswith("git+")
        nightly = want == "nightly"
        install = [
            uv,
            "pip",
            "install",
            "--python",
            python,
            "--no-cache",
            "--torch-backend=auto",
            *(["--reinstall"] if reinstall else []),
            # A fork pin is a git URL; everything else is a version.
            want if git else ("vllm" if nightly else f"vllm=={want}"),
        ]
        if nightly:
            # Inkling 2 Mini support is newer than the last released wheel.
            install += ["--extra-index-url", self.cfg.vllm_nightly_index]
        if engine != "vllm":
            install.append(f"vllm-omni=={self.cfg.omni_version}")
        steps.append(install)
        return steps

    async def _ensure_uv(self) -> None:
        if shutil.which("uv"):
            return
        self._emit("installing uv (used for the vLLM install)")
        await self._run(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--quiet", "uv"]
        )
        if not shutil.which("uv"):
            local = Path(sys.executable).with_name("uv")
            if not local.is_file():
                raise RuntimeError("uv was installed but is not on PATH")

    async def _ensure_venv(self) -> None:
        """Create the persistent engine venv on first use.

        The venv lives on Kaggle's working disk so the "persistence" setting
        keeps the multi-GB engine install between sessions; later runs find
        ``bin/python`` already there and skip straight to the version check.

        ``--system-site-packages`` lets the venv inherit the image's heavy
        packages (torch and friends) instead of re-downloading them, so a
        first run — or any run with persistence off, where the venv is wiped
        each session — costs about what the old system-python install did.
        Only the fork and anything the image lacks land in the venv, and that
        is exactly what persists.
        """
        venv = self.cfg.venv_dir
        if venv is None:
            return
        if (venv / "bin" / "python").is_file():
            return
        await self._ensure_uv()
        uv = shutil.which("uv") or str(Path(sys.executable).with_name("uv"))
        self._emit(f"creating the engine venv at {venv}")
        # Seed the venv from the interpreter running serve, so it matches the
        # image (CUDA, glibc) the node actually has.
        await self._run(
            [uv, "venv", str(venv), "--python", sys.executable, "--system-site-packages"]
        )
        self._emit(f"venv ready at {venv}")

    async def _check_space(self, engine: str) -> None:
        need = {"vllm": 12, "vllm-omni": 17, "llamacpp": 2}[engine]
        free = shutil.disk_usage(self.cfg.state_dir).free
        if free < need * 1024**3:
            raise RuntimeError(
                f"{engine} needs roughly {need} GB during install, only "
                f"{human_bytes(free)} is free. Delete cached models or use a bigger working disk."
            )

    def _build_env(self, version: str | None) -> dict[str, str]:
        """Extra environment for an install step.

        A fork pin is a git URL, so the wheel is built from source; reuse the
        published precompiled extensions instead of compiling vLLM's CUDA
        kernels on the node.
        """
        if not version or not version.startswith("git+"):
            return {}
        return {
            "VLLM_USE_PRECOMPILED": "1",
            "VLLM_PRECOMPILED_WHEEL_COMMIT": self.cfg.vllm_precompiled_commit,
            "VLLM_PRECOMPILED_WHEEL_VARIANT": self.cfg.vllm_precompiled_variant,
        }

    async def _run(self, argv: list[str], env: dict[str, str] | None = None) -> None:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, **(env or {})},
        )
        assert proc.stdout is not None
        async for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                self._emit(line)
        code = await proc.wait()
        if code != 0:
            raise RuntimeError(f"command failed with exit code {code}")

    def _emit(self, line: str) -> None:
        for chunk in line.splitlines():
            self._lines.append(chunk)
        try:
            with self.log_path.open("a") as handle:
                handle.write(line + "\n")
        except OSError:
            pass
        self.log.info("runtime: %s", line)
