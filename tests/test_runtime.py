from __future__ import annotations

import logging
import sys

from serve.config import Config
from serve.config import _big_dir
from serve.runtime import RuntimeManager, version_matches
from serve.util import exception_summary

CRASH = """\
engine exited with code 1
Traceback (most recent call last):
  File "/usr/local/lib/python3.13/dist-packages/vllm/entrypoints/cli/main.py", line 43, in main
    import vllm.entrypoints.cli.benchmark.main
  File "/usr/local/lib/python3.13/dist-packages/vllm/config/model.py", line 21, in <module>
    from vllm.config.multimodal import (
ImportError: cannot import name 'MMTensorIPC' from 'vllm.config.multimodal'
"""


def test_exception_summary_keeps_the_cause() -> None:
    assert exception_summary(CRASH) == (
        "ImportError: cannot import name 'MMTensorIPC' from 'vllm.config.multimodal'"
    )


def test_exception_summary_handles_plain_errors() -> None:
    assert exception_summary("engine exited with code 1\n") == "engine exited with code 1"


def test_exception_summary_keeps_one_line_messages() -> None:
    message = "this model needs 21.0 GiB but only 3.0 GiB is free."
    assert exception_summary(message) == message


def test_reinstall_adds_reinstall_flag(cfg) -> None:
    runtime = RuntimeManager(cfg, logging.getLogger("test"))
    plain = runtime._commands("vllm")
    forced = runtime._commands("vllm", reinstall=True)
    assert len(plain) == 1
    assert "--reinstall" not in plain[0]
    assert f"vllm=={cfg.vllm_version}" in plain[0]

    # A reinstall first removes the old files, then installs with --reinstall.
    assert forced[0][:5] == [sys.executable, "-m", "pip", "uninstall", "-y"]
    assert "vllm" in forced[0]
    assert "--reinstall" in forced[-1]
    assert f"vllm=={cfg.vllm_version}" in forced[-1]


def test_nightly_channel_installs_from_the_wheel_index(cfg) -> None:
    runtime = RuntimeManager(cfg, logging.getLogger("test"))
    argv = runtime._commands("vllm", version="nightly")[0]
    assert "vllm" in argv
    assert f"vllm=={cfg.vllm_version}" not in argv
    assert "--extra-index-url" in argv
    assert argv[argv.index("--extra-index-url") + 1] == cfg.vllm_nightly_index


def test_nightly_accepts_dev_wheels_but_not_a_release() -> None:
    assert version_matches("nightly", "0.35.0.dev123") is True
    assert version_matches("nightly", "0.32.0") is False
    assert version_matches("0.32.0", "0.32.0") is True


def test_git_pin_installs_the_source_url(cfg) -> None:
    runtime = RuntimeManager(cfg, logging.getLogger("test"))
    pin = "git+https://github.com/Igidn/vllm.git@3251c8bfe8964c9708b3b046d0e9c167f3e28a4e"
    argv = runtime._commands("vllm", version=pin)[0]

    assert pin in argv
    assert not any(arg.startswith("vllm==") for arg in argv)


def test_git_pin_reuses_the_precompiled_extensions(cfg) -> None:
    runtime = RuntimeManager(cfg, logging.getLogger("test"))
    pin = "git+https://github.com/Igidn/vllm.git@3251c8bfe8964c9708b3b046d0e9c167f3e28a4e"

    assert runtime._build_env(pin) == {
        "VLLM_USE_PRECOMPILED": "1",
        "VLLM_PRECOMPILED_WHEEL_COMMIT": cfg.vllm_precompiled_commit,
        "VLLM_PRECOMPILED_WHEEL_VARIANT": cfg.vllm_precompiled_variant,
    }
    # A released version builds nothing and needs no overrides.
    assert runtime._build_env("0.32.0") == {}
    assert runtime._build_env("nightly") == {}
    assert runtime._build_env(None) == {}


def test_git_pin_matches_only_the_wheel_built_from_that_commit() -> None:
    have = "0.1.dev1+g3251c8bfe"
    assert version_matches(
        "git+https://github.com/Igidn/vllm.git@3251c8bfe8964c9708b3b046d0e9c167f3e28a4e",
        have,
    ) is True
    assert version_matches(
        "git+https://github.com/Igidn/vllm.git@deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
        have,
    ) is False
    # A branch is not a commit, so it can never prove which code is installed.
    assert version_matches("git+https://github.com/Igidn/vllm.git@main", have) is False
    assert version_matches("git+https://github.com/Igidn/vllm.git@main", None) is False


def test_models_dir_can_move_off_the_working_disk(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SERVE_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("SERVE_PI_TUNNEL", "0")
    monkeypatch.setenv("SERVE_MODELS_DIR", str(tmp_path / "scratch" / "models"))

    cfg = Config.from_env()

    assert cfg.models_dir == tmp_path / "scratch" / "models"
    # The small state stays where the kernel writes it.
    assert cfg.state_dir == tmp_path / "serve-state"


def test_big_downloads_use_the_scratch_disk(monkeypatch, tmp_path) -> None:
    root = tmp_path / "work"
    root.mkdir()
    scratch = tmp_path / "scratch"
    monkeypatch.setattr("serve.config._SCRATCH", scratch)

    assert _big_dir(root, root / "serve-state") == scratch
    assert scratch.is_dir()


def test_big_downloads_fall_back_without_a_scratch_disk(monkeypatch, tmp_path) -> None:
    root = tmp_path / "work"
    root.mkdir()
    # A path under a regular file cannot be created, which is what a missing
    # and unmountable /kaggle/tmp looks like.
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    monkeypatch.setattr("serve.config._SCRATCH", blocker / "tmp")

    assert _big_dir(root, root / "serve-state") == root / "serve-state"
