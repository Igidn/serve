from __future__ import annotations

import pytest

from serve.catalog import PRESETS, Catalog, ModelSpec, build_argv


def test_every_preset_is_valid() -> None:
    for spec in PRESETS:
        spec.validate()


def test_vllm_inkling_preset_pins_the_fork_and_drops_speculation(monkeypatch) -> None:
    monkeypatch.setattr("serve.catalog.shutil.which", lambda name: "/usr/local/bin/vllm")
    spec = next(s for s in PRESETS if s.key == "inkling-2-mini-vllm")
    argv = build_argv(spec, "thinkingmachines/Inkling-2-Mini", 8001)
    joined = " ".join(argv)

    # A fork pin, not a channel: the runtime installs it with git+ and will
    # not accept a wheel from any other commit.
    assert spec.engine_version.startswith("git+https://github.com/Igidn/vllm.git@")
    assert len(spec.engine_version.rsplit("@", 1)[1]) == 40
    assert "--enable-expert-parallel" in argv
    assert "--tensor-parallel-size 2" in joined
    assert "--reasoning-parser inkling" in joined
    assert "--tool-call-parser inkling" in joined
    # Throughput config: graphs on, DSpark off.
    assert "--enforce-eager" not in argv
    assert "--speculative-config" not in argv
    assert spec.max_model_len == 102400

    # The pi LoRA is wired on when its adapter has been downloaded, selected by
    # name; without a local adapter the base serves unchanged.
    assert "--enable-lora" not in argv
    lora_argv = build_argv(
        spec, "thinkingmachines/Inkling-2-Mini", 8001, lora="/models/lora"
    )
    assert "--enable-lora" in lora_argv
    assert lora_argv[lora_argv.index("--max-lora-rank") + 1] == "32"
    assert lora_argv[lora_argv.index("--lora-modules") + 1] == "inkling-pi=/models/lora"
    assert spec.lora_name == "inkling-pi"


def test_chat_command_carries_t4_settings(monkeypatch) -> None:
    monkeypatch.setattr("serve.catalog.shutil.which", lambda name: "/usr/local/bin/vllm")
    spec = next(s for s in PRESETS if s.key == "qwen3.8-27b-gptq")
    argv = build_argv(spec, "some/path", 8001, python="/usr/bin/python3")
    joined = " ".join(argv)

    assert argv[:3] == ["/usr/local/bin/vllm", "serve", "some/path"]
    assert "--tensor-parallel-size 2" in joined
    assert "--dtype float16" in joined
    assert "--max-model-len 16384" in joined
    assert "--served-model-name qwen3.8-27b-gptq" in joined
    assert "--enforce-eager" in argv
    assert "--omni" not in argv
    assert "--enable-auto-tool-choice" in argv
    assert argv[argv.index("--tool-call-parser") + 1] == "qwen3_xml"
    assert argv[argv.index("--reasoning-parser") + 1] == "qwen3"
    # Thinking is on by default; a request can opt out per call.
    assert "--default-chat-template-kwargs" not in argv


def test_image_command_uses_omni_without_served_name(monkeypatch) -> None:
    monkeypatch.setattr("serve.catalog.shutil.which", lambda name: "/usr/local/bin/vllm")
    spec = next(s for s in PRESETS if s.key == "sdxl-base")
    argv = build_argv(spec, "stabilityai/stable-diffusion-xl-base-1.0", 8001)
    joined = " ".join(argv)

    assert "--omni" in argv
    assert "--served-model-name" not in joined
    assert "--max-model-len" not in joined


def test_unknown_engine_is_rejected() -> None:
    with pytest.raises(ValueError):
        ModelSpec(
            key="thing",
            label="Thing",
            repo="owner/thing",
            kind="chat",
            engine="ollama",
        ).validate()


def test_llamacpp_command_uses_the_gguf_and_jinja(tmp_path) -> None:
    state = tmp_path / "serve-state"
    binary = state / "runtime" / "llamacpp" / "b12318" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)

    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "Qwen3.8-27B-Uncensored-IQ3_M.gguf").write_bytes(b"x" * 64)
    (weights / "mmproj-Qwen3.8-27B-Uncensored-f16.gguf").write_bytes(b"x" * 8)
    draft = weights / "draft"
    draft.mkdir()
    (draft / "Qwen3.8-27B-DFlash2-Q4_K_M.gguf").write_bytes(b"y" * 16)

    spec = next(s for s in PRESETS if s.key == "qwen3.8-27b-gguf")
    argv = build_argv(spec, str(weights), 8001, state_dir=state)

    assert argv[0] == str(binary)
    assert argv[argv.index("--model") + 1] == str(
        weights / "Qwen3.8-27B-Uncensored-IQ3_M.gguf"
    )
    assert argv[argv.index("--mmproj") + 1] == str(
        weights / "mmproj-Qwen3.8-27B-Uncensored-f16.gguf"
    )
    # The drafter lives in its own subdirectory and must never be mistaken for
    # the target weights.
    assert argv[argv.index("--model-draft") + 1] == str(
        draft / "Qwen3.8-27B-DFlash2-Q4_K_M.gguf"
    )
    assert argv[argv.index("--spec-type") + 1] == "draft-dflash"
    assert argv[argv.index("--spec-draft-n-max") + 1] == "4"
    # The target samples at temp > 0, so the drafter samples too and the
    # target verifies by rejection instead of only matching an argmax.
    assert argv[argv.index("--spec-draft-sampling") + 1] == "probabilistic"
    assert argv[argv.index("--spec-draft-ngl") + 1] == "999"
    assert argv[argv.index("--ctx-size") + 1] == "131072"
    assert argv[argv.index("--split-mode") + 1] == "layer"
    assert argv[argv.index("--tensor-split") + 1] == "1,1"
    assert argv[argv.index("--alias") + 1] == "qwen3.8-27b-gguf"
    assert argv[argv.index("--reasoning") + 1] == "on"
    assert argv[argv.index("--reasoning-format") + 1] == "deepseek"
    # Quantised K has no flash-attention kernel for Turing and is dequantised
    # on every call, so both sides stay f16.
    assert argv[argv.index("--cache-type-k") + 1] == "f16"
    assert "--jinja" in argv
    assert "--served-model-name" not in argv


def test_flint_preset_is_a_text_only_3bit_llamacpp(tmp_path) -> None:
    state = tmp_path / "serve-state"
    binary = state / "runtime" / "llamacpp" / "b12318" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)

    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "flint-UD-Q3_K_XL.gguf").write_bytes(b"x" * 64)

    spec = next(s for s in PRESETS if s.key == "flint-40b-gguf")
    # Text only: no multimodal projector, and the Inkling LoRA does not apply.
    assert spec.kind == "chat" and spec.engine == "llamacpp"
    assert spec.files == ["flint-UD-Q3_K_XL.gguf"]
    assert not spec.lora_repo and not spec.draft_repo
    # 3-bit is the largest quant that leaves KV room on two 16 GB T4s.
    assert spec.tensor_parallel == 2 and spec.max_model_len == 131072
    # Tensor-split aggregates both cards' bandwidth for a single decode step.
    assert spec.split_mode == "tensor"

    argv = build_argv(spec, str(weights), 8001, state_dir=state)
    assert argv[argv.index("--model") + 1] == str(weights / "flint-UD-Q3_K_XL.gguf")
    assert "--mmproj" not in argv
    assert argv[argv.index("--split-mode") + 1] == "tensor"
    assert argv[argv.index("--tensor-split") + 1] == "1,1"
    assert argv[argv.index("--ctx-size") + 1] == "131072"
    assert "--jinja" in argv


def test_llamacpp_command_loads_a_configured_drafter(tmp_path) -> None:
    state = tmp_path / "serve-state"
    binary = state / "runtime" / "llamacpp" / "b12318" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)

    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "target.gguf").write_bytes(b"x" * 64)
    draft = weights / "draft"
    draft.mkdir()
    (draft / "drafter.gguf").write_bytes(b"y" * 16)

    spec = ModelSpec(
        key="drafter-test",
        label="Drafter test",
        repo="owner/target",
        kind="chat",
        engine="llamacpp",
        draft_repo="owner/drafter",
        draft_files=["drafter.gguf"],
        extra_args=["--spec-type", "draft-dflash"],
    )
    argv = build_argv(spec, str(weights), 8001, state_dir=state)

    # The drafter lives in its own subdirectory and must never be mistaken for
    # the target weights.
    assert argv[argv.index("--model-draft") + 1] == str(draft / "drafter.gguf")
    assert argv[argv.index("--spec-type") + 1] == "draft-dflash"


def test_mtp_preset_uses_the_native_head_and_tensor_split(tmp_path) -> None:
    state = tmp_path / "serve-state"
    binary = state / "runtime" / "llamacpp" / "b12318" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)

    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf").write_bytes(b"x" * 64)
    (weights / "mmproj-Qwen3.8-27B-BF16.gguf").write_bytes(b"x" * 8)

    spec = next(s for s in PRESETS if s.key == "qwen3.8-27b-mtp")
    argv = build_argv(spec, str(weights), 8001, state_dir=state)

    assert argv[argv.index("--model") + 1] == str(
        weights / "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
    )
    assert argv[argv.index("--spec-type") + 1] == "draft-mtp"
    assert argv[argv.index("--spec-draft-n-max") + 1] == "2"
    # MTP lives in the target context, so there is no drafter to load.
    assert "--model-draft" not in argv
    assert argv[argv.index("--split-mode") + 1] == "tensor"
    assert argv[argv.index("--tensor-split") + 1] == "1,1"
    assert argv[argv.index("--ctx-size") + 1] == "131072"


def test_spec_env_overrides_replace_preset_flags(monkeypatch, tmp_path) -> None:
    state = tmp_path / "serve-state"
    binary = state / "runtime" / "llamacpp" / "b12318" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)

    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.gguf").write_bytes(b"x" * 64)
    draft = weights / "draft"
    draft.mkdir()
    (draft / "drafter.gguf").write_bytes(b"y" * 16)

    monkeypatch.setenv("SERVE_SPEC_N_MAX", "2")
    monkeypatch.setenv("SERVE_SPEC_SAMPLING", "greedy")
    monkeypatch.setenv("SERVE_SPLIT_MODE", "tensor")

    # The default preset ships these flags, so the environment must replace
    # them in place rather than append duplicates.
    spec = next(s for s in PRESETS if s.key == "qwen3.8-27b-gguf")
    argv = build_argv(spec, str(weights), 8001, state_dir=state)

    assert argv.count("--spec-draft-n-max") == 1
    assert argv[argv.index("--spec-draft-n-max") + 1] == "2"
    assert argv.count("--spec-draft-sampling") == 1
    assert argv[argv.index("--spec-draft-sampling") + 1] == "greedy"
    assert argv.count("--split-mode") == 1
    assert argv[argv.index("--split-mode") + 1] == "tensor"


def test_llamacpp_refuses_to_start_without_its_drafter(tmp_path) -> None:
    state = tmp_path / "serve-state"
    binary = state / "runtime" / "llamacpp" / "b12318" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)

    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model-Q4_K_M.gguf").write_bytes(b"x" * 64)

    spec = ModelSpec(
        key="drafter-test",
        label="Drafter test",
        repo="owner/target",
        kind="chat",
        engine="llamacpp",
        draft_repo="owner/drafter",
        draft_files=["drafter.gguf"],
    )
    with pytest.raises(RuntimeError, match="drafter"):
        build_argv(spec, str(weights), 8001, state_dir=state)


def test_llamacpp_without_a_binary_explains_itself(tmp_path) -> None:
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.gguf").write_bytes(b"x")
    spec = next(s for s in PRESETS if s.key == "qwen3.8-27b-gguf")
    with pytest.raises(RuntimeError, match="not installed"):
        build_argv(spec, str(weights), 8001, state_dir=tmp_path / "serve-state")


def test_gguf_counts_as_a_checkpoint(tmp_path) -> None:
    spec = next(s for s in PRESETS if s.key == "qwen3.8-27b-gguf")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert Catalog.is_checkpoint(empty, spec) is False
    (empty / "model.Q4_K_M.gguf").write_bytes(b"x")
    assert Catalog.is_checkpoint(empty, spec) is True
    # A Python checkpoint still needs config.json, not a stray .gguf.
    vllm = next(s for s in PRESETS if s.key == "qwen3.8-27b-gptq")
    assert Catalog.is_checkpoint(empty, vllm) is False


def test_custom_models_round_trip(tmp_path) -> None:
    path = tmp_path / "custom.json"
    catalog = Catalog(path)
    spec = ModelSpec(
        key="my-model",
        label="My model",
        repo="owner/model",
        kind="image",
        engine="vllm-omni",
        extra_args=["--enforce-eager"],
    )
    catalog.add_custom(spec)

    assert catalog.get("my-model").key == "my-model"
    assert "my-model" in path.read_text()
    assert Catalog(path).get("my-model").extra_args == ["--enforce-eager"]

    catalog.remove_custom("my-model")
    assert all(spec.key != "my-model" for spec in Catalog(path).all())


def test_custom_key_collision_is_refused(tmp_path) -> None:
    catalog = Catalog(tmp_path / "custom.json")
    catalog.add_custom(
        ModelSpec(key="x", label="X", repo="a/b", kind="chat", engine="vllm")
    )
    with pytest.raises(ValueError):
        catalog.add_custom(
            ModelSpec(key="x", label="X2", repo="a/c", kind="chat", engine="vllm")
        )
