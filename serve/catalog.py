from __future__ import annotations

import json
import os
import re
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path


KINDS = ("chat", "image")
ENGINES = ("vllm", "vllm-omni", "llamacpp")


@dataclass
class ModelSpec:
    """A model the gateway knows how to serve.

    ``size_gb`` is an estimate used for the disk preflight. The downloader
    asks Hugging Face for the real size and refuses to start when it will not
    fit, so a stale estimate cannot fill the disk silently.
    """

    key: str
    label: str
    repo: str
    kind: str
    engine: str
    size_gb: float = 0.0
    tensor_parallel: int = 1
    # llama.cpp multi-GPU strategy. "layer" pipelines layers (lowest PCIe
    # traffic, but every token still visits both cards); "tensor" splits each
    # weight and runs the cards in parallel. A separate drafter that shares
    # output.weight cannot be tensor-split in this build, so only use
    # "tensor" with MTP.
    split_mode: str = "layer"
    dtype: str | None = "float16"
    # Pin an engine to a release channel or a git URL instead of Config's
    # default version. "nightly" is how vLLM ships models newer than the last
    # wheel; "git+<url>@<commit>" installs a fork and reuses the published
    # precompiled extensions (see Config.vllm_precompiled_commit).
    engine_version: str | None = None
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    trust_remote_code: bool = False
    extra_args: list[str] = field(default_factory=list)
    local_paths: list[str] = field(default_factory=list)
    # Globs selecting the files to download. Empty means "the whole repo minus
    # the formats we never serve". GGUF repos ship every quantisation side by
    # side, so an empty list there would pull hundreds of gigabytes.
    files: list[str] = field(default_factory=list)
    # Optional speculative-decoding drafter, fetched from its own repo into
    # <model dir>/draft. The engine flags that turn it on (--spec-type and
    # friends) still come from extra_args; only the file is wired up here.
    draft_repo: str = ""
    draft_files: list[str] = field(default_factory=list)
    # Optional LoRA adapter, fetched from its own repo into <model dir>/lora.
    # The engine flags that turn it on (--enable-lora, --lora-modules) are
    # wired up here; lora_name is the id requests use to select the adapter.
    lora_repo: str = ""
    lora_files: list[str] = field(default_factory=list)
    lora_name: str = ""
    min_vram_gb: float = 0.0
    notes: str = ""
    builtin: bool = True

    def validate(self) -> "ModelSpec":
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", self.key):
            raise ValueError("key must be lowercase letters, numbers, dot, dash or underscore")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", self.repo):
            raise ValueError("repo must look like 'owner/name'")
        if self.draft_repo and not re.fullmatch(r"[\w.-]+/[\w.-]+", self.draft_repo):
            raise ValueError("draft_repo must look like 'owner/name'")
        if self.lora_repo and not re.fullmatch(r"[\w.-]+/[\w.-]+", self.lora_repo):
            raise ValueError("lora_repo must look like 'owner/name'")
        if not 1 <= self.tensor_parallel <= 8:
            raise ValueError("tensor_parallel must be between 1 and 8")
        if self.split_mode not in {"none", "layer", "row", "tensor"}:
            raise ValueError("split_mode must be none, layer, row or tensor")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelSpec":
        known = {f for f in cls.__dataclass_fields__}
        spec = cls(**{k: v for k, v in data.items() if k in known})
        spec.builtin = bool(data.get("builtin", False))
        spec.extra_args = [str(a) for a in (spec.extra_args or [])]
        spec.local_paths = [str(p) for p in (spec.local_paths or [])]
        spec.files = [str(f) for f in (spec.files or [])]
        spec.draft_files = [str(f) for f in (spec.draft_files or [])]
        spec.lora_files = [str(f) for f in (spec.lora_files or [])]
        return spec.validate()


def _t4_chat(**kwargs) -> ModelSpec:
    # T4 is compute capability 7.5: float16, no bf16, no FP8.
    return ModelSpec(dtype="float16", **kwargs)


PRESETS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="qwen3.8-27b-gguf",
        label="Qwen3.8 27B Uncensored (IQ3_M)",
        repo="dancinlab/Qwen3.8-27B-Uncensored-GGUF",
        kind="chat",
        engine="llamacpp",
        size_gb=14.8,
        min_vram_gb=24.0,
        tensor_parallel=2,
        dtype=None,
        max_model_len=131072,
        # IQ3_M is the imatrix 3-bit quant (~3.7 bpw) at 12.8 GB; with the
        # 0.9 GB projector and the 1.1 GB DFlash2 drafter the set is 14.8 GB,
        # which fits the 20 GB working disk. IQ3_XXS (11.6 GB) is the smaller
        # 3-bit.
        files=[
            "Qwen3.8-27B-Uncensored-IQ3_M.gguf",
            "mmproj-Qwen3.8-27B-Uncensored-f16.gguf",
        ],
        # A separate 1.9B block-diffusion drafter (DFlash2) raises decode on
        # two T4s. It shares the Qwen3.8 tokenizer and works with the
        # abliterated target.
        draft_repo="z-lab/Qwen3.8-27B-DFlash2-GGUF",
        draft_files=["Qwen3.8-27B-DFlash2-Q4_K_M.gguf"],
        extra_args=[
            "--spec-type",
            "draft-dflash",
            # Block size 4: longer blocks draft more per pass but accept fewer.
            "--spec-draft-n-max",
            "4",
            # The target samples at the server default temperature while
            # greedy drafting takes the drafter's argmax. Rejection sampling
            # against the target's distribution recovers the acceptance that
            # greedy loses on prose, and stays exactly lossless.
            "--spec-draft-sampling",
            "probabilistic",
            # Both sides must be on the GPUs. A draft left on CPU cannot keep
            # up with a 27B target and the speedup disappears.
            "--spec-draft-ngl",
            "999",
        ],
        notes=(
            "llama.cpp instead of vLLM. This is the abliterated "
            "(refusal-removed) build of Qwen3.8 27B, published for "
            "red-teaming and refusal research: it complies with requests the "
            "base model refuses, so put your own moderation in front of it. "
            "IQ3_M is the imatrix 3-bit quant (~3.7 bpw): 12.8 GB of weights "
            "plus the 0.9 GB mmproj and 1.1 GB DFlash2 drafter is 14.8 GB, "
            "which fits the 20 GB working disk. Drafting uses DFlash2, a 1.9B "
            "block-diffusion drafter: ~20 tps vs ~11 tps baseline on two T4s "
            "at ~0.7 acceptance with block size 4, best on math/code and "
            "acceptable on prose. The drafter samples probabilistically so "
            "rejection sampling recovers what greedy drafting loses at the "
            "server's default temperature. Vision works through the mmproj. "
            "This repo is an ungated mirror of the orcarouter build: both "
            "files are byte-identical (same SHA256), so no HF token or gate "
            "acceptance is needed. Chat template and tool calls come from the "
            "GGUF metadata via --jinja; the KV cache is f16 so a 128k context "
            "fits."
        ),
    ),
    ModelSpec(
        key="flint-40b-gguf",
        label="Recursive Flint 40B-A2.5B (Q3_K_XL)",
        repo="unsloth/flint-GGUF",
        kind="chat",
        engine="llamacpp",
        size_gb=19.0,
        min_vram_gb=30.0,
        tensor_parallel=2,
        # Tensor-split each weight across both cards so a single decode step
        # reads at the combined 640 GB/s instead of one card's 320 GB/s. Safe
        # here because there is no separate drafter (tensor split is fragile
        # with one); tune via SERVE_SPLIT_MODE if the PCIe all-reduce overhead
        # on Turing outweighs the extra bandwidth.
        split_mode="tensor",
        dtype=None,
        max_model_len=131072,
        # Q3_K_XL is the imatrix 3-bit (~3.5 bpw) at 18.5 GB, the largest quant
        # that leaves room for KV on two 16 GB T4s. unsloth ships the whole
        # ladder in one repo, so pin the single file; IQ3_XXS (14.5 GB) is the
        # smaller 3-bit if KV headroom is tight.
        files=["flint-UD-Q3_K_XL.gguf"],
        notes=(
            "llama.cpp instead of vLLM. Flint is a 39.8B-total / ~2.5B-active "
            "mixture-of-experts coding model with no looped core (49 real "
            "layers: 2 dense + 47 MoE, 256 experts, 6 per token), so it decodes "
            "faster than the looped Inkling at similar active size. Text only: "
            "no vision, and the Inkling pi LoRA does not apply (Flint is already "
            "a coding-agent model). vLLM's Flint needs Blackwell (NVFP4) and "
            "cannot load a 3-bit GGUF, so this runs through llama.cpp. Q3_K_XL "
            "is 18.5 GB, tensor-split across both T4s (~9.3 GB each, combined "
            "~640 GB/s for decode) and leaving ~13 GB for KV; 35 of 49 layers "
            "use a 513-token sliding window, so only 14 full-attention layers "
            "grow with context and a 128k window still fits. Chat template and "
            "tool calls come from the GGUF metadata via --jinja; the KV cache "
            "is f16 (Turing has no compiled quantised-K flash-attention kernel)."
        ),
    ),
    ModelSpec(
        key="inkling-2-mini-vllm",
        label="Inkling 2 Mini (vLLM EP2, 2xT4)",
        repo="thinkingmachines/Inkling-2-Mini",
        kind="chat",
        engine="vllm",
        # The pinned fork. sm75 (Turing) needs the DSpark fp16 kernels, the
        # pure-PyTorch RMSNorm fallback, the Humming expert path and the
        # vision port (bit-level bf16 rounding, block-diagonal SDPA, CPU
        # encoder); no published nightly has them. Keep this at a full
        # commit hash: the runtime compares the built wheel's +g<sha>
        # against it.
        engine_version=(
            "git+https://github.com/Igidn/vllm.git@"
            "771e541d78ffb15f9ca0555c10044c5fdec458be"
        ),
        size_gb=20.0,
        min_vram_gb=30.0,
        tensor_parallel=2,
        dtype="float16",
        max_model_len=102400,
        gpu_memory_utilization=0.98,
        # pi coding-agent LoRA (RL-tuned for fewer output tokens / tool calls).
        # Served as a selectable adapter, not merged: the kernel has ~3 GiB RAM,
        # too little to load the 20 GB base for a merge. Requests select it by
        # name (inkling-pi); the base stays available under the preset key.
        lora_repo="harness-hub/Inkling-2-Mini-pi-adapted",
        lora_files=["vllm/*"],
        lora_name="inkling-pi",
        extra_args=[
            # True expert parallelism: the 128 experts are spread over both
            # cards inside each MoE layer, while TP handles attention/dense.
            "--enable-expert-parallel",
            "--reasoning-parser", "inkling",
            "--tool-call-parser", "inkling",
            "--enable-auto-tool-choice",
            # The checkpoint carries its own speculators_config, which would
            # turn DSpark on. It is off for throughput: the 8-token verify
            # batch makes the MoE dequant 8x costlier per step and acceptance
            # is only ~2.5, so DSpark measured 14/22/40 tok/s at n=1/4/8
            # against 37.5/53.3/192.8 without it.
            "--hf-overrides", '{"speculators_config": null}',
            # CUDA graphs are the single biggest win on T4 (9 -> 37.5 tok/s at
            # n=1, 192.8 at n=8). Do not add --enforce-eager here.
            "--cudagraph-capture-sizes", "1", "2", "4", "8",
            # vLLM's custom all-reduce cannot register the graph-pool memory
            # at 100k context (cudaIpcGetMemHandle fails with 'invalid
            # argument' and the worker dies); NCCL is slower but stable.
            "--disable-custom-all-reduce",
            # Hot/cold KV: the GPU keeps the active session's blocks, and
            # blocks evicted from the 4.54 GiB of GPU KV go to an 8 GiB CPU
            # pool instead of being dropped, so a session that comes back
            # restores its prefix over PCIe (~0.4 s for 100k tokens) rather
            # than re-running the prefill.
            "--kv-offloading-size", "8",
            "--max-num-seqs", "8",
            "--max-num-batched-tokens", "512",
            # Vision is on. The encoder is host-resident (the fork runs it
            # in fp32 on the CPU), so it costs no GPU KV: 117k tokens of
            # cache at 100k context, 1.14x concurrency.
            "--limit-mm-per-prompt", '{"image": 4}',
        ],
        notes=(
            "Inkling 2 Mini on 2xT4 through the pinned sm75 fork "
            "(Igidn/vllm @ 771e541d78), selected with "
            "SERVE_MODEL=inkling-2-mini-vllm. The runtime installs the fork "
            "with `uv pip install git+...` and refuses a wheel from any other "
            "commit. --enable-expert-parallel spreads the 128 experts over "
            "both cards; TP2 covers attention and dense layers. The 20 GB "
            "NVFP4/MXFP8 checkpoint will not fit Kaggle's 20 GB working disk, "
            "but /kaggle/tmp has room. Throughput config: CUDA graphs on, "
            "DSpark off, batch 8, 100k context, vision on (CPU encoder). "
            "Measured 37.5 / 53.3 / 192.8 tok/s at concurrency 1/4/8 (text). The "
            "GGUF preset stays the default; this one is opt-in."
        ),
    ),
    ModelSpec(
        key="qwen4-35b-a3b-vllm",
        label="Qwen4 35B-A3B (GPTQ INT4, vLLM EP2, 2xT4)",
        repo="Igidn/Qwen4-35B-A3B-GPTQ-Int4",
        kind="chat",
        engine="vllm",
        # The pinned fork. sm75 (Turing) needs the Qwen4Moe->Qwen4Exp alias and
        # the qwen4 parsers from commit a4e25412e8, on top of the Inkling sm75
        # patches. Keep this at a full commit hash: the runtime compares the
        # built wheel's +g<sha> against it. PUSH qwen4-sm75 to Igidn/vllm first.
        engine_version=(
            "git+https://github.com/Igidn/vllm.git@"
            "a4e25412e805945a2f0e9f13fc1fe8f3afb6454d"
        ),
        # PLACEHOLDER repo: no T4-loadable GPTQ exists yet. Build it (MoE
        # experts -> INT4 group 128, like the Qwen3.6 GPTQ) and push it here,
        # or repoint `repo` at the published checkpoint. The full BF16 model is
        # 113.6 GB; 4-bit experts + fp16 vision/MTP is ~22-24 GB, and the ~20B
        # PLE n-gram table stays in the checkpoint files (engram disk_offload),
        # so it does not fit Kaggle's 20 GB working disk: use /kaggle/tmp or
        # attach it as a Kaggle Dataset (auto-detected under /kaggle/input).
        size_gb=24.0,
        min_vram_gb=30.0,
        tensor_parallel=2,
        dtype="float16",
        # 1M is native, but 2xT4 cannot hold the KV for it; 32k is a safe
        # starting window. Raise with SERVE_* once the GPTQ + sm75 port is
        # measured on the node.
        max_model_len=32768,
        gpu_memory_utilization=0.9,
        extra_args=[
            # True expert parallelism: the 256 experts are spread over both
            # cards inside each MoE layer; TP2 covers attention/dense.
            "--enable-expert-parallel",
            # Keep the ~20B n-gram (PLE) embedding in the checkpoint files and
            # read each step's rows on the host instead of allocating the
            # table. This is the "let the 20B n-gram stay on disk" path.
            "--engram-config", '{"disk_offload": true}',
            "--reasoning-parser", "qwen4",
            "--tool-call-parser", "qwen4",
            "--enable-auto-tool-choice",
            # Native MTP drafter (2B, one layer). 3 draft tokens.
            "--speculative-config",
            '{"method":"mtp","num_speculative_tokens":3,'
            '"index_share_for_mtp_iteration":true}',
            # One agent gets a slot; small prefill chunk keeps the 16 GB cards
            # from OOMing on a long prompt.
            "--max-num-seqs", "4",
            "--max-num-batched-tokens", "512",
            # Vision is on (image + video). The encoder is small; cap images
            # per prompt to bound activation memory.
            "--limit-mm-per-prompt", '{"image": 4}',
            # NOTE: the Blackwell flags from the upstream recipe are dropped on
            # sm75: --kv-cache-dtype nvfp4 and
            # --attention-config.indexer_kv_dtype fp8 need FP8/NVFP4 (sm100+).
            # --disable-flashinfer-autotune is moot (no FlashInfer on Turing).
        ],
        notes=(
            "Qwen4-35B-A3B (qwen4_moe: 35B main + ~20B PLE n-gram + 2B MTP, "
            "256-expert MoE, hybrid Gated-DeltaNet + sparse attention, vision, "
            "native 1M ctx) on 2xT4 through the pinned sm75 fork "
            "(Igidn/vllm @ a4e25412e8), selected with "
            "MODEL_KEY=qwen4-35b-a3b-vllm. The fork commit adds the "
            "Qwen4Moe->Qwen4Exp architecture alias and qwen4 parsers; it must "
            "be pushed to Igidn/vllm before the runtime can install it. This "
            "preset is a DRAFT: the GPTQ INT4 repo is a placeholder and the "
            "qwen4_exp sm75 port is not done yet (the qwen4 path is "
            "Blackwell-centric: FP8 QSA, NVFP4, SM100 kernels). Throughput "
            "config: EP2 + TP2, MTP (3 draft tokens) on, PLE n-gram offloaded "
            "to disk, fp16 KV, 32k context, vision on. See QWEN4_SM75_PLAN.md "
            "for the staged port and GPTQ build."
        ),
    ),
    ModelSpec(
        key="qwen4-35b-a3b-gguf",
        label="Qwen4 35B-A3B (Q4_K_M + MTP, 2xT4)",
        repo="ggml-org/Qwen4-35B-A3B-GGUF",
        kind="chat",
        engine="llamacpp",
        # 36.0 GB Q4_K_M + 0.9 GB mmproj + 1.29 GB MTP head. Does not fit the
        # 20 GB working disk: use /kaggle/tmp or attach the repo as a Kaggle
        # Dataset (auto-detected under /kaggle/input).
        size_gb=38.2,
        min_vram_gb=30.0,
        tensor_parallel=2,
        # Tensor-split each weight across both cards for decode bandwidth. Safe
        # with MTP (the head is its own file, not a drafter sharing output.weight).
        split_mode="tensor",
        dtype=None,
        max_model_len=32768,
        files=[
            "Qwen4-35B-A3B-Q4_K_M.gguf",
            "mmproj-Qwen4-35B-A3B-BF16.gguf",
        ],
        # Native 1-layer MTP head, its own GGUF (loaded via --model-draft).
        draft_repo="ggml-org/Qwen4-35B-A3B-GGUF",
        draft_files=["mtp-Qwen4-35B-A3B-Q4_K_M.gguf"],
        extra_args=[
            "--spec-type", "draft-mtp",
            # Short drafts verify in one target step on a constrained split.
            "--spec-draft-n-max", "3",
            # Thinking-mode sampling from the model card (reasoning_effort=high).
            # Prefill/VRAM knobs are env-toggleable (SERVE_PLE, SERVE_FA,
            # SERVE_UBATCH, SERVE_THREADS, SERVE_CTX) so they can be A/B'd from
            # Kaggle Secrets without a code change; defaults are the stable ones.
            "--temp", "1.0",
            "--top-p", "0.95",
            "--top-k", "20",
            "--min-p", "0.0",
        ],
        notes=(
            "Qwen4-35B-A3B (qwen4_moe: 35B MoE + ~20B PLE n-gram + 2B MTP, "
            "256 experts, hybrid Gated-DeltaNet + sparse attention, vision, "
            "native 1M ctx) via llama.cpp on 2xT4, selected with "
            "MODEL_KEY=qwen4-35b-a3b-gguf. Needs llama.cpp >= b12973 (Qwen4 "
            "support merged in ggml-org/llama.cpp#33626); the config default is "
            "bumped to b12973. Q4_K_M is 36 GB (incl. the 14 GB PLE table), "
            "tensor-split across both T4s. The PLE table defaults to disk "
            "(mmap + --lazy-mode on) for stability; set Kaggle Secret SERVE_PLE=cpu "
            "to pin it in RAM (~14 GB) for faster prefill. Other prefill/VRAM "
            "knobs are env-toggleable: SERVE_FA=on (flash attn), SERVE_UBATCH=1024, "
            "SERVE_THREADS, SERVE_CTX=131072. MTP (3 draft tokens) is on via the "
            "separate mtp-Q4_K_M head. Vision via mmproj. Chat template/tool calls "
            "come from the GGUF metadata via --jinja; reasoning is deepseek-style "
            "<think>. 36 GB does not fit the 20 GB working disk: use /kaggle/tmp or "
            "attach a Kaggle Dataset."
        ),
    ),
    ModelSpec(
        key="qwen3.8-27b-ngram",
        label="Qwen3.8 27B Uncensored (IQ3_M + n-gram tensor)",
        repo="dancinlab/Qwen3.8-27B-Uncensored-GGUF",
        kind="chat",
        engine="llamacpp",
        size_gb=13.7,
        min_vram_gb=24.0,
        tensor_parallel=2,
        # Tensor split uses both T4s' bandwidth. n-gram speculation needs no
        # drafter model and no target hidden states, so unlike DFlash2 it
        # survives tensor split.
        split_mode="tensor",
        dtype=None,
        max_model_len=131072,
        files=[
            "Qwen3.8-27B-Uncensored-IQ3_M.gguf",
            "mmproj-Qwen3.8-27B-Uncensored-f16.gguf",
        ],
        extra_args=[
            "--spec-type",
            "ngram-mod",
            # n_max=64 drafts long spans; the n-gram cache is populated from
            # the prompt/history and persists across requests on the same slot.
            "--spec-ngram-mod-n-min",
            "48",
            "--spec-ngram-mod-n-max",
            "64",
            # n-gram speculation is greedy-only: at the server's default 0.8
            # every 64-token draft is rejected. Greedy matches the target's
            # argmax and is lossless for this drafter.
            "--temp",
            "0",
        ],
        notes=(
            "Same uncensored IQ3_M weights as the DFlash2 preset, but tensor-split "
            "across both T4s and drafted by llama.cpp's n-gram cache instead of a "
            "separate drafter. n-gram speculation needs no drafter model and no "
            "target hidden states, so it survives tensor split where DFlash2 "
            "cannot. The n-gram cache persists across requests on the same slot: a "
            "repeated or resumed agent transcript drafts long spans after the first "
            "pass. Measured at temperature 0: ~79 tps on a warm 15k prompt at 32k "
            "and ~56 tps at 131k, vs ~14 tps for DFlash2 + layer. Lossless: the "
            "target verifies every drafted token."
        ),
    ),
    ModelSpec(
        key="qwen3.8-27b-mtp",
        label="Qwen3.8 27B (GSQ-RCO IQ3_S + native MTP)",
        repo="ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF",
        kind="chat",
        engine="llamacpp",
        size_gb=13.1,
        min_vram_gb=24.0,
        tensor_parallel=2,
        # Tensor split keeps both cards busy on every token instead of
        # relaying the activations card-to-card layer by layer. MTP needs no
        # separate draft weights, so unlike a separate drafter there is
        # nothing to break the split on.
        split_mode="tensor",
        dtype=None,
        # 131k with f16 KV is split across both T4s, so it can fit even though
        # tensor split cannot auto-fit. Verify on the node; the 64k llama-bench
        # OOM was a single-GPU artifact of the old -ts comma delimiter.
        max_model_len=131072,
        # The "-mtp" build is the same IQ3_S weights plus the model's own
        # 0.35 GB Multi-Token Prediction head. llama.cpp reads that head from
        # the target file itself, so there is no drafter download.
        files=[
            "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf",
            "mmproj-Qwen3.8-27B-BF16.gguf",
        ],
        extra_args=[
            "--spec-type",
            "draft-mtp",
            # MTP's head is one layer, and on a constrained split short
            # drafts win: two tokens per pass verifies in one target step.
            "--spec-draft-n-max",
            "2",
        ],
        notes=(
            "Optional alternative, selected with SERVE_MODEL=qwen3.8-27b-mtp. "
            "It serves the original task-lossless GSQ-RCO IQ3_S weights from "
            "ISTA-DASLab, but through the model's native MTP head instead of "
            "plain decoding. Because MTP lives in the target context, the two "
            "T4s can use --split-mode tensor, which a separate drafter that "
            "shares output.weight cannot. Reported results on two consumer "
            "cards put MTP with tensor split well above a separate drafter "
            "with layer split; on the T4s the gain is unmeasured, so A/B it "
            "against the default preset. The -mtp file is a different 12.2 GB "
            "download from a different repo, so delete the other preset's "
            "files first: both do not fit the 20 GB working disk together. "
            "Tune --spec-draft-n-max and the sampling mode with the "
            "SERVE_SPEC_* variables without editing this file."
        ),
    ),
    _t4_chat(
        key="qwen3.8-27b-gptq",
        label="Qwen3.8 27B (GPTQ INT4)",
        repo="btbtyler09/Qwen3.8-27B-GPTQ-4bit",
        kind="chat",
        engine="vllm",
        size_gb=21.02,
        min_vram_gb=28.0,
        tensor_parallel=2,
        max_model_len=16384,
        gpu_memory_utilization=0.9,
        extra_args=[
            "--enforce-eager",
            "--skip-mm-profiling",
            "--limit-mm-per-prompt",
            '{"image": 2}',
            # The chat template renders tool calls as <function=name> XML, so
            # the XML parser is the one that turns them into tool_calls.
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_xml",
            "--reasoning-parser",
            "qwen3",
            # Thinking stays on: the template's reasoning_effort defaults to
            # xhigh, and a request can turn it off with
            # chat_template_kwargs={"enable_thinking": false}.
        ],
        local_paths=[
            "/kaggle/input/datasets/katherinameyerkat/qwen3-8-27b-gptq-4bit",
            "/kaggle/input/qwen3-8-27b-gptq-4bit",
        ],
        notes=(
            "21 GB of weights: it does not fit in Kaggle's 20 GB working disk. "
            "Attach it as a Kaggle Dataset (auto-detected under /kaggle/input) "
            "or it will refuse to download. GPTQ 4-bit group size 32 without "
            "act-order is supported on Turing; vLLM selects the GPTQ kernel."
        ),
    ),
    _t4_chat(
        key="qwen3-8b-awq",
        label="Qwen3 8B (AWQ) — smoke test",
        repo="Qwen/Qwen3-8B-AWQ",
        kind="chat",
        engine="vllm",
        size_gb=5.6,
        min_vram_gb=9.0,
        max_model_len=32768,
        gpu_memory_utilization=0.9,
        notes="Small enough to download inside the kernel. Useful to verify the tunnel and API.",
    ),
    ModelSpec(
        key="sdxl-base",
        label="Stable Diffusion XL",
        repo="stabilityai/stable-diffusion-xl-base-1.0",
        kind="image",
        engine="vllm-omni",
        size_gb=6.9,
        min_vram_gb=12.0,
        dtype="float16",
        notes="Text-to-image via /v1/images/generations. Fits one T4 comfortably.",
    ),
    ModelSpec(
        key="sd35-medium",
        label="Stable Diffusion 3.5 Medium",
        repo="stabilityai/stable-diffusion-3.5-medium",
        kind="image",
        engine="vllm-omni",
        size_gb=11.0,
        min_vram_gb=14.0,
        dtype="float16",
        notes="Text-to-image. Tighter fit on a 16 GB T4.",
    ),
    ModelSpec(
        key="z-image-turbo",
        label="Z-Image Turbo",
        repo="Tongyi-MAI/Z-Image-Turbo",
        kind="image",
        engine="vllm-omni",
        size_gb=12.0,
        min_vram_gb=20.0,
        dtype="float16",
        notes="Few-step 1024px model. Its recipe peaks near 20 GB, so a single T4 is unlikely to hold it.",
    ),
    ModelSpec(
        key="flux2-klein-4b",
        label="FLUX.2 klein 4B",
        repo="black-forest-labs/FLUX.2-klein-4B",
        kind="image",
        engine="vllm-omni",
        size_gb=8.5,
        min_vram_gb=16.0,
        dtype="float16",
        notes="Text-to-image and editing. 16 GB is the lower bound; expect a tight fit.",
    ),
)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


class Catalog:
    def __init__(self, custom_file: Path):
        self.custom_file = custom_file
        self._custom: dict[str, ModelSpec] = {}
        self.reload_custom()

    def reload_custom(self) -> None:
        self._custom = {}
        try:
            data = json.loads(self.custom_file.read_text())
        except (OSError, ValueError):
            data = []
        for item in data if isinstance(data, list) else []:
            try:
                self._custom[item["key"]] = ModelSpec.from_dict(item)
            except (KeyError, TypeError, ValueError):
                continue

    def save_custom(self) -> None:
        payload = [spec.to_dict() for spec in self._custom.values()]
        self.custom_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.custom_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.custom_file)

    def all(self) -> list[ModelSpec]:
        return [*PRESETS, *self._custom.values()]

    def get(self, key: str) -> ModelSpec:
        for spec in self.all():
            if spec.key == key:
                return spec
        raise KeyError(key)

    def add_custom(self, spec: ModelSpec) -> ModelSpec:
        if any(existing.key == spec.key for existing in self.all()):
            raise ValueError(f"a model with key '{spec.key}' already exists")
        spec.builtin = False
        self._custom[spec.key] = spec
        self.save_custom()
        return spec

    def remove_custom(self, key: str) -> None:
        if key not in self._custom:
            raise ValueError(f"'{key}' is not a custom model")
        del self._custom[key]
        self.save_custom()

    def local_source(self, spec: ModelSpec) -> Path | None:
        for raw in spec.local_paths:
            path = Path(raw)
            if self.is_checkpoint(path, spec):
                return path
        return self._scan_kaggle_input(spec.repo, spec.engine)

    def download_dir(self, spec: ModelSpec, models_dir: Path) -> Path:
        return models_dir / spec.key

    def draft_dir(self, spec: ModelSpec, models_dir: Path) -> Path:
        """Where a configured drafter's GGUF lands.

        A subdirectory keeps it out of ``is_checkpoint`` and out of the
        target's top-level ``*.gguf`` glob, so a drafter can never be loaded
        as the model itself.
        """
        return self.download_dir(spec, models_dir) / "draft"

    def draft_file(self, spec: ModelSpec, models_dir: Path) -> Path | None:
        return llamacpp_draft(self.draft_dir(spec, models_dir))

    def lora_dir(self, spec: ModelSpec, models_dir: Path) -> Path:
        """Where a configured LoRA adapter lands (its own subdirectory)."""
        return self.download_dir(spec, models_dir) / "lora"

    def lora_path(self, spec: ModelSpec, models_dir: Path) -> Path | None:
        d = self.lora_dir(spec, models_dir)
        # snapshot_download preserves the repo path, so "vllm/*" lands in
        # <lora>/vllm/; accept either layout.
        for sub in (d, d / "vllm"):
            if (sub / "adapter_config.json").is_file():
                return sub
        return None

    def cached(self, spec: ModelSpec, models_dir: Path) -> bool:
        return self.is_checkpoint(self.download_dir(spec, models_dir), spec)

    @staticmethod
    def is_checkpoint(path: Path, spec: ModelSpec) -> bool:
        """Whether ``path`` holds something this engine can load."""
        try:
            if spec.engine == "llamacpp":
                return any(path.glob("*.gguf"))
            return (path / "config.json").is_file()
        except OSError:
            return False

    def source_for(self, spec: ModelSpec, models_dir: Path) -> tuple[str, Path | None]:
        """Return the value to hand to the engine and, if local, its path.

        A local/Kaggle-input copy wins over a downloaded one so attaching a
        dataset avoids the download entirely.
        """
        local = self.local_source(spec)
        if local is not None:
            return str(local), local
        cached = self.download_dir(spec, models_dir)
        if self.is_checkpoint(cached, spec):
            return str(cached), cached
        return spec.repo, None

    @staticmethod
    def _scan_kaggle_input(repo: str, engine: str = "vllm") -> Path | None:
        root = Path("/kaggle/input")
        if not root.is_dir():
            return None
        wanted = _slug(repo.split("/", 1)[-1]).replace("qwen3-", "qwen3")
        flattened = _slug(repo)

        def usable(candidate: Path) -> bool:
            try:
                if engine == "llamacpp":
                    return any(candidate.glob("*.gguf"))
                return (candidate / "config.json").is_file()
            except OSError:
                return False

        for candidate in root.glob("*/"):
            if not usable(candidate):
                continue
            name = _slug(candidate.name)
            if name in {wanted, flattened} or wanted in name or name in wanted:
                return candidate
        # Older kernels mount datasets at /kaggle/input/<slug>; newer ones use
        # /kaggle/input/datasets/<owner>/<slug>.
        for candidate in (*root.glob("*/*/"), *root.glob("datasets/*/*/")):
            if usable(candidate):
                name = _slug(candidate.name)
                if wanted in name or name in wanted or flattened in _slug(str(candidate)):
                    return candidate
        return None


def vllm_executable(python: str = sys.executable) -> str | None:
    candidate = Path(python).with_name("vllm")
    if candidate.is_file():
        return str(candidate)
    return shutil.which("vllm")


def llamacpp_binary(state_dir: Path | str | None) -> str | None:
    """The installed ``llama-server`` for the pinned build, if any."""
    if state_dir is None:
        return None
    root = Path(state_dir) / "runtime" / "llamacpp"
    if not root.is_dir():
        return None
    for path in sorted(root.rglob("llama-server")):
        try:
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)
        except OSError:
            continue
    return None


def llamacpp_checkpoint(source: Path) -> tuple[Path | None, Path | None]:
    """Largest GGUF at ``source`` and its multimodal projector, if present."""
    try:
        files = [p for p in sorted(source.glob("*.gguf")) if p.is_file()]
    except OSError:
        return None, None
    projector = next((p for p in files if "mmproj" in p.name.lower()), None)
    weights = [p for p in files if p is not projector]
    if not weights:
        return None, projector
    return max(weights, key=lambda p: p.stat().st_size), projector


def llamacpp_draft(source: Path) -> Path | None:
    """Largest GGUF in a drafter's directory, or None when it is not there."""
    try:
        files = [p for p in sorted(Path(source).glob("*.gguf")) if p.is_file()]
    except OSError:
        return None
    return max(files, key=lambda p: p.stat().st_size) if files else None


def _set_option(argv: list[str], flag: str, value: str) -> list[str]:
    """Replace an option's value in place, or append it when it is absent."""
    for i, token in enumerate(argv):
        if token == flag and i + 1 < len(argv):
            argv[i + 1] = value
            return argv
    argv += [flag, value]
    return argv


# Knobs worth A/B testing on a given pair of GPUs. They rewrite the preset's
# argv instead of requiring an edit and a push, which matters because the only
# place to measure them is the Kaggle node.
_SPEC_ENV = {
    "SERVE_SPEC_N_MAX": "--spec-draft-n-max",
    "SERVE_SPEC_N_MIN": "--spec-draft-n-min",
    "SERVE_SPEC_P_MIN": "--spec-draft-p-min",
    "SERVE_SPEC_SAMPLING": "--spec-draft-sampling",
    # Pin the drafter to one GPU. DFlash2 + tensor split crashes in the draft's
    # can_seq_rm graph with "GGML_ASSERT(src_ss[0].axis != SPLIT_AXIS_0)";
    # running the 1.1 GB drafter on a single card avoids the split graph while
    # the target stays tensor-split. Values are device names, e.g. CUDA0/CUDA1.
    "SERVE_SPEC_DRAFT_DEVICE": "--spec-draft-device",
    "SERVE_SPLIT_MODE": "--split-mode",
    "SERVE_TENSOR_SPLIT": "--tensor-split",
    # Prefill/throughput knobs (all optional; unset = llama.cpp default):
    #   SERVE_FA=on        flash attention for the QSA layers (f16 KV)
    #   SERVE_UBATCH=1024  prefill micro-batch (default 512)
    #   SERVE_THREADS=8    CPU threads (PLE dequant on the host)
    #   SERVE_CTX=131072   override --ctx-size (preset max_model_len)
    "SERVE_FA": "-fa",
    "SERVE_UBATCH": "-ub",
    "SERVE_THREADS": "-t",
    "SERVE_CTX": "--ctx-size",
}

# Where the ~20B PLE n-gram table lives. "disk" (default) mmaps it and reads
# rows on demand (--lazy-mode on) — stable, low RAM, but prefill does a random
# read per token. "cpu" pins it in system RAM (-ot ...=CPU) — faster prefill,
# +~14 GB RAM. The kernel crashed at load with "cpu" on the 2xT4 node, so the
# default stays "disk"; flip to "cpu" via Kaggle Secret SERVE_PLE=cpu to A/B.
def _apply_ple_env(argv: list[str]) -> list[str]:
    mode = (os.environ.get("SERVE_PLE") or "disk").strip().lower()
    if mode == "cpu":
        argv += ["-ot", "per_layer_token_embd=CPU"]
    else:
        argv += ["--load-mode", "mmap", "--lazy-mode", "on"]
    return argv


def _apply_spec_env(argv: list[str]) -> list[str]:
    for name, flag in _SPEC_ENV.items():
        raw = os.environ.get(name)
        if raw is not None and raw.strip() != "":
            argv = _set_option(argv, flag, raw.strip())
    return argv


def _llamacpp_argv(
    spec: ModelSpec,
    source: str,
    port: int,
    state_dir: Path | str | None,
    draft: Path | str | None = None,
) -> list[str]:
    binary = llamacpp_binary(state_dir)
    if not binary:
        raise RuntimeError(
            "llama.cpp is not installed yet; install the llamacpp runtime and load again"
        )
    model, projector = llamacpp_checkpoint(Path(source))
    if model is None:
        raise RuntimeError(f"no .gguf weights found under {source}")

    argv = [
        binary,
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        spec.key,
        "--jinja",
        # One slot, so a single agent gets the whole window and the KV cache
        # is reused across turns of the same conversation.
        "--parallel",
        "1",
        "--n-gpu-layers",
        "999",
        "--split-mode",
        spec.split_mode,
    ]
    if spec.tensor_parallel > 1:
        argv += ["--tensor-split", ",".join(["1"] * spec.tensor_parallel)]
    if spec.kind == "chat" and spec.max_model_len:
        argv += ["--ctx-size", str(spec.max_model_len)]
        # f16 on both sides. A quantised K cache on Turing has no compiled
        # flash-attention kernel, so llama.cpp dequantises it on every
        # attention call ("q8_0-f16 ... converting K and V to f16 (slow)").
        argv += ["--cache-type-k", "f16", "--cache-type-v", "f16"]
    if spec.kind == "chat":
        # Thinking is part of what this checkpoint is for, so leave it on and
        # put it in reasoning_content instead of inlining <think> in the
        # answer. Per-request chat_template_kwargs can still set
        # enable_thinking false or a lower reasoning_effort.
        argv += ["--reasoning", "on", "--reasoning-format", "deepseek"]
    if projector is not None:
        argv += ["--mmproj", str(projector)]
    if spec.draft_repo:
        draft_path = (
            Path(draft) if draft is not None else llamacpp_draft(Path(source) / "draft")
        )
        if draft_path is None or not draft_path.is_file():
            raise RuntimeError(
                f"{spec.draft_repo} is configured as the drafter but its .gguf is "
                "missing; a load downloads it next to the target weights"
            )
        argv += ["--model-draft", str(draft_path)]
    argv += list(spec.extra_args)
    return _apply_ple_env(_apply_spec_env(argv))


def build_argv(
    spec: ModelSpec,
    source: str,
    port: int,
    python: str = sys.executable,
    state_dir: Path | str | None = None,
    draft: Path | str | None = None,
    lora: Path | str | None = None,
) -> list[str]:
    if spec.engine == "llamacpp":
        return _llamacpp_argv(spec, source, port, state_dir, draft)

    executable = vllm_executable(python)
    if executable:
        argv = [executable, "serve", source]
    elif spec.engine == "vllm-omni":
        raise RuntimeError(
            "vLLM-Omni needs the 'vllm' command installed in the same environment "
            "(the module entry point does not accept --omni)"
        )
    else:
        argv = [python, "-m", "vllm.entrypoints.openai.api_server", source]

    argv += ["--host", "127.0.0.1", "--port", str(port)]
    if spec.engine == "vllm-omni":
        argv.append("--omni")
    if spec.engine == "vllm" and spec.kind == "chat":
        argv += ["--served-model-name", spec.key]
    if spec.tensor_parallel > 1:
        argv += ["--tensor-parallel-size", str(spec.tensor_parallel)]
    if spec.dtype:
        argv += ["--dtype", spec.dtype]
    if spec.kind == "chat" and spec.max_model_len:
        argv += ["--max-model-len", str(spec.max_model_len)]
    if spec.kind == "chat" and spec.gpu_memory_utilization:
        argv += ["--gpu-memory-utilization", f"{spec.gpu_memory_utilization:g}"]
    if spec.trust_remote_code:
        argv.append("--trust-remote-code")
    if lora is not None and spec.lora_name:
        argv += [
            "--enable-lora",
            "--max-lora-rank",
            "32",
            "--lora-modules",
            f"{spec.lora_name}={lora}",
        ]
    argv += list(spec.extra_args)
    return argv
