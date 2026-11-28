# Implementation guide: vLLM sm75 fork for Inkling 2 Mini (rebased)

Companion to `vllm-sm75-fork-plan.md`. It assumes the design has been accepted
and turns it into ordered, reviewable commits. **It supersedes the earlier
`dev245`-based guide.**

Fork base: `8c97cff059fc0d142cbc4acef9fbba62c0e08aed` (vLLM `main`, 2026-11-27).
All paths are relative to the fork root. Line numbers refer to this base;
verify them before editing (upstream moves).

Rule: **one commit per group**, in the order below. Do not combine them — each
group has its own Kaggle validation gate, and bisecting a broken boot is much
easier when groups are separate.

---

## 0. Fork setup

```bash
git clone https://github.com/vllm-project/vllm.git vllm-sm75
cd vllm-sm75
git checkout -b sm75-inkling 8c97cff059fc0d142cbc4acef9fbba62c0e08aed
export UPSTREAM=8c97cff059fc0d142cbc4acef9fbba62c0e08aed
```

Push to your fork and record the branch URL. The gateway installs from
`git+https://github.com/<you>/vllm.git@<commit>` (a single pinned ref — pip
does not accept `@branch@commit`), never from an
unpinned nightly index: the nightly moved `dev223 → dev245 → dev247` across
probe runs. HEAD has no stable version string (no reachable tags; `version.py`
falls back to `"dev"`), so record the **commit hash** as the pin.

Add `VLLM_SM75_PATCHES.md` listing every divergence from upstream with its
group number, rationale and the upstream base hash, so a future rebase is
mechanical. Note in it that the old plan's `dev245` pin is superseded:
`8c102bebd5` (#69165) already added SM80/86/89 support, PDL guards, the
`conv_mix` fallback and the TMA gate; `8c97cff059` (#69960) added Inkling-1
SM8x attention. Do not re-implement any of those.

A local sparse checkout for inspection (no build needed):

```bash
git init /tmp/vllm-src && cd /tmp/vllm-src
git remote add origin https://github.com/vllm-project/vllm.git
git fetch --depth 1 origin $UPSTREAM
git sparse-checkout init --cone
git sparse-checkout set vllm/models/inkling vllm/models/inkling2
git checkout FETCH_HEAD
```

---

## 1. Group A — capability, dtype and init guards

**Gate:** `--dtype half` gets past config validation and weight loading; the
first failure should now be a kernel/launch issue, not an init assert. Note
that the **first failure seen on T4** was the weight-load dtype check at
`model.py:795` — fix that one first.

### A1. Quantizer accepts fp16 and sm75

`vllm/models/inkling2/quant_config.py:41-46`. The base already returns `80`,
not `90`:

```python
    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75
```

Keep `override_quantization_method` (`:56-69`) forcing `inkling2`.

### A2. Conv-state cache dtype follows the model

`vllm/models/inkling/nvidia/sconv_swa_attn.py:174-178`:

```python
        vllm_config = get_current_vllm_config()
        self._dtype = vllm_config.model_config.dtype
        if self._dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"sconv SWA cache supports bf16/fp16, got {self._dtype}")
```

### A3. Weight loading casts instead of rejecting (the observed blocker)

`vllm/models/inkling2/nvidia/model.py:788-797`:

```python
            param = params[name]
            if param.dtype != weight.dtype:
                if ".mlp.experts." in name and weight.dtype == torch.bfloat16:
                    raise ValueError(
                        f"{name}: BF16 expert weights are not supported; ..."
                    )
                # Checkpoints are bf16; with --dtype half the params are fp16.
                # Expert weights are packed uint8/e4m3 and keep their dtype.
                param.data.copy_(weight)
```

Native7 (dev247) failed here with `model.embed_tokens.weight: checkpoint dtype
torch.bfloat16 != torch.float16`; this is the only failure any T4 probe has
actually reached. Keep the expert check. Leave `_load_full` in
`vllm/models/inkling2/nvidia/moe.py:199-201` intact — its `loaded.dtype ==
param.dtype` assert protects packed expert weights from blanket fp16 casts.

### A4. DSpark dtype asserts and bf16 pointer

`vllm/models/inkling2/nvidia/dspark.py:490`:

```python
        assert lm_head.weight.dtype in (torch.bfloat16, torch.float16)
```

Also relax the draft-weight check at `:582-583`, and make the draft spec follow
the target in `vllm/models/inkling2/configs.py:305`:

```python
            torch_dtype=str(target_dtype),   # was "bfloat16"
```

Do **not** stop there: `vllm/models/inkling2/nvidia/ops/dspark.py:96` casts the
norm-weight pointer to `tl.pointer_type(tl.bfloat16)` inside `qk_norm_rope_`.
Either parameterize that pointer type from the actual weight dtype, or keep the
draft norm weights bf16 so the pointer stays correct (the `_RMSNorm.weight` at
`dspark.py:56` is created as `torch.ones(hidden_size)`, i.e. fp32, before
loading). Cover it with a small unit test — a wrong pointer dtype silently
misreads weights.

### A5. KV dtype allowlist

`vllm/models/inkling2/nvidia/attention.py:293-301` currently allows only
`("auto", "bfloat16")`, adds `("float16", "fp8", "fp8_e4m3")` on SM12x, and
rejects explicit fp16 KV together with speculative decoding:

```python
        supported: tuple[str, ...] = ("auto", "bfloat16", "float16")
        if current_platform.is_device_capability_family(120):
            supported += ("fp8", "fp8_e4m3")
```

Keep or drop the `float16 + speculative_config` rejection only after Stage 3
validates it. `auto` + `--dtype half` already silently resolves to fp16 KV and
bypasses this check — do not assume it is safe; test it with DSpark enabled.

### A6. DSpark flashinfer all-reduce guard

`vllm/models/inkling2/nvidia/dspark.py:71-115`: the fallback already exists at
`:81-83`; force it on sm75 and relax the bf16 asserts at `:100-103`:

```python
        if (
            fi_ar is None
            or not fi_ar.should_use_fi_ar(x)
            or current_platform.get_device_capability()[0] < 9
        ):
            return norm(tensor_model_parallel_all_reduce(x), residual)
```

### A7. Conv cache under memory profiling

`vllm/models/inkling2/nvidia/sconv.py:269-273` allocates `_profile_metadata`'s
conv-state cache with `dtype=torch.bfloat16`. Plumb the model dtype (e.g. from
the owner/config or `get_current_vllm_config().model_config.dtype`) so profiling
under `--dtype half` reflects the real fp16 cache.

### A8. Conv mix dtype assert

`vllm/models/inkling2/nvidia/ops/conv_mix.py:57`:

```python
    assert x.dtype == conv_out.dtype   # was: assert x.dtype == torch.bfloat16
```

The fallback at `:92` is already correct on sm75:
`not any(is_device_capability_family(f) for f in (90, 100))` → `short_conv`
then `attn_res`. Do not touch it. The `sp is not None` branch at `:131` calls
`torch.ops._C.inkling2_seq_parallel_conv_mix`; it stays dead on sm75 because
seq-parallel paths are never built for `Inkling2LoopForConditionalGeneration`
(`loop.py:137`). Record that dependency in `VLLM_SM75_PATCHES.md`.

### A9. Gluon imports

`vllm/models/inkling2/nvidia/ops/attention.py:15-19` imports `gl` / `gluon` /
`tldevice` unconditionally. Confirm these import cleanly under T4's Triton
before assuming Stage 0 is purely mechanical; if not, move them behind
`use_sm100_kernels()`.

---

## 2. Group B — PDL audit (not removal)

The upstream base already guards `gdc_wait` / `gdc_launch_dependents` behind
`launch_pdl: tl.constexpr`, and launches pass
`current_platform.is_arch_support_pdl()` (false on sm75). **Do not delete those
guards and do not add a `use_pdl()` import** — no such helper exists in this
tree.

The single required edit is the PDL use outside `ops/`:

```python
    # vllm/models/inkling2/nvidia/dspark.py:110
    launch_with_pdl=current_platform.is_arch_support_pdl(),
```

Then audit, and document as verified-dead on sm75, the remaining hardcoded
sites: `ops/attention.py:1385`, `ops/linear.py:39,245`,
`ops/moe.py:975,1006,1027,1053`, `ops/nvfp4.py:285`, `ops/mxfp8.py:83`,
`ops/activation.py:276`, `ops/moe_sm120.py:201`,
`ops/ll_gemm_sm120.py:240,304`, `ops/trtllm_bmm.cu:107`. They belong to sm100 /
sm120, TMA, Gluon or activation-quantizer paths that sm75 never selects.

**Gate:** first successful decode token; no `griddepcontrol` / illegal-instruction
error in the server log.

---

## 3. Group C — bf16 numerics boundary

**Gate:** logits parity (temperature 0, short prompt) against the llama.cpp
GGUF serving of the same model. DSpark must still be **disabled** (remove
`--speculative-config` from the preset for this stage).

| File / lines | Change |
|---|---|
| `inkling2/nvidia/model.py:112` | `out_dtype: torch.dtype \| None = None` so `Inkling2RMSNorm` follows its input. Call sites `:204-207,262-264,270`; `:262-264` already passes `None`. |
| `inkling2/nvidia/moe.py:76-79` | Gate the gate-weight buffer dtype from the model dtype; cast `x` to fp16 at MoE entry (Humming sm75 rejects bf16). `combine()` at `:311` already propagates the entry dtype back to the caller. |
| `inkling2/nvidia/ops/moe_sm90.py:129,145,206,215,218,266,269` | See §4; keep bf16 SwiGLU and cast at the `_gemm` boundary. |
| `inkling2/nvidia/loop.py:60-64,85-94,127-133` | Controller/pair buffers → model dtype. The `torch.bmm(..., out_dtype=float32)` fallback at `:131-132` is already sm75-safe. |
| `inkling2/nvidia/ops/loop.py:49,114` | `dtype=message.dtype` for `pair_rms_norm` / `blend_rms_norm` outputs; the kernels already store via `Out.dtype.element_ty`. |
| `inkling2/nvidia/ops/attention.py`, `ops/attention_sm90.py`, `ops/norm.py` | Ensure `tl.dot` operands are fp16, not bf16. `attention_sm90.py:60-343` is plain Triton; `norm.py:57` already uses `out_dtype or x.dtype`. |
| `inkling2/nvidia/ops/dspark.py:96,105-113,195-199,238-239` | Keep bf16 rounding in QK-RoPE / softcap / Markov gate unless validation shows drift; the pointer dtype was fixed in A4. |

Preserve `mlp_gate_softcap=4.0`, `mlp_up_softcap=25.0`, and
`final_logit_softcapping=30.0`.

---

## 4. Humming fp16 backend (source-verified, result JSON missing — re-run)

**Gate:** reproduce `.kaggle-probe-humming/` on the fork **and retain the result
JSON** as a golden test.

The probe script covers four trials (NVFP4/MXFP8 × small/full Inkling shapes
`E=128, H=2304, I=1152`) with `NvidiaTeslaT4` metadata and a `cosine > 0.95`
pass bar. No `probe-humming-result.json` exists locally, so treat the reported
"4/4, cosine 1.0, ~0.8 ms" as unverified until re-run.

Humming's `Sm75Heuristics` allows **only fp16** activations
(`b16_allowed_dtypes = [float16]`). Apply all four edits in
`vllm/models/inkling2/nvidia/ops/moe_sm90.py` (`HummingExperts`, `:160-316`):

```python
        from humming import dtypes
        from vllm.utils.humming import HummingInputSchema

        input_schema = input_schema or HummingInputSchema(
            a_dtype=dtypes.float16
        )
        schema, tensors = source.convert_humming(
            tensors=tensors,
            shape_n_stacks=[n],
            shape_k_stacks=[k],
            param_dtype=torch.float16,          # was torch.bfloat16
            num_experts=num_experts,
        )
        config, tensors = prepare_and_transform_humming_tensors(
            ...,
            torch_dtype=torch.float16,          # was torch.bfloat16
            input_schema=input_schema,
            ...
        )
```

and in `_gemm` (`:252-284`):

```python
        inputs = inputs.to(torch.float16)   # swiglu() emits bf16 at :129/:145
        out = torch.empty(
            (rows, config.shape_n), dtype=torch.float16, device=inputs.device
        )
```

Expected resolved config: `sm_version=75`, `a_dtype=float16`, `c_dtype=float16`,
`mma_type=mma`, `use_pdl=false`, no TMA. If a config dump shows bf16 anywhere,
the rewrite is incomplete. `nvidia/moe.py:311` passes `x.dtype` to `combine()`,
so casting at entry also fixes the combine output.

Do not touch `moe_humming.py:59-61` (`to_humming_schema(torch.bfloat16)`) — that
subclass is sm120-only and never selected on sm75.

---

## 5. Build and local verification

```bash
uv venv --python 3.12 /tmp/vllm-sm75-venv
VLLM_NO_USAGE_STATS=1 uv pip install --python /tmp/vllm-sm75-venv/bin/python \
  --torch-backend=auto -e . \
  --extra-index-url https://wheels.vllm.ai/nightly
/tmp/vllm-sm75-venv/bin/python - <<'PY'
import torch, vllm, humming
from vllm.platforms import current_platform
print(vllm.__version__, torch.__version__, torch.cuda.get_device_capability())
print("pdl:", current_platform.is_arch_support_pdl())  # False on sm75
PY
```

Use the commit hash, not a version string, to identify the build (HEAD has no
reachable tag and `version.py` falls back to `"dev"`).

`--enforce-eager` is required for Stages 0–3: it sidesteps CUDA-graph capture,
including vision cudagraph buffers that hardcode bf16.

---

## 6. Kaggle validation probe recipe

Reuse `.kaggle-probe-vllm-native7/kernel.py` as the template; it is the only
probe with a cached result JSON (and it failed at `model.py:795`, which Group A
now fixes).

1. `uv venv` + install the **pinned fork** from
   `git+https://github.com/<you>/vllm.git@<commit>` (the hash pinned in
   `VLLM_SM75_PATCHES.md`).
2. `snapshot_download("thinkingmachines/Inkling-2-Mini", local_dir="/kaggle/tmp/inkling")` —
   use `/kaggle/tmp`, not `/kaggle/working` (checkpoint ~20 GB).
3. `vllm serve --model /kaggle/tmp/inkling-native` (positional or `--model`;
   **never** `python -m vllm.entrypoints.openai.api_server <path>` — that
   entrypoint silently serves the default Qwen3-0.6B in the relevant nightlies).
4. Flags for Stage 0: `--dtype half --tensor-parallel-size 2
   --enable-expert-parallel --max-model-len 4096 --gpu-memory-utilization 0.88
   --max-num-seqs 4 --enforce-eager --reasoning-parser inkling
   --tool-call-parser inkling --enable-auto-tool-choice`. For Stage 4 raise
   `--max-model-len` to 32768 and measure free memory. **Do not pass
   `--speculative-config` until Stage 3.** The gateway preset currently has
   DSpark in its flags — remove it for Stages 0–2.
5. Poll `/health`, then POST `/v1/chat/completions`; dump config, tuning dump,
   full log, and a `ready` boolean into
   `/kaggle/working/<probe>-result.json`. Pull the result JSON back locally —
   the Humming and native1–6 claims are unverified precisely because their
   JSONs were never retrieved.

Machine shape: `NvidiaTeslaT4` (2×T4), `enable_internet: true`. Always run
pyflakes on the kernel and its embedded body before pushing:

```bash
uv tool run --quiet pyflakes .kaggle-probe-<name>/kernel.py /tmp/extracted-body.py
kaggle kernels push -p .kaggle-probe-<name>
```

---

## 7. Gateway integration (this repo, only after all gates pass)

Files: `serve/config.py`, `serve/runtime.py`, `serve/catalog.py`. None of the
fork plumbing exists yet; only nightly-index support is present.

1. `Config.vllm_source: str | None = None` — git URL + ref for the fork.
2. `runtime.py::_commands()` (`:261-294`):

```python
        if self.cfg.vllm_source:
            install = [
                uv, "pip", "install", "--python", python, "--no-cache",
                "--torch-backend=auto", *(["--reinstall"] if reinstall else []),
                f"git+{self.cfg.vllm_source}",
            ]
        else:
            # existing nightly-index / pinned-release path
```

3. `version_matches()` (`:43-49`) currently accepts **any** `dev` wheel or any
   `0.35.x` release for `engine_version="nightly"`. Replace that with a
   comparison against the recorded fork commit (or parsed local version), so a
   stale wheel can never be mistaken for the fork.
4. `inkling-2-mini-vllm` preset (`catalog.py:178`): change `engine_version` from
   `"nightly"` to the pinned fork ref; keep `dtype="float16"`, TP2, EP, 32k,
   `--enforce-eager`, parsers; update `notes` from "NOT working yet" to the
   proven result. Add `--speculative-config` only after Stage 3.
5. Keep `qwen3.8-27b-gguf` (Inkling GGUF via llama.cpp) as the default preset;
   the vLLM preset stays opt-in.
6. Run `.venv/bin/python -m pytest -q` (48 tests baseline) after each change
   and add tests for the new argv/install path.

---

## 8. Rollback and upstream sync

- Each group is one commit; `git revert <sha>` restores a known state.
- To rebase onto a newer nightly, replay Groups A → C (Group B is a short audit)
  in order and rerun the probe gates. Group C is most likely to conflict since
  it touches many dtype boundaries.
- Record the fork pin in `VLLM_SM75_PATCHES.md` and in the preset notes so the
  gateway never silently drifts.
- Before any PR, follow `AGENTS.md`: check for duplicate work (`gh pr list`,
  `gh issue view`), note that upstream #69165/#69960 already cover SM8x, and
  remember that a human submitter must own the change — pure code-agent PRs are
  not allowed.

---

## Appendix — quick line index (fork base `8c97cff059`)

| Concern | File:line |
|---|---|
| Quantizer act dtypes / cap | `inkling2/quant_config.py:41-46` (cap now 80) |
| Conv cache dtype assert | `inkling/nvidia/sconv_swa_attn.py:174-178` |
| Strict weight dtype (observed failure) | `inkling2/nvidia/model.py:788-795` |
| Packed-weight load assert | `inkling2/nvidia/moe.py:199-201` |
| DSpark dtype asserts / all-reduce | `inkling2/nvidia/dspark.py:71-115,490,582-583` |
| DSpark bf16 pointer / PDL | `inkling2/nvidia/ops/dspark.py:96,110` |
| Draft config dtype | `inkling2/configs.py:305` |
| KV dtype allowlist | `inkling2/nvidia/attention.py:293-301` |
| Conv profile cache dtype | `inkling2/nvidia/sconv.py:269-273` |
| Conv mix fallback / assert / second C++ op | `inkling2/nvidia/ops/conv_mix.py:57,92,131` |
| TMA gate (already done) | `inkling2/nvidia/ops/linear.py:222-225` |
| Humming backend | `inkling2/nvidia/ops/moe_sm90.py:160-316` |
| Portable attention | `inkling2/nvidia/ops/attention_sm90.py:60-343` |
| Gluon imports | `inkling2/nvidia/ops/attention.py:15-19` |
| PDL sites | see §2 (active sites already guarded upstream) |
| Upstream SM8x work (do not redo) | `8c102bebd5` (#69165), `8c97cff059` (#69960) |
| Confirmed-dead (do not port) | FA4/Gluon in `ops/attention.py`, `trtllm_bmm.*`, `moe_sm120.py`, `allreduce.py`, `seq_parallel.py`, LoRA, vision forward |
