# vLLM sm75 fork plan for Inkling 2 Mini (rebased)

Status: **design only — no fork has been created yet.** The Humming sm75 MoE
backend was probed end-to-end by `.kaggle-probe-humming/`, but its result JSON
is not available locally, so the reported numbers are **unverified** (§4.1).
No Kaggle probe has yet booted vLLM to `/health` on 2×T4.

**Fork base: vLLM `main` at `8c97cff059fc0d142cbc4acef9fbba62c0e08aed`
(2026-11-27).** This supersedes an earlier draft pinned to
`6841d5fd5ac3997cc69d1ac67304cc608b66a16c` (`0.34.1rc1.dev245`). Two Inkling
commits landed after that old pin; fork from the hash above, not from `dev245`
and not from an unpinned nightly index (§2). The local sparse checkout used for
the original audit remains at `6841d5fd5` at
`/private/var/folders/dd/tfw3j2v96k1bs1vl8q1j3nlh0000gn/T/opencode/vllm-src`.

Target: `thinkingmachines/Inkling-2-Mini`, architecture
`Inkling2LoopForConditionalGeneration`, on **2× Kaggle T4 (sm75, 16 GB each)**,
with `--dtype half --tensor-parallel-size 2 --enable-expert-parallel --enforce-eager`
and the in-checkpoint DSpark speculator. Expert parallelism is TP/EP2.

Line numbers below refer to the fork base `8c97cff059`; verify before editing,
since upstream may have moved again.

---

## 1. Verdict

A fork is still the right call, but the port is **smaller than the original
estimate**: roughly **150–250 production LOC across ~8 files**, plus validation,
still around one competent engineer-week because most of the effort is fp16
numerics validation. No CUDA/CUTLASS/Triton kernel needs to be written from
scratch.

The reason a fork is still needed: upstream now supports **SM80/SM86/SM89 with
BF16 activations and BF16 KV** (recipe: "Ampere and Ada GPUs (SM80, SM86, SM89)
are supported, with a BF16 KV cache and BF16 expert activations"). Turing sm75
has **no bf16 tensor cores and no native FP8**, so the fp16/DSpark work remains
entirely open upstream. Forking from the stale `dev245` pin would additionally
reintroduce bugs upstream has already fixed (§2).

The alternative — install-time textual patching of an unpinned nightly — is not
viable: the nightly moved `dev223 → dev245 → dev247` across probe runs, and
`version_matches()` in the gateway currently accepts *any* `dev` wheel.

### Why the naive approaches fail

| Approach | Why not |
|---|---|
| `--dtype half` + relax guards only | PDL (sm90+ PTX), bf16 weight/norm asserts, and the hard-typed bf16 DSpark pointer still fail. |
| Full dequantize experts to fp16 at load | **48.92 GB** of expert weights (24 layers × 128 experts); **24.46 GB per rank** with TP2 before KV cache. Does not fit a 16 GB T4. |
| Port TRT-LLM-gen / FA4 / Gluon to sm75 | Genuine TMA, tcgen05/tmem and warp-specialization dependencies. |
| Use the GGUF under vLLM | No `gguf` quantizer in the relevant nightlies; `inkling2` is forced by architecture (the gateway serves the GGUF through llama.cpp instead). |

---

## 2. What upstream did since the old pin — do not re-implement

| Commit | Effect on this plan |
|---|---|
| `8c102bebd5` — Inkling 2 on Ampere/Ada (#69165) | Quantizer min capability **90→80**; PDL/GDC guarded in `attn_res.py`, `attention.py`, `sconv.py`, `linear.py`, `moe.py`; **`conv_mix` non-Hopper Triton fallback**; **TMA branch gated to ≥sm90**; vision FA version; recipe docs. |
| `8c97cff059` — Inkling 1 SM8x attention (#69960) | Inkling **1** only: shears relative logits into Inkling 2's paged `rel_attention` layout on `is_device_capability_family(80)` (literal sm80/sm86/sm89 — **not sm75**). No Inkling-2 change. |

Already done at the fork base, therefore **removed from the patch inventory**:

- **PDL/GDC removal (old Group B):** kernels take `launch_pdl: tl.constexpr` and
  guard `gdc_wait`/`gdc_launch_dependents`; launch sites pass
  `current_platform.is_arch_support_pdl()` (false on sm75). Examples:
  `attn_res.py:77-80,193-196,299`, `attention.py:288-291,339,461,473-474,1303`,
  `sconv.py:218,253-254,337,342-343,468,563-569,678,714-715,995,1027`,
  `linear.py:132-137,156-159,279,302`, `moe.py:1069-1077,1148`.
- **`conv_mix` fallback:** `conv_mix.py:92` now uses
  `not any(is_device_capability_family(f) for f in (90, 100))`, so sm75 takes
  `short_conv + attn_res` instead of the missing C++ op.
- **TMA gate:** `linear.py:222-225` requires `has_device_capability(90)`;
  `linear.py:224` also lowers stages via `get_max_shared_memory_bytes()`.
- There is **no `use_pdl()` helper** in either tree. The older implementation
  guide's `from ...ops import use_pdl` verification snippet is invalid; use
  `current_platform.is_arch_support_pdl()`.

Forking from `6841d5fd5` would reintroduce unguarded PDL, the missing
`conv_mix` fallback, ungated TMA, FA3-on-Ampere, min-cap 90, and the Inkling-1
SM8x attention fix.

---

## 3. Checkpoint facts that constrain the design

From `config.json` / `hf_quant_config.json`:

- `hidden_size=2304`, `intermediate_size=1152`, 24 layers, 24 attention heads,
  8 KV heads, `head_dim=128`, `d_rel=16`, `rel_extent=1024`,
  `sconv_kernel_size=4`, sliding window 1024.
- **128 routed experts, top-8, no shared expert.** Layers 0–19 are NVFP4,
  layers 20–23 are MXFP8. Everything else is BF16/FP32.
- Loop config: layers 6–17 run 3 passes (`core_start=6`, `core_end=18`,
  `num_passes=3`).
- MTP/DSpark draft: 3 layers, `intermediate_size=9216`, `markov_rank=256`.

Packed expert memory per rank with TP2:

- NVFP4 (20 layers): `uint8 [128,2304,1152]` + E4M3 scales + amax → **5.47 GiB**
- MXFP8 (4 layers): `e4m3 [128,2304,2304]` + ue8m0 scales → **2.00 GiB**
- Total packed experts: **~7.47 GiB/rank**
- Fully fp16 dequantized: **~22.78 GiB/rank** — impossible on a T4.

Therefore weights stay packed on GPU and are dequantized **inside** the GEMM.
`HummingExperts` (`ops/moe_sm90.py:160-316`) supports SM75+, so the existing
path is usable with fp16 boundary casts (§4.1). The full repo also contains
`nvfp4_emulation_moe.py` / `mxfp8_emulation_moe.py`, but **nothing in inkling2
references them** — using them would be new plumbing, not a fallback switch.

KV cache at 128k with fp16: `2(K+V) × 4 KV heads/rank × 128 × 2 B × 24 layers
× 131072 tokens ≈ 6.3 GiB/rank`. With ~7.47 GiB packed experts, ~1.5 GB other
weights and ~0.3 GB draft, this is at the 16 GB ceiling. The preset uses
`--max-model-len 32768` (~1.6 GiB KV/rank) as the safe default; 128k needs a
dedicated probe and likely quantized KV.

---

## 4. What already works on sm75 (do not rewrite)

| Subsystem | sm75-safe implementation | Evidence |
|---|---|---|
| Expert GEMM | `HummingExperts` (`ops/moe_sm90.py:160-316`) | Humming supports SM75+; `nvidia/moe.py:292-303` already selects it. The sm120-only `HummingNVFP4Experts` in `moe_humming.py:44-110` is never selected. |
| Prefill/decode attention | `rel_attention` (`ops/attention_sm90.py:60-343`) | Plain Triton `tl.dot`; no TMA/tmem/tcgen05. Selected whenever `use_sm100_kernels()` is false (`nvidia/attention.py:618-637`, `ops/attention.py:1259`). |
| Window-4 short conv | `short_conv` / `_sconv_kernel` (`ops/sconv.py`) | Dtype-generic, fp32 accumulation. PDL already guarded. |
| Conv/residual mixing | `short_conv + attn_res` fallback (`ops/conv_mix.py:92-119`) | Already extended to all non-(90,100) GPUs. |
| All-reduce | `Inkling2AllReduceWorkspace.create` returns `None` on sm75 (`ops/allreduce.py:86-90`) | Falls back to `tensor_model_parallel_all_reduce`; no NVLink multicast. |
| Sequence parallel | Never built for the loop model (`loop.py:137` `seq_parallel_paths=False`) | Dead; keep it that way (the `sp is not None` branch of `conv_mix.py:131` calls a second C++ op). |

Dead for this configuration: every `@gluon.jit` / tcgen05 / TMA / FA4 path,
TRT-LLM-gen cubins, sm120 FP4 GEMMs, NVFP4/MXFP8 activation quantizers, LoRA,
vision forward (text-only), seq parallel, v1 MTP/lamport. `--enforce-eager`
sidesteps CUDA-graph capture (including vision cudagraph buffers hardcoding bf16).

### 4.1 Humming evidence — treat as provisional

`.kaggle-probe-humming/kernel.py` instantiates `HummingExperts` with synthetic
NVFP4/MXFP8 weights at small shapes and the exact Inkling shapes
(`E=128, H=2304, I=1152`) and compares to a dequantized fp16 reference. The
probe's four trials and measurement code are present, and the Kaggle metadata
is `NvidiaTeslaT4, enable_internet: true`. **No `probe-humming-result.json`
exists locally**, so the claimed "4/4 pass, cosine 1.0, ~0.8 ms warm, max abs
error 8 at absmax ~28k" cannot be confirmed here; the probe's own pass bar is
`cosine > 0.95`, not 1.0.

The critical finding *is* independently verified in the Humming source at
`/private/.../opencode/humming-src/humming/tune/sm75.py`:
`Sm75Heuristics.b16_allowed_dtypes = [dtypes.float16]` — Humming deliberately
rejects bf16 activations on Turing. The stock `HummingExperts` hardcodes bf16
in four places, so the fork must change all of them:

1. `HummingInputSchema()` → `HummingInputSchema(a_dtype=dtypes.float16)`
2. `source.convert_humming(..., param_dtype=torch.float16, ...)`
3. `prepare_and_transform_humming_tensors(..., torch_dtype=torch.float16, ...)`
4. `out = torch.empty(..., dtype=torch.float16, ...)` plus an activation cast
   to fp16 at the GEMM boundary (`swiglu()` at `moe_sm90.py:129/145` emits bf16;
   `_gemm` at `:269` already casts `inputs`, covering both GEMMs).

Expected resolved config: `sm_version=75`, `a_dtype=float16`, `c_dtype=float16`,
`mma_type=mma`, `use_pdl=false`, no TMA. Re-run the probe on the fork and keep
its result JSON as the golden regression test.

---

## 5. Patch inventory (rebased on `8c97cff059`)

### Group A — capability, dtype and init guards (~60 LOC)

| File / line | Change |
|---|---|
| `inkling2/quant_config.py:41-46` | `get_supported_act_dtypes` → `[torch.bfloat16, torch.float16]`; `get_min_capability` **80 → 75**. Keep `override_quantization_method` forcing `inkling2`. |
| `inkling/nvidia/sconv_swa_attn.py:174-178` | Relax `assert self._dtype == torch.bfloat16` to allow fp16 (cache dtype follows model dtype; kernel accumulates fp32). |
| `inkling2/nvidia/model.py:788-797` | `param.data.copy_(weight)` on dtype mismatch; **keep** the bf16-expert rejection at `:789-794`. This is the **first failure any T4 probe actually reached** (`:795`, native7 dev247): `checkpoint dtype torch.bfloat16 != torch.float16`. |
| `inkling2/nvidia/moe.py:199-201` | `_load_full` asserts equal dtype — leave it; packed expert weights must not be blanket-cast to fp16. |
| `inkling2/nvidia/dspark.py:490,582-583` | Allow fp16 for `lm_head.weight` and draft weights. |
| `inkling2/configs.py:305` | `torch_dtype=str(target_dtype)` instead of `"bfloat16"` in `Inkling2DSparkConfig.from_target`. |
| `inkling2/nvidia/dspark.py:71-115` | Force the existing fallback at `:81-83` (`tensor_model_parallel_all_reduce` + norm) on sm75; relax the bf16 assertions at `:100-103`. |
| `inkling2/nvidia/ops/dspark.py:96,110` | `qk_norm_rope_` hard-types a `tl.pointer_type(tl.bfloat16)` — parameterize to the norm-weight dtype or keep draft norms bf16. `:110` `launch_with_pdl=True` must be gated (§5 Group B). |
| `inkling2/nvidia/attention.py:293-301` | KV allowlist: add `float16`; decide on the explicit-fp16-KV + spec-decode rejection. `auto` + `--dtype half` already silently resolves fp16 and bypasses the check — validate, do not assume. |
| `inkling2/nvidia/sconv.py:269-273` | `_profile_metadata` allocates the conv-state cache with hardcoded `dtype=torch.bfloat16`; plumb model dtype so memory profiling under `--dtype half` is representative. |
| `inkling2/nvidia/ops/conv_mix.py:57` | `assert x.dtype == conv_out.dtype` (was `torch.bfloat16`). The fallback at `:92` is already correct; the `sp is not None` branch at `:131` calls a second C++ op and stays dead on sm75. |
| `inkling2/nvidia/ops/attention.py:15-19` | Unconditional `gluon`/FA4 imports; verify they import cleanly under T4's Triton before assuming Stage 0 is trivial. |

### Group B — PDL audit, not removal (~5 LOC)

The active sites are already guarded upstream. Do **not** delete them and do
not add a `use_pdl()` helper. The only required change in this group is to gate
the PDL use outside `ops/`:

- `inkling2/nvidia/dspark.py:110` → `launch_with_pdl=current_platform.is_arch_support_pdl()`.

Audit (no changes expected) the remaining hardcoded PDL sites for sm75
reachability: `ops/attention.py:1385`, `ops/linear.py:39,245`,
`ops/moe.py:975,1006,1027,1053`, `ops/nvfp4.py:285`, `ops/mxfp8.py:83`,
`ops/activation.py:276`, `ops/moe_sm120.py:201`,
`ops/ll_gemm_sm120.py:240,304`, `ops/trtllm_bmm.cu:107`. All are on sm100/sm120,
Gluon, TMA or activation-quantizer paths that sm75 never takes — but record the
audit in `VLLM_SM75_PATCHES.md` rather than assuming it.

Gate: first successful decode token with no `griddepcontrol` illegal-instruction
error.

### Group C — bf16 numerics boundary (~80–120 LOC, needs validation)

Turing has no bf16 tensor cores. Keep the few bf16-specific numerics and cast
at boundaries rather than parameterizing every kernel.

| File / line | Change |
|---|---|
| `inkling2/nvidia/model.py:112` | `Inkling2RMSNorm(..., out_dtype=None)` so output follows input; verify call sites `:204-207,262-264,270` (`:262-264` already passes `None`). |
| `inkling2/nvidia/moe.py:76-79` | Gate weight buffer dtype from model dtype; cast `x` to fp16 at MoE entry (Humming sm75 rejects bf16). `combine()` at `:311` already propagates the entry dtype. |
| `inkling2/nvidia/ops/moe_sm90.py:129,145,206,215,218,266,269` | Apply the four fp16 changes from §4.1; keep bf16 SwiGLU and rely on the `_gemm` boundary cast. |
| `inkling2/nvidia/loop.py:60-64,85-94,127-133` | Controller/pair buffers → model dtype; the `torch.bmm(..., out_dtype=float32)` fallback at `:131-132` is already sm75-safe. |
| `inkling2/nvidia/ops/loop.py:49,114` | `dtype=message.dtype` for `pair_rms_norm` / `blend_rms_norm` outputs. |
| `inkling2/nvidia/ops/attention.py`, `attention_sm90.py`, `norm.py` | Ensure `tl.dot` operands are fp16, not bf16; Turing `mma.sync` is native for fp16. `norm.py:57` is already dtype-generic. |
| `inkling2/nvidia/ops/dspark.py:96,105-113,195-199,238-239` | Keep bf16 rounding where it is part of the algorithm (QK-RoPE, softcap, Markov gate) unless validation shows drift; parameterize the pointer dtype from Group A. |

The checkpoint's `mlp_gate_softcap=4.0`, `mlp_up_softcap=25.0` and
`final_logit_softcapping=30.0` suppress fp16 overflow; do not remove them.

### Group D — not needed

Do not port TRT-LLM-gen cubins, FA4/Gluon/tcgen05 kernels, C++ Inkling2 ops,
NVFP4/MXFP8 activation quantizers, sequence parallel, LoRA, or the vision
forward. Keep `--enforce-eager` for Stages 0–3.

---

## 6. Risks the original plan did not cover

1. **64 KiB shared memory per block on T4** (vs 164 KiB on SM80, ~100 KiB on
   SM86/SM89). `linear.py:224` already lowers k-group stages via
   `get_max_shared_memory_bytes()`, but sconv/attention tile sizes and stage
   counts need a dedicated compile/run probe; this is a new failure mode.
2. **e4m3 on sm75.** Triton has no native `fp8e4nv` lowering below sm89. The
   PR description for #69165 describes a software e4m3 path, but the *merged*
   commit has no `ops/e4m3.py` (the PR was simplified before merge), and SM80/86
   are proven while sm75 is not. Validate NVFP4/MXFP8 scale conversions.
3. **Unwired emulation kernels.** `nvfp4_emulation_moe.py` and
   `mxfp8_emulation_moe.py` exist in the full tree but are not referenced by
   inkling2; they are a *plumbing project*, not an existing switch.
4. **Probe evidence quality.** Humming numbers have no local result JSON and
   the pass bar is cosine > 0.95; native7 (`dev247`, capability + sconv patches)
   ended `ready: false`, `exit_code: 1` at `model.py:795` and never reached
   PDL/TMA/MoE/DSpark/memory. Re-run each stage on the HEAD-based fork.
5. **Nightly drift** `dev223 → dev245 → dev247` makes any install-time overlay
   fragile; pin the fork by commit hash.

---

## 7. Fork mechanics and gateway integration

1. Fork at `8c97cff059`, create branch `sm75-inkling`, apply Groups A–C as real
   commits (one commit per group), add `VLLM_SM75_PATCHES.md` listing every
   divergence with group, rationale, and upstream hash.
2. In the gateway repo (`/Users/lopax10/Desktop/Projects/dev/serve`):
   - Add `Config.vllm_source: str | None = None` (git URL + ref). None of this
     exists yet; `Config` currently only knows `vllm_version`, `vllm_nightly_index`
     and `engine_version="nightly"`.
   - `runtime.py::_commands()` uses
     `uv pip install --python <py> --no-cache --torch-backend=auto git+<source>`
     when set, instead of the nightly index branch (`:261-294`).
   - `version_matches()` (`:43-49`) currently returns true for *any* `dev` or
     `0.35.x` wheel; make it compare the recorded pin/commit instead.
   - `inkling-2-mini-vllm` preset (`catalog.py:178`): set `engine_version` to the
     pinned fork ref, keep `dtype="float16"`, TP2, EP, 32k, `--enforce-eager`,
     update `notes`. **It already contains `--speculative-config` DSpark** —
     remove it for Stages 0–2 and add it back only after Stage 3 passes.
   - Keep `qwen3.8-27b-gguf` (llama.cpp serving the Inkling GGUF) as the default
     preset; the vLLM preset stays opt-in.
3. Add tests for the new argv/install path; baseline is 48 tests.

---

## 8. Staged implementation and validation gates

Each stage ends with a 2×T4 probe writing a result JSON, following
`.kaggle-probe-vllm-native7/` as the template. Order matters: the model has
bf16-specific rounding in gate/controller/Markov paths, so fp16 drift must be
measured per stage.

| Stage | Goal | Gate |
|---|---|---|
| 0 | Fix `model.py:795` weight cast first, then capability/dtype guards, sconv profile cache, DSpark PDL gate; boot with `--dtype half` | `/health` ready; one chat completion; no `gdc_*` illegal-instruction error (this is the first failure native7 actually reached). |
| 1 | MoE on Humming with fp16 boundary casts | Re-run `.kaggle-probe-humming` on the fork, keep the result JSON; logits parity (temp 0, short prompt) vs llama.cpp GGUF serving; check softcaps and combine output. |
| 2 | Portable Triton attention; no DSpark in the preset | Prefill and decode logits parity; no KV-dtype rejection; shared-memory/e4m3 probe. |
| 3 | DSpark speculator in fp16 | Acceptance rate > 0; no dtype errors; verify `ops/dspark.py:96` pointer dtype and `:110` PDL; validate `auto` KV dtype under `--dtype half`. |
| 4 | Memory / context | 32k comfortable; 128k probe with actual free-memory reading; if OOM, add fp8/q8 KV or keep the preset at 32k. |
| 5 | Gateway integration | `prepare()` installs the pinned fork; preset boots; tests pass. |

---

## 9. Open questions

1. ~~Humming sm75 numerics~~ — originally marked resolved; **reopened**: the
   probe script exists but its result JSON is missing locally and its pass bar
   is cosine > 0.95. Re-run on the fork and keep a golden test.
2. Does `auto` KV dtype under `--dtype half` yield fp16 KV with DSpark, or
   silently keep bf16 and fail later? The guard at `attention.py:300-301` only
   rejects an *explicit* fp16 KV setting.
3. What is real decode throughput of dequant-in-GEMM MoE on T4? Reference
   points: llama.cpp GGUF ~11.6 tok/s; upstream SM86 Mini ~100 tok/s at TP2.
4. Is 128k context reachable on 2×16 GB with fp16 KV given ~7.5 GiB/rank of
   packed experts and only 64 KiB shared memory per block?
5. Do the unconditional `gluon`/FA4 imports and the e4m3 handling work under
   T4's Triton?

---

## 10. Recommendation

Proceed with the **pinned fork at `8c97cff059`**, keeping the llama.cpp preset as
gateway default. The fork is worth doing because it gives real EP and a
vLLM-native OpenAI endpoint, and because upstream's SM8x enablement already
did the risky kernel work: only capability gates and fp16 numerics remain.

Do **not** merge a runtime patch overlay into `serve/runtime.py`, and do **not**
base the branch on `dev245`. Since upstream now accepts Inkling 2 on SM8x and
the delta is mostly gates + fp16 boundaries, consider upstreaming the sm75
support as a human-owned PR once the fp16 path is proven on T4 (per `AGENTS.md`,
pure code-agent PRs are not allowed). Revisit the llama.cpp `-ot`
expert-placement probe separately, since that path is already verified
end-to-end.
