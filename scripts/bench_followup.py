#!/usr/bin/env python3
"""Follow-up benchmark: DFlash2 + tensor + pinned drafter, and 131k contexts.

The first run showed:
  - MTP + tensor works and is ~1.4x MTP + layer.
  - DFlash2 + tensor crashes in the drafter's can_seq_rm graph.
  - The 131k context was never actually tested with a correct multi-GPU split.

This run tests:
  1. DFlash2 + layer at 131k (does the KV fit, and what does --fit clamp it to?)
  2. DFlash2 + tensor + --spec-draft-device CUDA1/CUDA0 (does pinning the 1.1 GB
     drafter to one card avoid the split-graph assertion?)
  3. The winning draft-device config at 131k.
  4. MTP + tensor and MTP + layer at 131k (does the target KV fit when split?).

Writes /kaggle/working/followup-results.json and a markdown summary.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/kaggle/working/serve")
sys.path.insert(0, str(REPO if REPO.is_dir() else HERE.parent))
sys.path.insert(0, str(HERE))

import bench_kaggle as bk  # noqa: E402

RESULTS = Path("/kaggle/working/followup-results.json")
log = bk.log


def tps(value, key):
    if not isinstance(value, dict):
        return None
    timings = (value.get(key) or {}).get("timings") or {}
    return timings.get("predicted_per_second")


def ctx_slot(value):
    if not isinstance(value, dict):
        return None
    for line in (value.get("log_tail") or "").splitlines():
        if "n_ctx_slot" in line:
            try:
                return line.split("n_ctx_slot = ")[-1].split(",")[0].strip()
            except IndexError:
                return None
    return None


def summarize(results):
    lines = [
        "## Follow-up results",
        "",
        "| config | ctx slot | short | long | long2 | cache_n | status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, stage in results.items():
        if name == "meta":
            continue
        value = stage.get("value")
        if not isinstance(value, dict):
            lines.append(f"| `{name}` | | | | | | {str(stage.get('error',''))[:80]} |")
            continue
        if "error" in value:
            lines.append(
                f"| `{value['tag']}` | {ctx_slot(value)} | | | | | "
                f"CRASH: {value['error'][:100].replace('|', '/')} |"
            )
            continue
        cache_n = ((value.get("long2") or {}).get("timings") or {}).get("cache_n")
        lines.append(
            f"| `{value['tag']}` | {ctx_slot(value)} | {tps(value,'short')} | "
            f"{tps(value,'long')} | {tps(value,'long2')} | {cache_n} | ok |"
        )
    lines.append("")
    lines.append("## Acceptance")
    lines.append("")
    for name, stage in results.items():
        if name == "meta":
            continue
        value = stage.get("value")
        if isinstance(value, dict):
            for line in (value.get("acceptance_lines") or [])[-3:]:
                lines.append(f"- `{value['tag']}`: {line}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--patched",
        action="store_true",
        help="only run the DFlash2 + tensor + pinned-drafter matrix",
    )
    parser.add_argument(
        "--ngram",
        action="store_true",
        help="test n-gram speculation + tensor split (no drafter model)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if Path("/kaggle/working").is_dir():
        os.environ["SERVE_WORK_DIR"] = "/kaggle/working"
    else:
        os.environ.setdefault("SERVE_WORK_DIR", "/tmp/serve-followup")
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    for key in list(os.environ):
        if key.startswith("SERVE_SPEC_") or key in {"SERVE_SPLIT_MODE", "SERVE_TENSOR_SPLIT"}:
            os.environ.pop(key, None)

    from serve import llamacpp
    from serve.catalog import Catalog
    from serve.config import Config
    from serve.manager import download_snapshot
    from serve.runtime import RuntimeManager

    cfg = Config.from_env().ensure()
    results: dict = {"meta": {"started_at": time.time(), "dry_run": args.dry_run}}
    started = time.time()

    if args.dry_run:
        print("dry run ok", flush=True)
        return

    async def prepare_dflash():
        runtime = RuntimeManager(cfg, log)
        await runtime.prepare("llamacpp")
        catalog = Catalog(cfg.custom_models_file)
        spec = catalog.get("qwen3.8-27b-gguf")
        source, local = catalog.source_for(spec, cfg.models_dir)
        if local is None:
            await download_snapshot(
                spec, catalog.download_dir(spec, cfg.models_dir), cfg, log, lambda d, t: None
            )
            source, local = catalog.source_for(spec, cfg.models_dir)
        if catalog.draft_file(spec, cfg.models_dir) is None:
            await download_snapshot(
                spec,
                catalog.draft_dir(spec, cfg.models_dir),
                cfg,
                log,
                lambda d, t: None,
                repo=spec.draft_repo,
                patterns=spec.draft_files,
            )
        return catalog, spec, source, catalog.draft_file(spec, cfg.models_dir)

    def stage(name, fn):
        log.info("=== %s ===", name)
        stage_started = time.time()
        try:
            value = fn()
            results[name] = {
                "ok": True,
                "seconds": round(time.time() - stage_started, 1),
                "value": value,
            }
        except Exception as exc:
            results[name] = {
                "ok": False,
                "seconds": round(time.time() - stage_started, 1),
                "error": str(exc),
                "traceback": traceback.format_exc()[-5000:],
            }
            log.warning("=== %s failed: %s ===", name, exc)
        RESULTS.write_text(json.dumps(results, indent=2))
        try:
            print(summarize(results), flush=True)
        except Exception:
            log.warning("summary failed: %s", traceback.format_exc()[-1000:])

    def finalize():
        results["meta"] = {
            **results.get("meta", {}),
            "finished_at": time.time(),
            "total_seconds": round(time.time() - started, 1),
        }
        RESULTS.write_text(json.dumps(results, indent=2))
        summary = summarize(results)
        (RESULTS.parent / "followup-summary.md").write_text(summary)
        print("\n" + summary, flush=True)
        print(f"\nwrote {RESULTS}", flush=True)

    catalog, dflash, dflash_source, dflash_draft = asyncio.run(prepare_dflash())
    results["meta"]["prepared_at"] = time.time()

    dflash_args = [
        "--spec-type",
        "draft-dflash",
        "--spec-draft-n-max",
        "4",
        "--spec-draft-sampling",
        "probabilistic",
        "--spec-draft-ngl",
        "999",
    ]

    # n-gram speculation needs no drafter model and no target hidden states, so
    # it should work with tensor split. The DFlash2 spec's draft_repo is
    # cleared so build_argv does not pass --model-draft.
    if args.ngram:
        ngram_spec = dataclasses.replace(dflash, draft_repo="")
        for n_max, n_min in ((16, 1), (64, 48)):
            extra = [
                "--spec-type",
                "ngram-mod",
                "--spec-ngram-mod-n-min",
                str(n_min),
                "--spec-ngram-mod-n-max",
                str(n_max),
            ]
            stage(
                f"ngram_mod_tensor_nmax{n_max}_32k",
                lambda extra=extra, n_max=n_max: bk.server_test(
                    cfg,
                    ngram_spec,
                    dflash_source,
                    None,
                    "tensor",
                    f"ngram_mod_tensor_nmax{n_max}_32k",
                    extra,
                    max_model_len=32768,
                ),
            )
        stage(
            "ngram_mapk_tensor_32k",
            lambda: bk.server_test(
                cfg,
                ngram_spec,
                dflash_source,
                None,
                "tensor",
                "ngram_mapk_tensor_32k",
                ["--spec-type", "ngram-map-k"],
                max_model_len=32768,
            ),
        )
        stage(
            "ngram_mod_tensor_nmax64_32k_temp08",
            lambda: bk.server_test(
                cfg,
                ngram_spec,
                dflash_source,
                None,
                "tensor",
                "ngram_mod_tensor_nmax64_32k_temp08",
                ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64"],
                max_model_len=32768,
                temperature=None,
            ),
        )
        stage(
            "ngram_mod_tensor_nmax64_131k",
            lambda: bk.server_test(
                cfg,
                ngram_spec,
                dflash_source,
                None,
                "tensor",
                "ngram_mod_tensor_nmax64_131k",
                ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64"],
                max_model_len=131072,
                temperature=0.0,
            ),
        )
        stage(
            "ngram_mod_tensor_nmax64_131k_temp08",
            lambda: bk.server_test(
                cfg,
                ngram_spec,
                dflash_source,
                None,
                "tensor",
                "ngram_mod_tensor_nmax64_131k_temp08",
                ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64"],
                max_model_len=131072,
                temperature=None,
            ),
        )
        finalize()
        return

    # Patching llama.cpp should make the drafter load with layer split instead of
    # inheriting the target's tensor split. Test both pinned devices, then the
    # winner at 131k.
    if args.patched:
        patched_dev = None
        for dev in ("CUDA1", "CUDA0"):
            tag = dev.lower()
            stage(
                f"patched_dflash_tensor_draft_{tag}",
                lambda dev=dev, tag=tag: bk.server_test(
                    cfg,
                    dflash,
                    dflash_source,
                    dflash_draft,
                    "tensor",
                    f"patched_dflash_tensor_draft_{tag}",
                    dflash_args + ["--spec-draft-device", dev],
                    max_model_len=32768,
                ),
            )
            value = results.get(f"patched_dflash_tensor_draft_{tag}", {}).get("value")
            if isinstance(value, dict) and "error" not in value:
                patched_dev = dev
                break
        if patched_dev:
            tag = patched_dev.lower()
            stage(
                f"patched_dflash_tensor_draft_{tag}_131k",
                lambda dev=patched_dev, tag=tag: bk.server_test(
                    cfg,
                    dflash,
                    dflash_source,
                    dflash_draft,
                    "tensor",
                    f"patched_dflash_tensor_draft_{tag}_131k",
                    dflash_args + ["--spec-draft-device", dev],
                    max_model_len=131072,
                ),
            )
        finalize()
        return

    # 1. Current uncensored path at 131k. Layer mode can auto-fit; report the
    # actual n_ctx_slot so we know whether 131072 survived.
    stage(
        "dflash_layer_131k",
        lambda: bk.server_test(
            cfg,
            dflash,
            dflash_source,
            dflash_draft,
            "layer",
            "dflash_layer_131k",
            dflash_args,
            max_model_len=131072,
        ),
    )

    # 2. Pin the drafter to one card. The target stays tensor-split.
    working_dev = None
    for dev in ("CUDA1", "CUDA0"):
        tag = dev.lower()
        stage(
            f"dflash_tensor_draft_{tag}",
            lambda dev=dev, tag=tag: bk.server_test(
                cfg,
                dflash,
                dflash_source,
                dflash_draft,
                "tensor",
                f"dflash_tensor_draft_{tag}",
                dflash_args + ["--spec-draft-device", dev],
                max_model_len=32768,
            ),
        )
        value = results.get(f"dflash_tensor_draft_{tag}", {}).get("value")
        if isinstance(value, dict) and "error" not in value:
            working_dev = dev
            break

    # 3. If pinning worked, confirm it holds at 131k.
    if working_dev:
        tag = working_dev.lower()
        stage(
            f"dflash_tensor_draft_{tag}_131k",
            lambda dev=working_dev, tag=tag: bk.server_test(
                cfg,
                dflash,
                dflash_source,
                dflash_draft,
                "tensor",
                f"dflash_tensor_draft_{tag}_131k",
                dflash_args + ["--spec-draft-device", dev],
                max_model_len=131072,
            ),
        )

    # 4. Swap to MTP and test 131k with both split modes.
    def swap_to_mtp():
        shutil.rmtree(catalog.download_dir(dflash, cfg.models_dir), ignore_errors=True)
        mtp = catalog.get("qwen3.8-27b-mtp")
        dest = catalog.download_dir(mtp, cfg.models_dir)
        log.info("downloading MTP to %s", dest)
        asyncio.run(download_snapshot(mtp, dest, cfg, log, lambda d, t: None))
        source, local = catalog.source_for(mtp, cfg.models_dir)
        if local is None:
            raise RuntimeError("MTP download finished but no checkpoint found")
        return source

    stage("swap_mtp", swap_to_mtp)
    mtp = catalog.get("qwen3.8-27b-mtp")
    mtp_source = catalog.source_for(mtp, cfg.models_dir)[0]
    mtp_args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]

    stage(
        "mtp_tensor_131k",
        lambda: bk.server_test(
            cfg, mtp, mtp_source, None, "tensor", "mtp_tensor_131k", mtp_args,
            max_model_len=131072,
        ),
    )
    stage(
        "mtp_layer_131k",
        lambda: bk.server_test(
            cfg, mtp, mtp_source, None, "layer", "mtp_layer_131k", mtp_args,
            max_model_len=131072,
        ),
    )

    finalize()


if __name__ == "__main__":
    main()