#!/usr/bin/env python3
"""One-shot benchmark for the serve T4 presets.

Runs on the Kaggle node and measures the things that decide whether a custom
engine is worth writing:

  - llama-bench: layer vs tensor vs row split, at 0 / 32k / 64k depth
  - llama-bench: f16 vs q8_0 K/V cache
  - llama-server: DFlash2 spec decode on layer and (attempted) tensor
  - llama-server: native MTP spec decode on layer and tensor
  - llama-server: prompt-cache reuse on a repeated long prompt

Writes /kaggle/working/bench-results.json and prints a markdown summary.
Every stage is isolated; one failure does not abort the run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_URL = "https://github.com/Igidn/serve.git"
BRANCH = "main"
WORK = Path("/kaggle/working/serve")
RESULTS = Path("/kaggle/working/bench-results.json")
PORT = 8001

SHORT_PROMPT = (
    "Write a Python function that returns the nth Fibonacci number, "
    "with a short explanation of the approach."
)
# ~17k tokens after tokenisation; enough to make prefill and KV traffic matter.
LONG_PROMPT = "The quick brown fox jumps over the lazy dog. " * 1500

log = logging.getLogger("bench")


# ---------------------------------------------------------------------------
# process helpers


def sh(argv, **kw):
    print("+", " ".join(str(a) for a in argv), flush=True)
    return subprocess.run([str(a) for a in argv], **kw)


def clone() -> None:
    if (WORK / ".git").is_dir():
        sh(["git", "-C", str(WORK), "fetch", "--depth", "1", "origin", BRANCH], check=True)
        sh(["git", "-C", str(WORK), "reset", "--hard", f"origin/{BRANCH}"], check=True)
    else:
        sh(["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(WORK)], check=True)


def find_bin(cfg, name: str) -> Path | None:
    from serve import llamacpp

    root = llamacpp.install_dir(cfg)
    if not root.is_dir():
        return None
    for path in sorted(root.rglob(name)):
        try:
            if path.is_file() and os.access(path, os.X_OK):
                return path
        except OSError:
            continue
    return None


def extract_json(text: str):
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except ValueError:
        return None


def bench_rows(rows) -> dict:
    out = {}
    for row in rows or []:
        if row.get("n_gen") == 128:
            out["tg128"] = row
        elif row.get("n_gen") == 0 and row.get("n_prompt") == 512:
            out["pp512"] = row
    return out


# ---------------------------------------------------------------------------
# llama-bench


def run_bench(bench_bin, model, tag, extra, env, timeout=3600):
    cmd = [
        str(bench_bin),
        "-m",
        str(model),
        "-ngl",
        "999",
        "-p",
        "512",
        "-n",
        "128",
        "-r",
        "3",
        "-o",
        "json",
        *extra,
    ]
    print("+", " ".join(cmd), flush=True)
    started = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        out, err, code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        code = -1
    elapsed = time.time() - started
    if out:
        print(out[-1200:], flush=True)
    if code != 0 and err:
        print("STDERR:", err[-2200:], flush=True)
    return {
        "tag": tag,
        "cmd": cmd,
        "returncode": code,
        "seconds": round(elapsed, 2),
        "rows": extract_json(out),
        "stdout_tail": out[-3000:],
        "stderr_tail": err[-3000:],
    }


def stage_bench(cfg, bench_bin, label, source):
    from serve.catalog import llamacpp_checkpoint
    from serve import llamacpp

    model, _ = llamacpp_checkpoint(Path(source))
    if model is None:
        raise RuntimeError(f"no .gguf weights under {source}")

    results = []
    base = ["-fa", "on", "-ctk", "f16", "-ctv", "f16"]
    splits = [
        ("layer", ["-sm", "layer", "-ts", "1/1"], False),
        ("tensor", ["-sm", "tensor", "-ts", "1/1"], True),
        ("row", ["-sm", "row", "-ts", "1/1"], True),
    ]
    tensor_p2p = True

    for split, extra, p2p in splits:
        for depth in (0, 32768, 65536):
            use_p2p = p2p and (split != "tensor" or tensor_p2p)
            env = dict(os.environ)
            env.update(llamacpp.runtime_env(cfg))
            if use_p2p:
                env["GGML_CUDA_P2P"] = "1"
            tag = f"{label}_{split}_d{depth}"
            result = run_bench(bench_bin, model, tag, extra + ["-d", str(depth)] + base, env)
            results.append(result)
            if split == "tensor" and depth == 0 and result["returncode"] != 0 and use_p2p:
                log.warning("tensor d0 failed with P2P; remaining tensor runs use P2P=0")
                tensor_p2p = False

    # KV cache type probes. These often error or fall back on Turing; record it.
    for tag, ctk, ctv in (
        (f"{label}_layer_vq8_d0", "f16", "q8_0"),
        (f"{label}_layer_q8k_d0", "q8_0", "f16"),
    ):
        env = dict(os.environ)
        env.update(llamacpp.runtime_env(cfg))
        result = run_bench(
            bench_bin,
            model,
            tag,
            ["-sm", "layer", "-ts", "1/1", "-d", "0", "-fa", "on", "-ctk", ctk, "-ctv", ctv],
            env,
        )
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# llama-server


def start_server(argv, log_path: Path, env, timeout=1200):
    import httpx

    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "wb")
    proc = subprocess.Popen(
        [str(a) for a in argv],
        stdout=handle,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            handle.flush()
            text = log_path.read_text(errors="replace")
            raise RuntimeError(f"server exited {proc.returncode}: {text[-4000:]}")
        try:
            response = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=3)
            if response.status_code < 500:
                return proc, handle
        except Exception:
            pass
        time.sleep(2)
    stop_server(proc, handle)
    raise RuntimeError(
        "server did not become healthy: " + log_path.read_text(errors="replace")[-4000:]
    )


def stop_server(proc, handle) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            log.warning("server pid=%s ignored SIGTERM; killing", proc.pid)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    try:
        handle.close()
    except OSError:
        pass


def chat(model_key: str, prompt: str, max_tokens=128, timeout=1800, temperature=0.0):
    import httpx

    payload = {
        "model": model_key,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature is not None:
        payload["temperature"] = temperature
    started = time.time()
    response = httpx.post(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", json=payload, timeout=timeout
    )
    wall = time.time() - started
    try:
        data = response.json()
    except ValueError:
        return {"status": response.status_code, "wall_s": round(wall, 3), "text": response.text[:500]}

    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    decode_fallback = None
    if not timings and usage.get("completion_tokens") and wall > 0:
        decode_fallback = round(usage["completion_tokens"] / wall, 2)
    return {
        "status": response.status_code,
        "wall_s": round(wall, 3),
        "timings": timings,
        "usage": usage,
        "decode_tps_fallback": decode_fallback,
        "error": data.get("error"),
        "text": (data.get("choices") or [{}])[0].get("message", {}).get("content", "")[:200],
    }


def server_test(
    cfg,
    spec,
    source,
    draft,
    split_mode,
    tag,
    extra_args,
    cache_reuse=0,
    p2p=True,
    max_model_len=32768,
    temperature=0.0,
):
    from serve.catalog import build_argv
    from serve import llamacpp

    tuned = dataclasses.replace(
        spec,
        split_mode=split_mode,
        max_model_len=max_model_len,
        extra_args=list(extra_args),
    )
    argv = build_argv(tuned, source, PORT, state_dir=cfg.state_dir, draft=draft)
    if cache_reuse:
        argv += ["--cache-reuse", str(cache_reuse)]

    env = dict(os.environ)
    env.update(llamacpp.runtime_env(cfg))
    if p2p:
        env["GGML_CUDA_P2P"] = "1"

    log_path = cfg.logs_dir / f"bench-server-{tag}.log"
    try:
        proc, handle = start_server(argv, log_path, env)
    except Exception as exc:
        message = str(exc)
        if p2p and split_mode in {"tensor", "row"}:
            log.warning("server failed with P2P; retrying without: %s", message[-400:])
            return server_test(
                cfg,
                spec,
                source,
                draft,
                split_mode,
                tag + "_nop2p",
                extra_args,
                cache_reuse,
                p2p=False,
                max_model_len=max_model_len,
                temperature=temperature,
            )
        return {
            "tag": tag,
            "split_mode": split_mode,
            "argv": argv,
            "error": message[-5000:],
            "log_tail": log_path.read_text(errors="replace")[-4000:] if log_path.exists() else "",
        }

    try:
        short = chat(spec.key, SHORT_PROMPT, 128, temperature=temperature)
        long = chat(spec.key, LONG_PROMPT, 128, temperature=temperature)
        long2 = chat(spec.key, LONG_PROMPT, 128, temperature=temperature)
        tail = log_path.read_text(errors="replace")[-6000:]
        acceptance = [
            line
            for line in tail.splitlines()
            if "draft acceptance" in line.lower() or "mean len" in line.lower()
        ]
        return {
            "tag": tag,
            "split_mode": split_mode,
            "argv": argv,
            "short": short,
            "long": long,
            "long2": long2,
            "acceptance_lines": acceptance[-20:],
            "log_tail": tail,
        }
    finally:
        stop_server(proc, handle)


# ---------------------------------------------------------------------------
# report


def tg(row):
    if not row:
        return None
    return row.get("avg_ts")


def pp(row):
    if not row:
        return None
    return row.get("avg_ts")


def summarize(results: dict) -> str:
    lines = []
    lines.append("## llama-bench (target only, no drafter)")
    lines.append("")
    lines.append("| config | tg128 | pp512 | rc |")
    lines.append("|---|---:|---:|---:|")
    for name, stage in results.items():
        if not stage.get("ok"):
            continue
        value = stage.get("value")
        if not isinstance(value, list):
            continue
        for item in value:
            rows = bench_rows(item.get("rows"))
            lines.append(
                f"| `{item['tag']}` | {tg(rows.get('tg128')) or ''} | "
                f"{pp(rows.get('pp512')) or ''} | {item['returncode']} |"
            )
    lines.append("")
    lines.append("## llama-server")
    lines.append("")
    lines.append("| config | short decode | long decode | long2 decode | cache_n |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, stage in results.items():
        if not stage.get("ok"):
            continue
        value = stage.get("value")
        if not isinstance(value, dict) or "error" in value:
            continue
        for key in ("short", "long", "long2"):
            timings = value.get(key, {}).get("timings") or {}
            value.setdefault("_flat", {})[key] = timings.get("predicted_per_second")
        flat = value.get("_flat", {})
        cache_n = (value.get("long2", {}).get("timings") or {}).get("cache_n")
        lines.append(
            f"| `{value['tag']}` | {flat.get('short')} | {flat.get('long')} | "
            f"{flat.get('long2')} | {cache_n} |"
        )
    lines.append("")
    lines.append("## Acceptance lines")
    lines.append("")
    for name, stage in results.items():
        if not stage.get("ok"):
            continue
        value = stage.get("value")
        if isinstance(value, dict):
            for line in value.get("acceptance_lines", []):
                lines.append(f"- `{value['tag']}`: {line}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print commands without running")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if Path("/kaggle/working").is_dir():
        os.environ["SERVE_WORK_DIR"] = "/kaggle/working"
    else:
        os.environ.setdefault("SERVE_WORK_DIR", "/tmp/serve-bench")
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    for key in list(os.environ):
        if key.startswith("SERVE_SPEC_") or key in {"SERVE_SPLIT_MODE", "SERVE_TENSOR_SPLIT"}:
            os.environ.pop(key, None)

    if not args.dry_run:
        clone()
        sh(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--quiet",
                "-r",
                str(WORK / "requirements.txt"),
            ],
            check=True,
        )

    sys.path.insert(0, str(WORK if WORK.is_dir() else Path(__file__).resolve().parent.parent))
    import asyncio

    from serve import llamacpp
    from serve.catalog import Catalog, build_argv
    from serve.config import Config
    from serve.manager import download_snapshot
    from serve.runtime import RuntimeManager

    cfg = Config.from_env().ensure()
    results: dict = {"meta": {"started_at": time.time(), "dry_run": args.dry_run}}
    started = time.time()

    if args.dry_run:
        fake_bin = cfg.state_dir / "runtime" / "llamacpp" / "fake" / "llama-server"
        fake_bin.parent.mkdir(parents=True, exist_ok=True)
        fake_bin.write_text("#!/bin/sh\n")
        fake_bin.chmod(0o755)
        fake = Path("/tmp/serve-bench-fake")
        fake.mkdir(parents=True, exist_ok=True)
        (fake / "model.gguf").write_bytes(b"0" * 1024)
        (fake / "draft.gguf").write_bytes(b"0" * 1024)
        catalog = Catalog(cfg.custom_models_file)
        for spec in (catalog.get("qwen3.8-27b-gguf"), catalog.get("qwen3.8-27b-mtp")):
            argv = build_argv(
                dataclasses.replace(spec, max_model_len=32768),
                str(fake),
                PORT,
                state_dir=cfg.state_dir,
                draft=str(fake / "draft.gguf") if spec.draft_repo else None,
            )
            print("+", " ".join(argv), flush=True)
        print("dry run ok", flush=True)
        return

    async def prepare() -> tuple[Config, Catalog, object, object, object]:
        runtime = RuntimeManager(cfg, log)
        await runtime.prepare("llamacpp")
        catalog = Catalog(cfg.custom_models_file)
        dflash = catalog.get("qwen3.8-27b-gguf")
        source, local = catalog.source_for(dflash, cfg.models_dir)
        if local is None:
            dest = catalog.download_dir(dflash, cfg.models_dir)
            log.info("downloading DFlash2 target to %s", dest)
            await download_snapshot(dflash, dest, cfg, log, lambda done, total: None)
            source, local = catalog.source_for(dflash, cfg.models_dir)
        if catalog.draft_file(dflash, cfg.models_dir) is None:
            log.info("downloading DFlash2 drafter")
            await download_snapshot(
                dflash,
                catalog.draft_dir(dflash, cfg.models_dir),
                cfg,
                log,
                lambda done, total: None,
                repo=dflash.draft_repo,
                patterns=dflash.draft_files,
            )
        return cfg, catalog, dflash, runtime, source

    cfg, catalog, dflash, runtime, dflash_source = asyncio.run(prepare())
    results["meta"]["prepared_at"] = time.time()

    bench_bin = find_bin(cfg, "llama-bench")
    server_bin = find_bin(cfg, "llama-server")
    if bench_bin is None:
        raise RuntimeError("llama-bench is missing from the llama.cpp archive")
    if server_bin is None:
        raise RuntimeError("llama-server is missing from the llama.cpp archive")
    results["meta"]["llama_bench"] = str(bench_bin)
    results["meta"]["llama_server"] = str(server_bin)
    results["meta"]["gpus"] = __import__("serve.gpu", fromlist=["gpus"]).gpus()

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
            log.info("=== %s done in %.1fs ===", name, time.time() - stage_started)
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

    # -- DFlash2 ------------------------------------------------------------
    stage("bench_dflash", lambda: stage_bench(cfg, bench_bin, "dflash", dflash_source))
    dflash_draft = catalog.draft_file(dflash, cfg.models_dir)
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
    stage(
        "server_dflash_layer",
        lambda: server_test(
            cfg, dflash, dflash_source, dflash_draft, "layer", "dflash_layer", dflash_args
        ),
    )
    stage(
        "server_dflash_tensor",
        lambda: server_test(
            cfg, dflash, dflash_source, dflash_draft, "tensor", "dflash_tensor", dflash_args
        ),
    )

    # -- swap to MTP --------------------------------------------------------
    def swap_to_mtp():
        shutil.rmtree(catalog.download_dir(dflash, cfg.models_dir), ignore_errors=True)
        mtp = catalog.get("qwen3.8-27b-mtp")
        dest = catalog.download_dir(mtp, cfg.models_dir)
        log.info("downloading MTP target to %s", dest)
        asyncio.run(download_snapshot(mtp, dest, cfg, log, lambda done, total: None))
        source, local = catalog.source_for(mtp, cfg.models_dir)
        if local is None:
            raise RuntimeError("MTP download finished but no checkpoint was found")
        return mtp, source

    def swap_and_report():
        mtp, mtp_source = swap_to_mtp()
        results["meta"]["mtp_source"] = str(mtp_source)
        return mtp_source

    stage("swap_mtp", swap_and_report)
    mtp = catalog.get("qwen3.8-27b-mtp")
    mtp_source = catalog.source_for(mtp, cfg.models_dir)[0]

    stage("bench_mtp", lambda: stage_bench(cfg, bench_bin, "mtp", mtp_source))
    mtp_args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    stage(
        "server_mtp_layer",
        lambda: server_test(cfg, mtp, mtp_source, None, "layer", "mtp_layer", mtp_args),
    )
    stage(
        "server_mtp_tensor",
        lambda: server_test(cfg, mtp, mtp_source, None, "tensor", "mtp_tensor", mtp_args),
    )
    stage(
        "server_mtp_tensor_cache",
        lambda: server_test(
            cfg,
            mtp,
            mtp_source,
            None,
            "tensor",
            "mtp_tensor_cache",
            mtp_args,
            cache_reuse=256,
        ),
    )

    # -- report -------------------------------------------------------------
    results["meta"] = {
        **results.get("meta", {}),
        "finished_at": time.time(),
        "total_seconds": round(time.time() - started, 1),
    }
    RESULTS.write_text(json.dumps(results, indent=2))
    summary = summarize(results)
    (RESULTS.parent / "bench-summary.md").write_text(summary)
    print("\n" + summary, flush=True)
    print(f"\nwrote {RESULTS}", flush=True)


if __name__ == "__main__":
    main()