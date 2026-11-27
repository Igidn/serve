from __future__ import annotations

import asyncio
import logging
import os
import platform
import signal
import sys
import threading
from collections.abc import Callable

from .catalog import Catalog
from .config import Config
from .gpu import driver_version, gpus
from .idle import IdleWatchdog
from .manager import ModelManager
from .relay_client import RelayClient
from .runtime import RuntimeManager

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(cfg: Config) -> None:
    fmt = logging.Formatter(LOG_FORMAT)
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(fmt)
    file = logging.FileHandler(cfg.logs_dir / "app.log")
    file.setFormatter(fmt)
    root = logging.getLogger()
    root.handlers[:] = [stream, file]
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore", "uvicorn.error", "uvicorn.access", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class RelayNode:
    """The relay client, on its own thread and event loop.

    The main loop loads the model, runs the watchdog and serves the engine.
    Under load it can be busy for hundreds of milliseconds at a time, which
    is enough to miss the WebSocket's ping budget and get the node dropped by
    the Pi. Keeping the socket on a private loop means request traffic can
    never delay its keepalive; the manager callbacks are marshalled back.
    """

    def __init__(
        self,
        cfg: Config,
        log: logging.Logger,
        on_open: Callable[[], None],
        on_close: Callable[[], None],
    ):
        self.cfg = cfg
        self.log = log
        self._on_open = on_open
        self._on_close = on_close
        self._main_loop = asyncio.get_running_loop()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run, name="serve-relay", daemon=True
        )
        self._client: RelayClient | None = None
        self._ready = threading.Event()

    def start(self) -> None:
        self._thread.start()
        # The client is constructed on its own loop; wait so stop() cannot
        # race the first connect.
        if not self._ready.wait(timeout=30):
            raise RuntimeError("the relay thread did not start")

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._client = RelayClient(
            self.cfg,
            self.log,
            on_open=lambda: self._main_loop.call_soon_threadsafe(self._on_open),
            on_close=lambda: self._main_loop.call_soon_threadsafe(self._on_close),
        )
        # start() creates a task, so it needs the loop to be running.
        self._loop.run_until_complete(self._start())
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            self._loop.close()

    async def _start(self) -> None:
        assert self._client is not None
        self._client.start()

    async def stop(self) -> None:
        client, self._client = self._client, None
        if client is not None and self._loop.is_running():
            try:
                await asyncio.wrap_future(
                    asyncio.run_coroutine_threadsafe(client.stop(), self._loop)
                )
            except Exception as exc:
                self.log.warning("error stopping the relay: %s", exc)
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._loop.stop)
            await asyncio.to_thread(self._thread.join, 10)


async def run(cfg: Config) -> None:
    log = logging.getLogger("serve")
    catalog = Catalog(cfg.custom_models_file)
    runtime = RuntimeManager(cfg, logging.getLogger("serve.runtime"))
    manager = ModelManager(cfg, catalog, runtime, logging.getLogger("serve.engine"))
    relay = RelayNode(
        cfg,
        logging.getLogger("serve.relay"),
        on_open=manager.request_started,
        on_close=manager.request_finished,
    )
    stop = asyncio.Event()

    async def shutdown(reason: str) -> None:
        if stop.is_set():
            return
        log.warning("shutting down: %s", reason)
        try:
            await manager.shutdown()
        except Exception as exc:
            log.warning("error stopping the engine: %s", exc)
        try:
            await relay.stop()
        except Exception as exc:
            log.warning("error stopping the relay: %s", exc)
        stop.set()
        if cfg.allow_exit:
            # Let the engine flush its log, then end the Kaggle run so the GPU
            # stops being billed.
            await asyncio.sleep(1.0)
            os._exit(0)

    watchdog = IdleWatchdog(manager, shutdown, logging.getLogger("serve.idle"))

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(shutdown("signal")))
        except NotImplementedError:  # pragma: no cover - non-Unix
            pass

    log.info("serve node starting: python=%s root=%s", platform.python_version(), cfg.root)
    cards = gpus()
    log.info(
        "gpus=%s driver=%s",
        ", ".join(f"{g['name']} ({g['memory_total_mb']} MB)" for g in cards) or "none",
        driver_version() or "unknown",
    )
    log.info(
        "model=%s relay=%s idle timeout=%ss exit_on_idle=%s",
        cfg.model_key,
        cfg.relay_url,
        int(cfg.idle_timeout),
        cfg.allow_exit,
    )

    watchdog.start()
    try:
        log.info("installing llama.cpp and downloading %s", cfg.model_key)
        await manager.load_and_wait(cfg.model_key)
        log.info("model ready; connecting to the raspi relay")
        relay.start()
        await stop.wait()
    finally:
        await watchdog.stop()
        await relay.stop()
        await manager.shutdown()


def main() -> None:
    cfg = Config.from_env().ensure()
    # Keep Hugging Face metadata on the working disk instead of the home disk.
    os.environ.setdefault("HF_HOME", str(cfg.hf_home))
    setup_logging(cfg)
    asyncio.run(run(cfg))


if __name__ == "__main__":
    main()
