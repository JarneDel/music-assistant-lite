"""
Short-lived subprocess worker client and binary RPC loop for ML inference.

Isolating ML runtimes (ONNX Runtime, PyTorch, librosa) in an on-demand worker
subprocess ensures:
  1. Zero ML libraries, model weights, or BLAS/OpenMP threadpools are ever loaded
     into the main Music Assistant process.
  2. When ``AudioAnalysisProvider._free_models()`` runs after idle, terminating
     the worker returns 100% of its RAM, shared libraries, and threads to the OS.

Framing protocol (stdin/stdout):
  - 4-byte big-endian uint32 ``header_len``
  - ``header_len`` bytes of UTF-8 JSON:
      ``{"cmd": str, "payload": dict, "arrays": [{"name": str, "dtype": str, "shape": [...], "nbytes": int}]}``
  - Raw C-contiguous bytes for each entry in ``arrays``, in order.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import struct
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

LOGGER = logging.getLogger(__name__)

_HEADER_STRUCT = struct.Struct(">I")
_MAX_HEADER_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap

type WorkerHandler = Callable[
    [dict[str, Any], dict[str, npt.NDArray[Any]]],
    tuple[dict[str, Any], dict[str, npt.NDArray[Any]]] | dict[str, Any] | None,
]


def _encode_frame(
    meta: dict[str, Any],
    arrays: dict[str, npt.NDArray[Any]] | None = None,
) -> tuple[bytes, list[bytes]]:
    """Serialize metadata and numpy arrays into header + raw payload chunks."""
    array_specs: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    if arrays:
        for name, arr in arrays.items():
            contig = np.ascontiguousarray(arr)
            raw = contig.tobytes()
            array_specs.append(
                {
                    "name": name,
                    "dtype": str(contig.dtype),
                    "shape": list(contig.shape),
                    "nbytes": len(raw),
                }
            )
            chunks.append(raw)
    envelope = {**meta, "arrays": array_specs}
    header_bytes = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
    return _HEADER_STRUCT.pack(len(header_bytes)) + header_bytes, chunks


def _decode_arrays(
    specs: list[dict[str, Any]],
    read_exact: Callable[[int], bytes],
) -> dict[str, npt.NDArray[Any]]:
    """Read raw array payloads synchronously from a stream."""
    out: dict[str, npt.NDArray[Any]] = {}
    for spec in specs:
        nbytes = int(spec["nbytes"])
        raw = read_exact(nbytes) if nbytes else b""
        arr: npt.NDArray[Any] = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(
            tuple(spec["shape"])
        )
        # Copy so callers receive a writable numpy array
        out[spec["name"]] = arr.copy()
    return out


class MLWorkerError(RuntimeError):
    """Raised when an ML worker subprocess fails or returns an error."""


class MLWorkerClient:
    """Async client managing a single short-lived ML inference subprocess."""

    def __init__(
        self,
        worker_module: str,
        *,
        env_overrides: dict[str, str] | None = None,
        call_timeout: float = 300.0,
    ) -> None:
        """
        Initialize the worker client.

        :param worker_module: Python module path invoked via ``python -m <worker_module>``.
        :param env_overrides: Extra environment variables (e.g. thread caps, cache paths).
        :param call_timeout: Default per-RPC timeout in seconds.
        """
        self._worker_module = worker_module
        self._env_overrides = env_overrides or {}
        self._call_timeout = call_timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._io_lock = asyncio.Lock()
        self._reap_tasks: set[asyncio.Task[None]] = set()

    @property
    def is_running(self) -> bool:
        """Return True if the worker subprocess is currently alive."""
        return self._proc is not None and self._proc.returncode is None

    @property
    def pid(self) -> int | None:
        """Return the worker PID if running, else None."""
        return self._proc.pid if self.is_running and self._proc is not None else None

    async def start(self) -> None:
        """Spawn the worker subprocess if it is not already running."""
        async with self._io_lock:
            await self._ensure_started_locked()

    async def _ensure_started_locked(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        env = os.environ.copy()
        # Cap native BLAS/OpenMP pools unless caller overrides them
        for var in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            env.setdefault(var, "2")
        env.update(self._env_overrides)

        # Resolve module to direct script path when possible so the worker does not
        # execute heavy parent package __init__.py files (e.g. providers/*/__init__.py).
        worker_cmd = [sys.executable, "-m", self._worker_module]
        parts = self._worker_module.split(".")
        if parts[0] == "music_assistant":
            pkg_root = Path(__file__).resolve().parents[1]
            candidate = pkg_root.joinpath(*parts[1:]).with_suffix(".py")
            if candidate.is_file():
                worker_cmd = [sys.executable, str(candidate)]

        self._proc = await asyncio.create_subprocess_exec(
            *worker_cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            limit=64 * 1024 * 1024,
        )
        LOGGER.debug("Spawned ML worker %s (pid=%s)", self._worker_module, self._proc.pid)

    async def call(
        self,
        cmd: str,
        payload: dict[str, Any] | None = None,
        arrays: dict[str, npt.NDArray[Any]] | None = None,
        *,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
        """Send an RPC command to the worker and return ``(payload, arrays)``."""
        effective_timeout = self._call_timeout if timeout is None else timeout
        async with self._io_lock:
            await self._ensure_started_locked()
            proc = self._proc
            assert proc is not None
            assert proc.stdin is not None
            assert proc.stdout is not None

            header, chunks = _encode_frame({"cmd": cmd, "payload": payload or {}}, arrays)
            try:
                proc.stdin.write(header)
                for chunk in chunks:
                    proc.stdin.write(chunk)
                await asyncio.wait_for(proc.stdin.drain(), timeout=effective_timeout)

                len_bytes = await asyncio.wait_for(
                    proc.stdout.readexactly(_HEADER_STRUCT.size),
                    timeout=effective_timeout,
                )
                (resp_header_len,) = _HEADER_STRUCT.unpack(len_bytes)
                if resp_header_len > _MAX_HEADER_BYTES:
                    raise MLWorkerError(f"Worker header too large: {resp_header_len}")
                resp_header_bytes = await asyncio.wait_for(
                    proc.stdout.readexactly(resp_header_len),
                    timeout=effective_timeout,
                )
                resp_meta = json.loads(resp_header_bytes.decode("utf-8"))

                resp_arrays: dict[str, npt.NDArray[Any]] = {}
                for spec in resp_meta.get("arrays", []):
                    nbytes = int(spec["nbytes"])
                    raw = (
                        await asyncio.wait_for(
                            proc.stdout.readexactly(nbytes),
                            timeout=effective_timeout,
                        )
                        if nbytes
                        else b""
                    )
                    arr: npt.NDArray[Any] = np.frombuffer(
                        raw, dtype=np.dtype(spec["dtype"])
                    ).reshape(tuple(spec["shape"]))
                    resp_arrays[spec["name"]] = arr.copy()
            except (asyncio.IncompleteReadError, BrokenPipeError, ConnectionResetError, TimeoutError) as err:
                stderr_tail = await self._terminate_and_read_stderr(proc)
                self._proc = None
                raise MLWorkerError(
                    f"ML worker {self._worker_module} failed during '{cmd}': {err}"
                    + (f" | stderr: {stderr_tail}" if stderr_tail else "")
                ) from err

            if not resp_meta.get("ok", False):
                err_msg = resp_meta.get("error", "unknown worker error")
                raise MLWorkerError(f"ML worker {self._worker_module} '{cmd}' error: {err_msg}")

            return resp_meta.get("payload", {}), resp_arrays

    async def _terminate_and_read_stderr(self, proc: asyncio.subprocess.Process) -> str:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
        if proc.stderr is not None:
            with contextlib.suppress(Exception):
                data = await asyncio.wait_for(proc.stderr.read(4096), timeout=0.5)
                return data.decode("utf-8", errors="replace").strip()
        return ""

    async def stop(self) -> None:
        """Gracefully shut down and reap the worker subprocess."""
        async with self._io_lock:
            proc = self._proc
            self._proc = None
            if proc is None or proc.returncode is not None:
                return
            if proc.stdin is not None:
                with contextlib.suppress(Exception):
                    header, _ = _encode_frame({"cmd": "shutdown", "payload": {}})
                    proc.stdin.write(header)
                    await asyncio.wait_for(proc.stdin.drain(), timeout=1.0)
                    proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        await proc.wait()
            LOGGER.debug("Stopped ML worker %s (pid=%s)", self._worker_module, proc.pid)

    def stop_nowait(self) -> None:
        """
        Terminate the worker subprocess synchronously (for sync ``_free_models()``).

        Closing stdin triggers EOF in the worker loop; terminate() ensures immediate
        reclaim even if the worker is idle or blocked.
        """
        proc = self._proc
        self._proc = None
        if proc is None or proc.returncode is not None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            loop = asyncio.get_running_loop()
            reap_task = loop.create_task(self._reap_proc(proc))
            self._reap_tasks.add(reap_task)
            reap_task.add_done_callback(self._reap_tasks.discard)
        except RuntimeError:
            pass

    @staticmethod
    async def _reap_proc(proc: asyncio.subprocess.Process) -> None:
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()


def run_worker_loop(  # noqa: PLR0915
    handlers: dict[str, WorkerHandler],
    *,
    idle_timeout: float | None = None,
) -> None:
    """
    Run the synchronous binary RPC server loop inside a worker subprocess.

    Redirects Python's ``sys.stdout`` to ``sys.stderr`` so stray print statements
    from ML libraries never corrupt the binary protocol on file descriptor 1.
    """
    # Duplicate raw fd 1 for binary protocol writes, then point fd 1 -> fd 2
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    in_stream = sys.stdin.buffer
    out_stream = os.fdopen(proto_fd, "wb", buffering=0)

    def read_exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = in_stream.read(n - len(buf))
            if not chunk:
                raise EOFError("stdin closed")
            buf.extend(chunk)
        return bytes(buf)

    watchdog_timer: threading.Timer | None = None

    def reset_watchdog() -> None:
        nonlocal watchdog_timer
        if watchdog_timer is not None:
            watchdog_timer.cancel()
        if idle_timeout is not None and idle_timeout > 0:
            watchdog_timer = threading.Timer(idle_timeout, os._exit, args=(0,))
            watchdog_timer.daemon = True
            watchdog_timer.start()

    try:
        while True:
            reset_watchdog()
            try:
                len_bytes = read_exact(_HEADER_STRUCT.size)
            except EOFError:
                break
            if watchdog_timer is not None:
                watchdog_timer.cancel()

            (header_len,) = _HEADER_STRUCT.unpack(len_bytes)
            if header_len > _MAX_HEADER_BYTES:
                break
            req_meta = json.loads(read_exact(header_len).decode("utf-8"))
            req_arrays = _decode_arrays(req_meta.get("arrays", []), read_exact)

            cmd = req_meta.get("cmd", "")
            if cmd == "shutdown":
                header, _ = _encode_frame({"ok": True, "payload": {"status": "bye"}})
                out_stream.write(header)
                break

            handler = handlers.get(cmd)
            if handler is None:
                header, _ = _encode_frame({"ok": False, "error": f"Unknown command: {cmd}"})
                out_stream.write(header)
                continue

            try:
                res = handler(req_meta.get("payload", {}), req_arrays)
                if res is None:
                    resp_payload, resp_arrays = {}, None
                elif isinstance(res, tuple):
                    resp_payload, resp_arrays = res
                else:
                    resp_payload, resp_arrays = res, None
                header, chunks = _encode_frame({"ok": True, "payload": resp_payload}, resp_arrays)
                out_stream.write(header)
                for chunk in chunks:
                    out_stream.write(chunk)
            except Exception as err:  # noqa: BLE001
                header, _ = _encode_frame(
                    {"ok": False, "error": f"{type(err).__name__}: {err}"}
                )
                out_stream.write(header)
    finally:
        if watchdog_timer is not None:
            watchdog_timer.cancel()
        with contextlib.suppress(Exception):
            out_stream.close()
