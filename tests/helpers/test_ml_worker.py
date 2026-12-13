"""Tests for the isolated short-lived ML worker subprocess client and binary RPC protocol."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

from music_assistant.helpers.ml_worker import MLWorkerClient, _encode_frame


def test_encode_frame_roundtrip_metadata() -> None:
    """Binary frame encoding packs header length, JSON metadata, and contiguous array bytes."""
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    header, chunks = _encode_frame({"cmd": "ping", "payload": {"k": "v"}}, {"x": arr})
    assert len(chunks) == 1
    assert len(chunks[0]) == arr.nbytes
    assert np.array_equal(np.frombuffer(chunks[0], dtype=np.float32).reshape(3, 4), arr)
    assert len(header) > 4


@pytest.mark.asyncio
async def test_sonic_analysis_import_never_loads_torch_or_librosa() -> None:
    """Importing SonicAnalysisProvider and SmartFadesProvider never loads torch or librosa."""
    code = (
        "import sys\n"
        "import music_assistant.providers.sonic_analysis\n"
        "import music_assistant.providers.smart_fades.provider\n"
        "for bad in ('torch', 'torchaudio', 'librosa', 'onnxruntime'):\n"
        "    assert bad not in sys.modules, f'{bad} leaked into main process!'\n"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        code,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    assert proc.returncode == 0, stderr.decode("utf-8", errors="replace")


@pytest.mark.asyncio
async def test_ml_worker_stop_reaps_process(tmp_path: Path) -> None:
    """MLWorkerClient spawns a worker, handles numpy RPC, and terminates cleanly on stop()."""
    worker_script = tmp_path / "echo_worker.py"
    worker_script.write_text(
        "from music_assistant.helpers.ml_worker import run_worker_loop\n"
        "def echo(payload, arrays):\n"
        "    return {'echo': payload.get('msg')}, {'doubled': arrays['arr'] * 2}\n"
        "run_worker_loop({'echo': echo})\n",
        encoding="utf-8",
    )

    class _TempScriptWorker(MLWorkerClient):
        async def _ensure_started_locked(self) -> None:
            if self._proc is not None and self._proc.returncode is None:
                return
            self._proc = await asyncio.create_subprocess_exec(
                sys.executable,
                str(worker_script),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

    w = _TempScriptWorker("echo")
    arr = np.array([1.5, -2.5, 4.0], dtype=np.float32)
    payload, out_arrays = await w.call("echo", payload={"msg": "hi"}, arrays={"arr": arr})
    assert payload == {"echo": "hi"}
    assert np.allclose(out_arrays["doubled"], arr * 2)
    pid = w.pid
    assert pid is not None
    await w.stop()
    assert not w.is_running
    assert not Path(f"/proc/{pid}").exists()
