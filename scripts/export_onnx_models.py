"""Export and verify bundled Smart Fades ONNX models (FireRed AED + S-KEY)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from music_assistant.helpers.onnx_export import export_firered_onnx, export_skey_onnx
from music_assistant.providers.smart_fades.resources.skey_model import load_skey_components
from music_assistant.providers.smart_fades.vocal_activity import load_firered_torch_components

# ruff: noqa: T201

RESOURCES_DIR = (
    Path(__file__).resolve().parents[1]
    / "music_assistant"
    / "providers"
    / "smart_fades"
    / "resources"
)


def main() -> None:
    """Export FireRed AED and S-KEY ONNX models and verify numerical parity against PyTorch."""
    fr_onnx = RESOURCES_DIR / "firered_aed.onnx"
    vqt_onnx = RESOURCES_DIR / "skey_vqt.onnx"
    cn_onnx = RESOURCES_DIR / "skey_chromanet.onnx"

    export_firered_onnx(fr_onnx)
    fr_pt, _, _ = load_firered_torch_components("cpu")
    dummy_fr = torch.randn(1, 333, 80, dtype=torch.float32)
    with torch.inference_mode():
        pt_fr_out = fr_pt(dummy_fr).numpy()
    ort_fr_out = ort.InferenceSession(str(fr_onnx), providers=["CPUExecutionProvider"]).run(
        None, {"features": dummy_fr.numpy()}
    )[0]
    fr_diff = float(np.max(np.abs(pt_fr_out - ort_fr_out)))
    print(f"firered_aed.onnx: {fr_onnx.stat().st_size / 1024:.1f} KB, max_diff={fr_diff:.2e}")
    assert fr_diff < 1e-4, f"FireRed diff too large: {fr_diff}"

    export_skey_onnx(vqt_onnx, cn_onnx)
    vqt_pt, cn_pt, _ = load_skey_components("cpu")
    dummy_wav = torch.randn(1, 22050 * 6, dtype=torch.float32)
    dummy_cn = torch.randn(1, 1, 84, 600, dtype=torch.float32)
    with torch.inference_mode():
        pt_vqt_out = vqt_pt(dummy_wav).numpy()
        pt_cn_out = cn_pt(dummy_cn).numpy()
    ort_vqt_out = ort.InferenceSession(str(vqt_onnx), providers=["CPUExecutionProvider"]).run(
        None, {"audio": dummy_wav.numpy()}
    )[0]
    ort_cn_out = ort.InferenceSession(str(cn_onnx), providers=["CPUExecutionProvider"]).run(
        None, {"vqt": dummy_cn.numpy()}
    )[0]
    vqt_diff = float(np.max(np.abs(pt_vqt_out - ort_vqt_out)))
    cn_diff = float(np.max(np.abs(pt_cn_out - ort_cn_out)))
    print(f"skey_vqt.onnx:       {vqt_onnx.stat().st_size / 1024:.1f} KB, max_diff={vqt_diff:.2e}")
    print(f"skey_chromanet.onnx: {cn_onnx.stat().st_size / 1024:.1f} KB, max_diff={cn_diff:.2e}")
    assert vqt_diff < 1e-3, f"VQT diff too large: {vqt_diff}"
    assert cn_diff < 1e-4, f"ChromaNet diff too large: {cn_diff}"


if __name__ == "__main__":
    main()
