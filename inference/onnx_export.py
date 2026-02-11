from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import onnx
import onnxruntime as ort
from transformers import AutoTokenizer, AutoModel


# ============================================================
# Utilities
# ============================================================

def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _np_allclose(a: np.ndarray, b: np.ndarray, rtol=1e-3, atol=1e-4) -> bool:
    return np.allclose(a, b, rtol=rtol, atol=atol)


# ============================================================
# ONNX Exporter
# ============================================================

class ONNXExporter:
    """
    Production-grade ONNX exporter for Transformer encoders.

    Guarantees:
    - Dynamic batch & sequence lengths
    - Stable opset selection
    - Numerical parity validation
    """

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        opset: int = 17,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.opset = opset
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    def export(
        self,
        output_dir: str | Path,
        model_tag: str,
        sample_text: str = "ONNX export sanity check.",
    ) -> Path:
        """
        Export the encoder to ONNX with dynamic axes.

        Returns:
            Path to ONNX model
        """
        output_dir = Path(output_dir)
        _ensure_dir(output_dir)

        onnx_path = output_dir / f"{model_tag}.onnx"
        meta_path = output_dir / f"{model_tag}.meta.json"

        # Prepare dummy inputs
        encoded = self.tokenizer(
            sample_text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        # Export
        with torch.no_grad():
            torch.onnx.export(
                self.model,
                args=tuple(encoded.values()),
                f=str(onnx_path),
                input_names=list(encoded.keys()),
                output_names=["last_hidden_state", "pooler_output"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "sequence"},
                    "attention_mask": {0: "batch", 1: "sequence"},
                    "last_hidden_state": {0: "batch", 1: "sequence"},
                    "pooler_output": {0: "batch"},
                },
                do_constant_folding=True,
                opset_version=self.opset,
            )

        # Save metadata
        metadata = {
            "model_name": self.model_name,
            "model_tag": model_tag,
            "opset": self.opset,
            "max_length": self.max_length,
            "device": self.device,
        }
        meta_path.write_text(json.dumps(metadata, indent=2))

        return onnx_path

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    def validate(
        self,
        onnx_path: str | Path,
        texts: list[str],
        rtol: float = 1e-3,
        atol: float = 1e-4,
    ) -> Dict[str, float]:
        """
        Validate ONNX outputs against PyTorch outputs.

        Returns:
            Dict with max absolute diff and parity flag
        """
        onnx_path = Path(onnx_path)

        # Prepare inputs
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        encoded_pt = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            pt_out = self.model(**encoded_pt).last_hidden_state.cpu().numpy()

        # ONNX Runtime
        sess = ort.InferenceSession(
            str(onnx_path),
            providers=self._providers(),
        )
        encoded_np = {k: v.cpu().numpy() for k, v in encoded.items()}

        ort_out = sess.run(None, encoded_np)[0]

        max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
        parity_ok = _np_allclose(pt_out, ort_out, rtol=rtol, atol=atol)

        return {
            "max_abs_diff": max_abs_diff,
            "parity_ok": bool(parity_ok),
        }

    # --------------------------------------------------------
    # Runtime Helpers
    # --------------------------------------------------------

    def _providers(self) -> list[str]:
        if self.device == "cuda":
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Export Transformer to ONNX")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output-dir", default="artifacts/onnx")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--validate", action="store_true")

    args = parser.parse_args()

    exporter = ONNXExporter(
        model_name=args.model_name,
        max_length=args.max_length,
    )

    onnx_path = exporter.export(
        output_dir=args.output_dir,
        model_tag=args.model_tag,
    )

    print(f"✅ Exported ONNX model: {onnx_path}")

    if args.validate:
        report = exporter.validate(
            onnx_path,
            texts=[
                "I want to cancel my subscription.",
                "Great product, thank you!",
            ],
        )
        print("🔎 Validation report:", report)


if __name__ == "__main__":
    main()
