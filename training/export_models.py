"""
Model Export Module

Export the fine-tuned VideoMAE model to ONNX, OpenVINO, and CoreML
formats for optimized inference on different hardware targets.
"""

import os
import sys
from pathlib import Path
from typing import Optional

import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.video_classifier import VideoMAEClassifier


def export_to_onnx(
    model: VideoMAEClassifier,
    output_path: str,
    num_frames: int = 16,
    image_size: int = 224,
    validate: bool = True,
) -> str:
    """
    Export VideoMAE to ONNX format.

    Args:
        model: Trained VideoMAEClassifier.
        output_path: Path for the .onnx file.
        num_frames: Number of input frames.
        image_size: Spatial resolution.
        validate: Whether to validate the exported model.

    Returns:
        Path to the exported ONNX model.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    model.eval()
    model.to("cpu")

    # Dummy input: (batch, T, C, H, W)
    dummy_input = torch.randn(1, num_frames, 3, image_size, image_size)

    print(f"Exporting to ONNX: {output_path}")
    torch.onnx.export(
        model.model,
        (dummy_input,),
        output_path,
        opset_version=14,
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    if validate:
        _validate_onnx(model, output_path, dummy_input)

    print(f"✅ ONNX export complete: {output_path}")
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"   File size: {file_size:.1f} MB")
    return output_path


def _validate_onnx(model: VideoMAEClassifier, onnx_path: str, dummy_input: torch.Tensor):
    """Validate ONNX model output matches PyTorch output."""
    try:
        import onnxruntime as ort
        import onnx

        # Validate ONNX model structure
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)

        # Compare outputs
        model.eval()
        with torch.no_grad():
            pt_output = model.model(dummy_input).numpy()

        session = ort.InferenceSession(onnx_path)
        ort_output = session.run(
            None, {"pixel_values": dummy_input.numpy()}
        )[0]

        max_diff = np.abs(pt_output - ort_output).max()
        print(f"   Validation: max output difference = {max_diff:.6f}")
        if max_diff < 0.001:
            print("   ✅ ONNX validation passed!")
        else:
            print(f"   ⚠️ Output difference ({max_diff:.6f}) is notable — check precision.")

    except ImportError:
        print("   ⚠️ onnxruntime not installed, skipping validation.")


def export_to_openvino(
    onnx_path: str,
    output_dir: str,
    precision: str = "FP16",
) -> Optional[str]:
    """
    Convert ONNX model to OpenVINO IR format.

    Args:
        onnx_path: Path to the ONNX model.
        output_dir: Directory for the OpenVINO IR files.
        precision: Model precision (FP16 or FP32).

    Returns:
        Path to the XML model file, or None if OpenVINO is not available.
    """
    try:
        from openvino.tools import mo
        from openvino.runtime import Core

        os.makedirs(output_dir, exist_ok=True)

        print(f"Converting ONNX → OpenVINO ({precision})...")

        model = mo.convert_model(
            onnx_path,
            compress_to_fp16=(precision == "FP16"),
        )

        model_name = Path(onnx_path).stem
        xml_path = os.path.join(output_dir, f"{model_name}.xml")

        from openvino.runtime import serialize
        serialize(model, xml_path)

        print(f"✅ OpenVINO export complete: {xml_path}")
        return xml_path

    except ImportError:
        print("⚠️ OpenVINO not installed. Install with: pip install openvino-dev")
        return None
    except Exception as e:
        print(f"❌ OpenVINO export failed: {e}")
        return None


def export_to_coreml(
    model: VideoMAEClassifier,
    output_path: str,
    num_frames: int = 16,
    image_size: int = 224,
) -> Optional[str]:
    """
    Export model to CoreML format (for Apple Silicon).

    Args:
        model: Trained VideoMAEClassifier.
        output_path: Path for the .mlmodel file.
        num_frames: Number of input frames.
        image_size: Spatial resolution.

    Returns:
        Path to the CoreML model, or None if coremltools not available.
    """
    try:
        import coremltools as ct

        model.eval()
        model.to("cpu")

        dummy_input = torch.randn(1, num_frames, 3, image_size, image_size)

        print(f"Converting to CoreML: {output_path}")

        traced = torch.jit.trace(model.model, dummy_input)
        coreml_model = ct.convert(
            traced,
            inputs=[ct.TensorType(
                name="pixel_values",
                shape=(1, num_frames, 3, image_size, image_size),
            )],
            convert_to="mlprogram",
        )

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        coreml_model.save(output_path)

        print(f"✅ CoreML export complete: {output_path}")
        return output_path

    except ImportError:
        print("⚠️ coremltools not installed. Install with: pip install coremltools")
        return None
    except Exception as e:
        print(f"❌ CoreML export failed: {e}")
        return None


def export_all(
    checkpoint_path: str,
    output_dir: str = "./exported_models",
    num_frames: int = 16,
    image_size: int = 224,
    model_name: str = "MCG-NJU/videomae-base-finetuned-kinetics",
):
    """
    Export the fine-tuned model to all available formats.

    Args:
        checkpoint_path: Path to the PyTorch checkpoint.
        output_dir: Directory for exported models.
        num_frames: Number of input frames.
        image_size: Spatial resolution.
        model_name: HuggingFace model name for architecture loading.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    print("Loading model from checkpoint...")
    model = VideoMAEClassifier(model_name=model_name, num_classes=2)
    model.load_finetuned(checkpoint_path)
    model.eval()

    # ONNX
    onnx_path = os.path.join(output_dir, "shoplifting_detector.onnx")
    export_to_onnx(model, onnx_path, num_frames, image_size)

    # OpenVINO
    openvino_dir = os.path.join(output_dir, "openvino")
    export_to_openvino(onnx_path, openvino_dir)

    # CoreML
    coreml_path = os.path.join(output_dir, "shoplifting_detector.mlpackage")
    export_to_coreml(model, coreml_path, num_frames, image_size)

    print(f"\n{'='*50}")
    print("Export Summary")
    print(f"{'='*50}")
    print(f"  ONNX:     {onnx_path}")
    print(f"  OpenVINO: {openvino_dir}")
    print(f"  CoreML:   {coreml_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export fine-tuned model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--output", type=str, default="./exported_models", help="Output dir")
    parser.add_argument("--format", type=str, default="all",
                        choices=["onnx", "openvino", "coreml", "all"],
                        help="Export format")
    args = parser.parse_args()

    export_all(args.checkpoint, args.output)
