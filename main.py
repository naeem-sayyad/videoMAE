"""
Shoplifting Detection System — CLI Entry Point

Usage:
    python main.py --video path/to/video.mp4
    python main.py --webcam
    python main.py --stream rtsp://camera:554/stream
    python main.py --train --dataset ./dataset
"""

import os
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

import sys
import argparse
import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_config(config_path: str = None) -> dict:
    """Load config YAML."""
    if config_path is None:
        config_path = str(PROJECT_ROOT / "config" / "config.yaml")
    if os.path.exists(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def cmd_video(args):
    """Process a video file."""
    from inference.pipeline import InferencePipeline

    config = load_config(args.config)

    pipeline = InferencePipeline(
        video_model_path=args.model,
        config=config,
        sensitivity=args.sensitivity,
        device=args.device,
    )

    print(f"\nProcessing: {args.video}")
    result = pipeline.process_video(
        args.video,
        save_annotated=args.visualize,
        output_path=args.output.replace(".json", "_annotated.mp4") if args.output and args.visualize else (
            "output_annotated.mp4" if args.visualize else None
        ),
    )

    # Print results
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Frames processed: {result.total_frames}")
    print(f"Persons tracked:  {result.total_persons}")
    print(f"Average FPS:      {result.avg_fps:.1f}")
    print(f"Events detected:  {len(result.events)}")

    if result.events:
        print(f"\n{'─'*60}")
        for event in result.events:
            print(f"  {event}")
    else:
        print("\n✅ No suspicious events detected.")

    # Save results to JSON
    if args.output:
        output_data = {
            "video": args.video,
            "sensitivity": args.sensitivity,
            "total_frames": result.total_frames,
            "total_persons": result.total_persons,
            "avg_fps": result.avg_fps,
            "events": [
                {
                    "timestamp": e.timestamp,
                    "person_id": e.person_id,
                    "label": e.label,
                    "final_score": e.final_score,
                    "video_score": e.video_score,
                    "behavior_score": e.behavior_score,
                    "explanation": e.explanation,
                }
                for e in result.events
            ],
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\n📄 Results saved: {args.output}")


def cmd_webcam(args):
    """Start webcam detection."""
    from inference.realtime import RealtimeDetector

    config = load_config(args.config)

    detector = RealtimeDetector(
        video_model_path=args.model,
        config=config,
        sensitivity=args.sensitivity,
        device=args.device,
    )
    detector.run(
        source=0,
        display=True,
        record_path=args.output if args.output else None,
    )


def cmd_stream(args):
    """Start RTSP stream detection."""
    from inference.realtime import RealtimeDetector

    config = load_config(args.config)

    detector = RealtimeDetector(
        video_model_path=args.model,
        config=config,
        sensitivity=args.sensitivity,
        device=args.device,
    )
    detector.run(
        source=args.stream,
        display=not args.headless,
        record_path=args.output if args.output else None,
    )


def cmd_train(args):
    """Train the VideoMAE model."""
    from training.train_video_model import train

    train(
        dataset_dir=args.dataset,
        config_path=args.config,
        output_dir=args.output or "./checkpoints",
        device_override=args.device,
    )


def cmd_evaluate(args):
    """Evaluate a trained model."""
    from training.evaluate import evaluate_model
    from models.video_classifier import VideoMAEClassifier
    from data.dataset import ShopliftingVideoDataset, create_train_val_split
    from data.augmentation import get_val_transform
    from training.train_video_model import TransformSubset
    from config.hardware import detect_hardware, get_torch_device
    from torch.utils.data import DataLoader

    config = load_config(args.config)
    hw = detect_hardware(args.device or "auto")
    device = get_torch_device(hw)

    model_cfg = config.get("video_model", {})
    model = VideoMAEClassifier(
        model_name=model_cfg.get("model_name", "MCG-NJU/videomae-base-finetuned-kinetics"),
        num_classes=model_cfg.get("num_classes", 2),
    )
    model.load_finetuned(args.model)
    model.to(device)

    val_transform = get_val_transform(config)
    dataset = ShopliftingVideoDataset(
        root_dir=args.dataset or "./dataset",
        num_frames=config.get("preprocessing", {}).get("num_frames", 16),
    )
    _, val_subset = create_train_val_split(dataset)
    val_dataset = TransformSubset(val_subset, val_transform)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    evaluate_model(model, val_loader, device, args.output or "./evaluation")


def cmd_export(args):
    """Export a trained model."""
    from training.export_models import export_all

    export_all(
        checkpoint_path=args.model,
        output_dir=args.output or "./exported_models",
    )


def cmd_hardware(args):
    """Show detected hardware."""
    from config.hardware import detect_hardware

    hw = detect_hardware()
    print(hw.summary())


def main():
    parser = argparse.ArgumentParser(
        description="🛡️ Shoplifting Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --video store_clip.mp4
  python main.py --video store_clip.mp4 --sensitivity 40 --visualize
  python main.py --webcam
  python main.py --stream rtsp://camera:554/stream
  python main.py --train --dataset ./dataset
  python main.py --evaluate --model ./checkpoints/best_model.pt
  python main.py --export --model ./checkpoints/best_model.pt
  python main.py --hardware
        """,
    )

    # Mode selection
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video", type=str, help="Process a video file")
    mode.add_argument("--webcam", action="store_true", help="Live webcam detection")
    mode.add_argument("--stream", type=str, help="RTSP stream URL")
    mode.add_argument("--train", action="store_true", help="Train the model")
    mode.add_argument("--evaluate", action="store_true", help="Evaluate a model")
    mode.add_argument("--export", action="store_true", help="Export model to ONNX/etc")
    mode.add_argument("--hardware", action="store_true", help="Show detected hardware")

    # Common options
    parser.add_argument("--model", type=str, default=None,
                        help="Path to fine-tuned model checkpoint")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config.yaml")
    parser.add_argument("--sensitivity", type=int, default=25,
                        help="Detection sensitivity (0-100, default: 25)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path (results JSON, recording, or checkpoint dir)")
    parser.add_argument("--visualize", action="store_true",
                        help="Save annotated output video")
    parser.add_argument("--device", type=str, default=None,
                        help="Force device (cuda/mps/cpu)")
    parser.add_argument("--dataset", type=str, default="./dataset",
                        help="Dataset directory (for training/evaluation)")
    parser.add_argument("--headless", action="store_true",
                        help="Run without display (for streams)")

    args = parser.parse_args()

    # Route to command handler
    if args.video:
        cmd_video(args)
    elif args.webcam:
        cmd_webcam(args)
    elif args.stream:
        cmd_stream(args)
    elif args.train:
        cmd_train(args)
    elif args.evaluate:
        cmd_evaluate(args)
    elif args.export:
        cmd_export(args)
    elif args.hardware:
        cmd_hardware(args)


if __name__ == "__main__":
    main()
