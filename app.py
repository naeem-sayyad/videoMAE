"""
Flask Server — Shoplifting Detection System
"""

import os
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

import sys
import uuid
import threading
from pathlib import Path

import yaml
from flask import Flask, render_template, request, jsonify, send_file, abort

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2 GB

# In-memory job store  { job_id: dict }
_jobs: dict = {}
_jobs_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config() -> dict:
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def _set_job(job_id: str, **kwargs):
    with _jobs_lock:
        _jobs[job_id].update(kwargs)


def _format_timestamp(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:05.2f}"


# ---------------------------------------------------------------------------
# Background analysis worker
# ---------------------------------------------------------------------------

def _run_analysis(job_id: str, video_path: str, sensitivity: int, checkpoint_path: str):
    try:
        from inference.pipeline import InferencePipeline

        _set_job(job_id, message="Initializing pipeline…", progress=2)

        config = load_config()
        pipeline = InferencePipeline(
            video_model_path=checkpoint_path if checkpoint_path else None,
            config=config,
            sensitivity=sensitivity,
        )

        _set_job(job_id, message="Pipeline ready. Processing video…", progress=5)

        output_path = f"/tmp/annotated_{job_id}.mp4"

        def progress_callback(frame_idx, total):
            pct = int(min(frame_idx / max(total, 1), 1.0) * 90) + 5
            _set_job(
                job_id,
                progress=pct,
                message=f"Frame {frame_idx} / {total}",
            )

        result = pipeline.process_video(
            video_path,
            save_annotated=True,
            output_path=output_path,
            progress_callback=progress_callback,
        )

        events = [
            {
                "timestamp": _format_timestamp(e.timestamp),
                "timestamp_raw": e.timestamp,
                "frame_idx": e.frame_idx,
                "person_id": e.person_id,
                "label": e.label,
                "final_score": round(e.final_score, 3),
                "video_score": round(e.video_score, 3),
                "behavior_score": round(e.behavior_score, 3),
                "explanation": e.explanation,
            }
            for e in result.events
        ]

        _set_job(
            job_id,
            status="done",
            progress=100,
            message="Analysis complete.",
            result={
                "avg_fps": round(result.avg_fps, 1),
                "video_model_latency_ms": round(result.video_model_latency_ms, 1),
                "tracker_latency_ms": round(result.tracker_latency_ms, 1),
                "total_persons": result.total_persons,
                "total_frames": result.total_frames,
                "events": events,
                "annotated_video": f"annotated_{job_id}.mp4" if os.path.exists(output_path) else None,
            },
        )

    except Exception as exc:
        _set_job(job_id, status="error", progress=0, message=str(exc), error=str(exc))

    finally:
        try:
            os.unlink(video_path)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided."}), 400

    file = request.files["video"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in {"mp4", "avi", "mov", "mkv"}:
        return jsonify({"error": f"Unsupported format: {ext}"}), 400

    sensitivity = int(request.form.get("sensitivity", 25))
    checkpoint = request.form.get("checkpoint", "").strip()

    job_id = str(uuid.uuid4())
    tmp_path = f"/tmp/upload_{job_id}.{ext}"
    file.save(tmp_path)

    with _jobs_lock:
        _jobs[job_id] = {
            "status": "running",
            "progress": 0,
            "message": "Queued…",
            "result": None,
            "error": None,
        }

    t = threading.Thread(
        target=_run_analysis,
        args=(job_id, tmp_path, sensitivity, checkpoint),
        daemon=True,
    )
    t.start()

    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def job_status(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found."}), 404
    return jsonify(job)


@app.route("/api/video/<filename>")
def serve_video(filename):
    path = f"/tmp/{filename}"
    if not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
