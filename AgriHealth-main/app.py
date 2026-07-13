"""Local UI server for the AgriHealth corn disease dashboard."""

from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse


PROJECT_DIR = Path(__file__).resolve().parent
WEB_DIR = PROJECT_DIR / "web"
OUTPUT_DIR = PROJECT_DIR / "model_outputs"
MODEL_FILE = OUTPUT_DIR / "hybrid_corn_disease_model.joblib"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PREDICTION_ORIENTATIONS = {"original", "right_angles", "right_angles_and_flip"}
LEAF_PREPROCESS_MODES = {"none", "crop", "mask"}


def model_display_name(model_id: str) -> str:
    special_names = {
        "svm": "SVM",
        "extra_trees": "Extra Trees",
        "field_hybrid": "Field Hybrid",
    }
    return special_names.get(model_id, model_id.replace("_", " ").title())


def read_text_if_exists(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def load_model_summaries() -> list[dict]:
    summaries = []
    for metrics_path in sorted(OUTPUT_DIR.glob("*_metrics.json")):
        model_id = metrics_path.stem.removesuffix("_metrics")
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            summaries.append(
                {
                    "id": model_id,
                    "name": model_display_name(model_id),
                    "loadError": str(exc),
                }
            )
            continue

        matrix_path = OUTPUT_DIR / f"{model_id}_confusion_matrix.png"
        report_path = OUTPUT_DIR / f"{model_id}_classification_report.txt"
        summaries.append(
            {
                "id": model_id,
                "name": model_display_name(model_id),
                "metrics": metrics,
                "assets": {
                    "confusionMatrix": (
                        f"/model_outputs/{matrix_path.name}" if matrix_path.exists() else None
                    ),
                    "classificationReport": read_text_if_exists(report_path),
                },
            }
        )

    summaries.sort(
        key=lambda item: item.get("metrics", {}).get("test_accuracy", -1),
        reverse=True,
    )
    return summaries


def build_summary() -> dict:
    return {
        "models": load_model_summaries(),
        "assets": {
            "backgroundDemo": (
                "/model_outputs/background_augmentation_demo.png"
                if (OUTPUT_DIR / "background_augmentation_demo.png").exists()
                else None
            )
        },
        "modelArtifact": {
            "path": str(MODEL_FILE),
            "exists": MODEL_FILE.exists(),
        },
        "trainCommand": (
            "python3 copy_of_corn_and_plant_disease_detection_model.py "
            "--model hybrid --augmentation-level strong --leaf-preprocess none"
        ),
    }


def safe_upload_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return suffix if suffix in IMAGE_EXTENSIONS else ".jpg"


def is_path_inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


class AgriHealthHandler(BaseHTTPRequestHandler):
    server_version = "AgriHealthUI/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/summary":
            self.send_json(build_summary())
            return

        self.serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        if not MODEL_FILE.exists():
            self.send_json(
                {
                    "error": "Saved model artifact is missing.",
                    "missingModel": True,
                    "modelFile": str(MODEL_FILE),
                    "trainCommand": build_summary()["trainCommand"],
                },
                status=HTTPStatus.CONFLICT,
            )
            return

        length_header = self.headers.get("Content-Length")
        try:
            content_length = int(length_header or "0")
        except ValueError:
            content_length = 0

        if content_length <= 0:
            self.send_json({"error": "No image bytes were received."}, status=HTTPStatus.BAD_REQUEST)
            return

        if content_length > MAX_UPLOAD_BYTES:
            self.send_json(
                {"error": "Image is larger than the 12 MB upload limit."},
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return

        params = parse_qs(parsed.query)
        filename = params.get("filename", ["leaf.jpg"])[0]
        orientation = params.get("orientation", ["right_angles"])[0]
        leaf_preprocess = params.get("leafPreprocess", ["none"])[0]
        if orientation not in PREDICTION_ORIENTATIONS:
            orientation = "right_angles"
        if leaf_preprocess not in LEAF_PREPROCESS_MODES:
            leaf_preprocess = "none"

        upload_dir = Path(tempfile.mkdtemp(prefix="agrihealth-upload-"))
        upload_path = upload_dir / f"upload{safe_upload_suffix(filename)}"
        try:
            upload_path.write_bytes(self.rfile.read(content_length))
            from copy_of_corn_and_plant_disease_detection_model import predict_single_image

            prediction = predict_single_image(
                image_path=upload_path,
                model_file=MODEL_FILE,
                orientation_strategy=orientation,
                leaf_preprocess=leaf_preprocess,
            )
            self.send_json({"prediction": prediction})
        except Exception as exc:  # noqa: BLE001 - surface actionable UI errors.
            self.send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
        finally:
            shutil.rmtree(upload_dir, ignore_errors=True)

    def serve_static(self, requested_path: str) -> None:
        route = unquote(requested_path).lstrip("/")
        if route == "":
            route = "index.html"

        if route.startswith("model_outputs/"):
            root = OUTPUT_DIR.resolve()
            target = (PROJECT_DIR / route).resolve()
        else:
            root = WEB_DIR.resolve()
            target = (WEB_DIR / route).resolve()

        if not is_path_inside(target, root) or not target.exists() or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        content_type, _ = mimetypes.guess_type(target)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(target.stat().st_size))
        self.end_headers()
        with target.open("rb") as handle:
            shutil.copyfileobj(handle, self.wfile)

    def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AgriHealth local UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), AgriHealthHandler)
    print(f"AgriHealth UI running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down AgriHealth UI.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
