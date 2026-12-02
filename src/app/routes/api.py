from __future__ import annotations

import json
from pathlib import Path

from flask import (
    Blueprint,
    abort,
    current_app,
    jsonify,
    request,
    send_from_directory,
)

from ..services import alerts as alerts_service
from ..services import functionality as functionality_service
from ..services import metrics as metrics_service
from ..services import predictions as predictions_service


bp = Blueprint("api", __name__, url_prefix="/api")


@bp.get("/predictions")
def predictions():
    municipio = request.args.get("municipio", "Aguascalientes")
    return jsonify(predictions_service.predict(municipio))


@bp.get("/snapshot")
def snapshot():
    try:
        return jsonify(predictions_service.snapshot(request.args.get("date")))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@bp.get("/alerts")
def alerts():
    try:
        return jsonify(alerts_service.current_alerts(request.args.get("date")))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@bp.get("/metrics")
def metrics():
    return jsonify(metrics_service.summary())


@bp.get("/functionality")
def functionality():
    return jsonify(functionality_service.all_blocks())


# ---------------------------------------------------------------------
# SHAP paths
# ---------------------------------------------------------------------

def get_exp_ai_outputs_dir() -> Path:
    src_dir = Path(current_app.root_path).parent
    return src_dir / "pipeline" / "exp_ai" / "outputs"


def get_shap_json_dir() -> Path:
    return get_exp_ai_outputs_dir() / "json"


def get_shap_images_dir() -> Path:
    return get_exp_ai_outputs_dir() / "images"


# ---------------------------------------------------------------------
# SHAP JSON endpoints
# ---------------------------------------------------------------------

@bp.get("/shap-data/<target>")
def shap_data(target: str):
    if target not in ("rain_occ", "t2m_min"):
        abort(404)

    path = get_shap_json_dir() / f"shap_{target}.json"

    if not path.is_file():
        abort(404, description=f"SHAP data not found for target: {target}")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError:
        current_app.logger.exception("Invalid SHAP JSON: %s", path)
        abort(500, description="The SHAP JSON file is invalid.")

    return jsonify(data)


@bp.get("/shap-dashboard")
def shap_dashboard():
    path = get_shap_json_dir() / "dashboard.json"

    if not path.is_file():
        abort(404, description="SHAP dashboard JSON not found.")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError:
        current_app.logger.exception("Invalid SHAP dashboard JSON: %s", path)
        abort(500, description="The SHAP dashboard JSON is invalid.")

    return jsonify(data)


# ---------------------------------------------------------------------
# SHAP image endpoint
# ---------------------------------------------------------------------

@bp.get("/shap-images/<path:filename>")
def shap_image(filename: str):
    image_dir = get_shap_images_dir()

    if not image_dir.is_dir():
        abort(404, description="SHAP images directory not found.")

    return send_from_directory(image_dir, filename)


# ---------------------------------------------------------------------
# K-MEANS SEGMENTATION PATHS
# ---------------------------------------------------------------------

def get_segmentation_outputs_dir() -> Path:
    src_dir = Path(current_app.root_path).parent
    return src_dir / "pipeline" / "segmentation" / "outputs"


# ---------------------------------------------------------------------
# K-MEANS SEGMENTATION IMAGE ENDPOINT
# ---------------------------------------------------------------------



@bp.get("/segmentation-images/<path:filename>")
def segmentation_image(filename: str):
    allowed_images = {
        "kmeans_selection.png",
        "cluster_sizes.png",
        "centroid_heatmap.png",
        "cluster_by_month.png",
        "cluster_by_municipio.png",
    }

    if filename not in allowed_images:
        abort(404)

    image_dir = get_segmentation_outputs_dir()

    if not image_dir.is_dir():
        abort(404, description="Segmentation outputs directory not found.")

    image_path = image_dir / filename

    if not image_path.is_file():
        abort(404, description=f"Segmentation image not found: {filename}")

    return send_from_directory(image_dir, filename)

def get_lime_outputs_dir() -> Path:
    src_dir = Path(current_app.root_path).parent
    return src_dir / "pipeline" / "exp_ai" / "outputs" / "images"


@bp.get("/lime-images/<path:filename>")
def lime_image(filename: str):
    allowed_images = {
        "rain_occ_false_alarm_lime.png",
        "rain_occ_missed_event_lime.png",
        "rain_occ_most_uncertain_lime.png",
        "rain_occ_typical_p25_lime.png",
        "rain_occ_typical_p75_lime.png",
        "t2m_min_largest_overestimate_lime.png",
        "t2m_min_largest_underestimate_lime.png",
        "t2m_min_typical_p25_lime.png",
        "t2m_min_typical_p75_lime.png",
    }

    if filename not in allowed_images:
        abort(404)

    image_dir = get_lime_outputs_dir()

    if not image_dir.is_dir():
        abort(404, description="LIME outputs directory not found.")

    image_path = image_dir / filename

    if not image_path.is_file():
        abort(404, description=f"LIME image not found: {filename}")

    return send_from_directory(image_dir, filename)

def get_lstm_image_paths() -> dict[str, Path]:
    src_dir = Path(current_app.root_path).parent

    return {
        "learning_curves.png": (
            src_dir
            / "pipeline"
            / "deep_learning"
            / "outputs"
            / "figures"
        ),
        "calibration.png": (
            src_dir
            / "pipeline"
            / "dl_validation"
            / "outputs"
            / "figures"
        ),
    }


@bp.get("/lstm-images/<path:filename>")
def lstm_image(filename: str):
    allowed_images = get_lstm_image_paths()

    if filename not in allowed_images:
        abort(404)

    image_dir = allowed_images[filename]

    if not image_dir.is_dir():
        abort(404, description="LSTM image directory not found.")

    image_path = image_dir / filename

    if not image_path.is_file():
        abort(404, description=f"LSTM image not found: {filename}")

    return send_from_directory(image_dir, filename)