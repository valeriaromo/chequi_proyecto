from __future__ import annotations

from flask import Blueprint, render_template, request

from ..services import predictions as predictions_service

bp = Blueprint("dashboard", __name__)


@bp.get("/")
def index():
    municipalities = predictions_service.list_municipalities()
    error = None
    try:
        snapshot = predictions_service.snapshot(request.args.get("date"))
    except ValueError as e:
        error = str(e)
        snapshot = predictions_service.snapshot()
    snapshot["error"] = error
    return render_template(
        "dashboard.html",
        municipalities=municipalities,
        snapshot=snapshot,
    )