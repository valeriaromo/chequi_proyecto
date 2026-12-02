from __future__ import annotations

from flask import Blueprint, render_template, request

from ..services import alerts as alerts_service

bp = Blueprint("alerts", __name__)


@bp.get("/alerts")
def index():
    error = None
    try:
        payload = alerts_service.current_alerts(request.args.get("date"))
    except ValueError as e:
        error = str(e)
        payload = alerts_service.current_alerts()
    payload["error"] = error
    return render_template("alerts.html", payload=payload)