"""FastAPI microservice exposing the Distributional X Post View Predictor.

Endpoints:
- `GET /health`: Service readiness, model version, active families, and mode.
- `POST /predict`: Canonical `PredictionRequest` -> `PredictionResponse`.
- `POST /predict/sprout`: Drop-in legacy Sprout `ScoreInput` -> Sprout-compatible `PostScore` + full `prediction`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from .models import MODEL_VERSION, PostViewPredictor
from .schemas import (
    PredictionRequest,
    PredictionResponse,
    SproutScoreInput,
    from_sprout_score_input,
    to_sprout_post_score,
)


def _load_default_predictor(model_dir: str | Path | None = None) -> PostViewPredictor:
    path_raw = model_dir if model_dir is not None else os.environ.get("X_PREDICTOR_MODEL_DIR")
    if path_raw:
        p = Path(path_raw)
        if (p / "manifest.json").exists():
            return PostViewPredictor.load(p)
    default_bundle = Path("artifacts/production_bundle")
    if (default_bundle / "manifest.json").exists():
        return PostViewPredictor.load(default_bundle)
    return PostViewPredictor()


def create_app(
    predictor: PostViewPredictor | None = None,
    *,
    model_dir: str | Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI app backed by `predictor` or `X_PREDICTOR_MODEL_DIR`."""
    app = FastAPI(
        title="X Post View Predictor API",
        version=MODEL_VERSION,
        description="Leak-free multi-family distributional pre-publication X post view predictor.",
    )
    active_predictor = predictor if predictor is not None else _load_default_predictor(model_dir=model_dir)
    app.state.predictor = active_predictor

    @app.get("/health")
    def health() -> dict[str, Any]:
        p: PostViewPredictor = app.state.predictor
        return {
            "status": "ok",
            "version": MODEL_VERSION,
            "mode": "ensemble" if p.fitted else "fallback_eb",
            "families": list(p.families.keys()) if p.fitted else ["fallback_eb_wmed10"],
            "nlp_backend": p.nlp.backend_name,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        p: PostViewPredictor = app.state.predictor
        return p.predict(request)

    @app.post("/predict/sprout")
    def predict_sprout(payload: SproutScoreInput) -> dict[str, Any]:
        p: PostViewPredictor = app.state.predictor
        req = from_sprout_score_input(payload)
        resp = p.predict(req)
        sprout_dict = to_sprout_post_score(resp, req)
        sprout_dict["prediction"] = resp.model_dump()
        return sprout_dict

    return app


app = create_app()
