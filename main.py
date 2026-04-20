"""
main.py  — SafeLabs NeuralGuard  FastAPI Backend
=================================================
Endpoints:
  POST /analyze          → full transformer inference + SHAP + attention
  POST /lime             → LIME local explanation
  POST /counterfactual   → gradient-based counterfactual suggestions
  GET  /health           → server liveliness check
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="SafeLabs NeuralGuard API",
    description="FT-Transformer + XAI lab safety risk engine. No external API calls.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Import engine (trains on startup, ~2s) ──────────────────
from risk_engine import analyze, explain_lime, generate_counterfactuals


# ── Request Schema ──────────────────────────────────────────
class SensorPayload(BaseModel):
    temperature:            float
    humidity:               float
    gas_level:              float
    occupancy:              int
    time_of_day:            str
    timestamp:              str   = None
    avg_temperature_last_1h: float = None
    avg_humidity_last_1h:   float = None

    class Config:
        extra = "ignore"


# ── Endpoints ───────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "FT-Transformer", "version": "2.0.0"}


@app.post("/analyze")
def analyze_endpoint(payload: SensorPayload):
    try:
        result = analyze(payload)

        # Build text explanation from SHAP (predicted class)
        pred_cls    = result["risk_level"]
        shap_for_pred = result["shap_values"].get(pred_cls, {})
        top_drivers = sorted(shap_for_pred.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
        driver_text = ", ".join([f"{k} ({v:+.3f})" for k, v in top_drivers])

        explanation = (
            f"The FT-Transformer classified this environment as {pred_cls} risk "
            f"with {result['confidence']*100:.1f}% confidence. "
            f"Top SHAP drivers: {driver_text}."
        )

        risk_score_map = {"LOW": 15, "MEDIUM": 45, "HIGH": 72, "CRITICAL": 97}
        risk_score     = risk_score_map[pred_cls]

        # Key contributors for UI
        key_contributors = [
            {
                "feature": feat,
                "shap":    round(val, 4),
                "impact":  "High" if abs(val) > 0.15 else ("Medium" if abs(val) > 0.07 else "Low"),
                "sign":    "positive" if val >= 0 else "negative",
            }
            for feat, val in shap_for_pred.items()
        ]

        return {
            "model_type":       "FT-Transformer (PyTorch, trained locally)",
            "risk_level":       pred_cls,
            "risk_score":       risk_score,
            "maintenance_score": 100 - risk_score,
            "confidence":       round(result["confidence"], 4),
            "class_probabilities": result["class_probs"],
            "explanation":      explanation,
            "shap_values":      shap_for_pred,
            "all_shap_values":  result["shap_values"],
            "attention_layers": result["attention_layers"],
            "feature_names":    result["feature_names"],
            "xai_explanation": {
                "decision_rationale":            explanation,
                "key_contributors":              key_contributors,
                "recommended_action_justification": (
                    f"Based on {pred_cls} risk classification, the model recommends "
                    f"prioritizing adjustment of: {', '.join([k for k, _ in top_drivers])}."
                ),
            },
        }

    except Exception as e:
        import traceback
        raise HTTPException(status_code=500, detail=f"{e}\n{traceback.format_exc()}")


@app.post("/lime")
def lime_endpoint(payload: SensorPayload):
    try:
        return explain_lime(payload)
    except Exception as e:
        import traceback
        raise HTTPException(status_code=500, detail=f"{e}\n{traceback.format_exc()}")


@app.post("/counterfactual")
def counterfactual_endpoint(payload: SensorPayload):
    try:
        return generate_counterfactuals(payload)
    except Exception as e:
        import traceback
        raise HTTPException(status_code=500, detail=f"{e}\n{traceback.format_exc()}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)