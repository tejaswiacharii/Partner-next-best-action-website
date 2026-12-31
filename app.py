"""Partner Next Best Action: web page and REST API."""
import logging
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from data import FEATURES

BASE = Path(__file__).parent
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("nba")

app = FastAPI(title="Partner Next Best Action API")
models = joblib.load(BASE / "model.joblib")


class Partner(BaseModel):
    tier: int = Field(ge=1, le=3)
    monthly_sales: float = Field(ge=0, le=100000)
    days_since_order: int = Field(ge=0, le=3650)
    trainings_done: int = Field(ge=0, le=100)
    open_renewals: int = Field(ge=0, le=1000)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "models": len(models)}


@app.post("/recommend")
def recommend(partner: Partner, top_k: int = Query(3, ge=1, le=5)):
    row = pd.DataFrame([partner.model_dump()])[FEATURES]
    ranked = sorted(((a, float(m.predict_proba(row)[0, 1])) for a, m in models.items()),
                    key=lambda item: item[1], reverse=True)
    log.info("recommendation served: top=%s", ranked[0][0])
    return {"recommendations": [{"action": a, "score": round(s, 3)} for a, s in ranked[:top_k]]}
