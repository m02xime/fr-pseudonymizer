"""Minimal HTTP API. Run with: ``uvicorn fr_pseudonymizer.api:app``."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from fr_pseudonymizer.entities import Span
from fr_pseudonymizer.evaluate import CONFIGS
from fr_pseudonymizer.pseudonymize import PseudonymizedText, pseudonymize_spans, restore

app = FastAPI(title="fr-pseudonymizer", version="0.1.0")


class PseudonymizeRequest(BaseModel):
    text: str
    detector: str = "rules"


class RestoreRequest(BaseModel):
    text: str
    mapping: dict[str, str]


class RestoreResponse(BaseModel):
    text: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/detectors")
def detectors() -> list[str]:
    return list(CONFIGS)


@app.post("/detect")
def detect(req: PseudonymizeRequest) -> list[Span]:
    if req.detector not in CONFIGS:
        raise HTTPException(422, f"unknown detector {req.detector!r}")
    return CONFIGS[req.detector]().detect(req.text).spans


@app.post("/pseudonymize")
def pseudonymize(req: PseudonymizeRequest) -> PseudonymizedText:
    return pseudonymize_spans(req.text, detect(req))


@app.post("/restore")
def restore_text(req: RestoreRequest) -> RestoreResponse:
    return RestoreResponse(text=restore(req.text, req.mapping))
