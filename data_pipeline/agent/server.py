"""
Runs the Dissent Explorer and the agent together.

    cd agent
    ../.venv/bin/uvicorn server:app --port 8000
    open http://localhost:8000
"""
from pathlib import Path

from datetime import date

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import graph
from data_tools import DATA, influence, load

HERE = Path(__file__).resolve().parent
app = FastAPI(title="Overruled, Eventually agent")


class Ask(BaseModel):
    text: str
    as_of: date | None = None     # only use dissents and later cases from before this date's year


class InfluenceAsk(BaseModel):
    key: str                      # dissent id, e.g. "cap_6204722#4"
    as_of: date | None = None     # only show later cases from before this date's year


@app.get("/api/health")
def health():
    return {"ok": True, "model": graph.OLLAMA_MODEL, "model_running": graph.model_available()}


@app.post("/api/ask")
def ask(body: Ask):
    out = graph.run(body.text[:4000], str(body.as_of) if body.as_of else None)
    return {k: out.get(k) for k in ("as_of", "issue", "area", "terms", "hits", "stats", "treatment_stats",
                                   "explanation", "summary", "model_used", "steps")}


@app.post("/api/influence")      # POST, because dissent ids contain "#"
def dissent_treatment(body: InfluenceAsk):
    return influence(body.key, str(body.as_of) if body.as_of else None, load())


# the page expects its data at data/index.json and data/explorer.json
@app.get("/data/index.json")
def index_json():
    return FileResponse(DATA / "search_index.json")


@app.get("/data/explorer.json")
def explorer_json():
    return FileResponse(DATA / "explorer_data.json")


@app.get("/data/case_info.json")
def case_info_json():
    f = DATA / "case_info.json"
    return FileResponse(f) if f.exists() else {}


app.mount("/", StaticFiles(directory=HERE / "web", html=True), name="web")
