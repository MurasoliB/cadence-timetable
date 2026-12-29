"""
FastAPI backend for the Smart AI + CP-SAT Timetable Manager.

Starts 100% clean (no hardcoded/old data).
Upload ANY .csv, .tsv, or .xlsx sheet (or paste from Excel/Google Sheets)
to auto-predict faculty, sections, working hours, free hours, and labs,
then generate & verify a clash-free timetable with Google OR-Tools CP-SAT.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from nlp_parser import get_ollama_status, parse_and_apply_command
from smart_sheet_importer import smart_parse_spreadsheet
from solver import compute_period_times, solve_timetable

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Cadence — Timetable Manager", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def empty_config() -> Dict[str, Any]:
    """Return a completely clean, empty timetable configuration."""
    return {
        "meta": {
            "institution": "My Institution",
            "department": "Upload CSV / Excel to begin",
            "programme": "",
            "academic_year": "2026-2027",
            "year_label": "Clean Workspace",
            "semester": "",
        },
        "bell_schedule": {
            "days": ["MON", "TUE", "WED", "THU", "FRI", "SAT"],
            "start_time": "09:00",
            "period_duration_min": 50,
            "num_periods": 7,
            "breaks": [
                {"after_period": 2, "label": "Break", "duration_min": 15},
                {"after_period": 4, "label": "Lunch", "duration_min": 50},
                {"after_period": 6, "label": "Break", "duration_min": 15},
            ],
        },
        "rooms": [],
        "faculty_directory": [],
        "sections": [],
        "locked_slots": [],
        "faculty_rules": [],
        "preferences": {
            "max_same_theory_per_day": 1,
            "avoid_same_day_multiple_labs": True,
            "prefer_lab_blocks_in_allowed_windows": True,
            "lab_start_periods": [2, 5],
            "time_limit_seconds": 30,
        },
    }


@app.get("/about")
def serve_about():
    about_path = STATIC_DIR / "about.html"
    if not about_path.exists():
        raise HTTPException(status_code=404, detail="About page not found")
    return FileResponse(about_path, media_type="text/html")


@app.get("/robots.txt")
def serve_robots():
    return FileResponse(STATIC_DIR / "robots.txt", media_type="text/plain")


@app.get("/llms.txt")
def serve_llms():
    return FileResponse(STATIC_DIR / "llms.txt", media_type="text/plain")


@app.get("/sitemap.xml")
def serve_sitemap():
    return FileResponse(STATIC_DIR / "sitemap.xml", media_type="application/xml")


@app.get("/manifest.webmanifest")
def serve_manifest():
    return FileResponse(STATIC_DIR / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/og-image.png")
def serve_og_image():
    return FileResponse(STATIC_DIR / "og-image.png", media_type="image/png")


@app.get("/icon-192.png")
def serve_icon_192():
    return FileResponse(STATIC_DIR / "icon-192.png", media_type="image/png")


@app.get("/icon-512.png")
def serve_icon_512():
    return FileResponse(STATIC_DIR / "icon-512.png", media_type="image/png")


INDEXNOW_KEY = "b3db41158ba3a1516d2a920cac768767"


@app.get(f"/{INDEXNOW_KEY}.txt")
def serve_indexnow_key():
    key_path = STATIC_DIR / f"{INDEXNOW_KEY}.txt"
    if not key_path.exists():
        raise HTTPException(status_code=404, detail="IndexNow key not found")
    return FileResponse(key_path, media_type="text/plain")


@app.get("/google7ca0612b07e870ad.html")
def serve_google_verification():
    verify_path = STATIC_DIR / "google7ca0612b07e870ad.html"
    if not verify_path.exists():
        raise HTTPException(status_code=404, detail="Verification file not found")
    return FileResponse(verify_path, media_type="text/html")


@app.get("/favicon.ico")
def serve_favicon_ico():
    ico_path = STATIC_DIR / "favicon.ico"
    if ico_path.exists():
        return FileResponse(ico_path, media_type="image/x-icon")
    fav_path = STATIC_DIR / "favicon.svg"
    if not fav_path.exists():
        raise HTTPException(status_code=404, detail="Favicon not found")
    return FileResponse(fav_path, media_type="image/svg+xml")


@app.get("/favicon.svg")
def serve_favicon_svg():
    fav_path = STATIC_DIR / "favicon.svg"
    if not fav_path.exists():
        raise HTTPException(status_code=404, detail="Favicon not found")
    return FileResponse(fav_path, media_type="image/svg+xml")


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI file not found")
    return FileResponse(index_path)


@app.get("/api/default-config")
def get_default_config() -> Dict[str, Any]:
    return empty_config()


@app.post("/api/preview-bell")
def preview_bell(bell: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return compute_period_times(bell)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid bell schedule: {exc}")


@app.get("/api/ollama-status")
def ollama_status() -> Dict[str, Any]:
    return get_ollama_status()


@app.post("/api/smart-upload")
async def smart_upload(
    file: UploadFile = File(...),
    bell_json: Optional[str] = Form(None),
    meta_json: Optional[str] = Form(None),
    mapping_json: Optional[str] = Form(None),
    auto_solve: bool = Form(True),
) -> Dict[str, Any]:
    try:
        data = await file.read()
        bell = json.loads(bell_json) if bell_json else None
        meta = json.loads(meta_json) if meta_json else None
        mapping = json.loads(mapping_json) if mapping_json else None
        parsed = smart_parse_spreadsheet(
            filename=file.filename or "upload.csv",
            file_bytes=data,
            bell_override=bell,
            meta_override=meta,
            mapping_overrides=mapping,
        )
        result = None
        if parsed["ok"] and auto_solve:
            result = solve_timetable(parsed["config"])
        return {**parsed, "result": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse uploaded file: {exc}")


@app.post("/api/smart-paste")
def smart_paste(payload: Dict[str, Any]) -> Dict[str, Any]:
    text = str(payload.get("text", "")).strip()
    if not text:
        raise HTTPException(status_code=400, detail="Pasted data is empty.")
    try:
        parsed = smart_parse_spreadsheet(
            filename=str(payload.get("filename") or "pasted_sheet.csv"),
            pasted_text=text,
            bell_override=payload.get("bell_schedule"),
            meta_override=payload.get("meta"),
            mapping_overrides=payload.get("mapping_overrides"),
        )
        result = None
        if parsed["ok"] and payload.get("auto_solve", True):
            result = solve_timetable(parsed["config"])
        return {**parsed, "result": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse pasted data: {exc}")


@app.post("/api/command")
def run_command_endpoint(payload: Dict[str, Any]) -> Dict[str, Any]:
    command = str(payload.get("command", "")).strip()
    if not command:
        raise HTTPException(status_code=400, detail="Command text is empty.")
    config = payload.get("config")
    if not isinstance(config, dict):
        raise HTTPException(status_code=400, detail="Missing timetable config.")
    preferred_model = payload.get("model")

    parsed = parse_and_apply_command(
        command=command,
        config=config,
        default_config=empty_config(),
        preferred_model=preferred_model,
    )
    if not parsed["ok"]:
        return {
            "ok": False,
            "engine": parsed["engine"],
            "ollama": parsed["ollama"],
            "summaries": [],
            "warnings": parsed["warnings"],
            "actions": [],
            "config": config,
            "result": None,
        }

    new_cfg = parsed["config"]
    result = solve_timetable(new_cfg)
    return {
        "ok": True,
        "engine": parsed["engine"],
        "ollama": parsed["ollama"],
        "actions": parsed["actions"],
        "summaries": parsed["summaries"],
        "warnings": parsed["warnings"],
        "config": new_cfg,
        "result": result,
    }


@app.post("/api/generate")
def generate(config: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return solve_timetable(config)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Solver error: {exc}")


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8090, reload=True)
