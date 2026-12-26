# Cadence — Timetable Manager

A **clean-slate, zero-hardcoded-data** Timetable Manager powered by **Google OR-Tools (CP-SAT)**, **FastAPI**, and a smart auto-detecting **CSV / Excel (.xlsx)** importer.

## Key Features

- **Starts 100% clean** — no preloaded college data or old timetables.
- **Smart Auto-Prediction on Upload** — drop any `.xlsx`, `.xls`, `.csv`, or `.tsv` file (or paste from Excel/Google Sheets) with *any* header names. Automatically predicts:
  - Column roles (section, year, course, faculty, working hours, lab/room, phone, cabin, max/day, day/period locks)
  - Faculty names, weekly working hours, free hours & recommended max/day
  - Sections/classes, assigned working hours & **FREE hours/week**
  - Labs vs classrooms & contiguous lab block sizes
  - Existing Day × Period schedule grids (multi-sheet Excel supported!)
- **Google OR-Tools CP-SAT Engine** — guarantees **0 teacher overlaps** and **0 lab/room clashes** across all sections and years.
- **6-Point Verification Report + Free Finder** — audits teacher overlaps, lab availability, exact weekly hours, contiguous blocks, locked slots, and faculty rules; plus a live **Free Class / Free Faculty / Free Lab Finder** for any day & period.
- **Voice (🎤) & Text Command Bar** — speak or type edits (with optional local **Ollama** upgrade).

## Quick Start

```powershell
cd C:\Users\ELCOT\.gemini\antigravity\scratch\timetable_generator
python server.py
```

Open **http://127.0.0.1:8090** in your browser and drop your CSV or Excel sheet!
