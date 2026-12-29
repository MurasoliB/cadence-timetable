# Cadence — Automatic College Timetable Generator

**Live App:** [cadence-timetable.vercel.app](https://cadence-timetable.vercel.app/) · **About:** [cadence-timetable.vercel.app/about](https://cadence-timetable.vercel.app/about)

Cadence is a free, open-source **academic timetable manager** powered by **Google OR-Tools (CP-SAT)** and **FastAPI**. Upload any **CSV, TSV, or Excel (`.xlsx`)** department sheet and generate mathematically verified, **zero-clash**, workload-balanced timetables in seconds.

---

## Why Cadence?

Manual college timetabling across multiple years and sections is slow and error-prone — and AI chatbots (LLMs) frequently hallucinate double-bookings. **Cadence** uses a real **CP-SAT constraint solver** to *prove* zero teacher and lab overlaps while keeping faculty schedules fair.

## Key Features

- **Smart CSV / Excel Auto-Detection** — No fixed template required. Automatically predicts columns, classes/sections, faculty names, weekly working hours, free hours, labs, and block sizes.
- **Zero-Clash Guarantee (CP-SAT)** — Prevents teacher double-bookings across all years/sections and protects shared lab room capacity.
- **Strict Lab & Theory Structure** — Keeps 3-hour labs inside clean Morning (`P2–P4`) or Afternoon (`P5–P7`) windows (never splitting across lunch or Saturday), max 1 lab/day/section, and max 1 hr/day per core theory subject.
- **Faculty Anti-Burnout Fairness** — Balances daily teaching hours, avoids back-to-back heavy or lab days, discourages theory right next to a 3-hour lab, and computes a live **Pressure Score (`0–100`)**.
- **8-Point Verification Audit & Free Finder** — Independently checks every slot and lets you query **free classes, free faculty, and free rooms/labs** for any day & period.
- **Voice & Text Command Bar** — Speak or type schedule updates (e.g., *"Make Dr. Ravi unavailable Friday morning"*) with one-click **Undo**. Auto-upgrades to local **Ollama** if installed.
- **4 Themes & A4 Landscape Print PDF** — Includes `Oxford Navy`, `Warm Sunset`, `Forest Emerald`, and `Midnight Dark` modes, plus bordered A4 Landscape print sheets with course legend and signature lines.

## Tech Stack

- **Solver:** Google OR-Tools (`CP-SAT`)
- **Backend:** Python, FastAPI, `openpyxl` (zero `pandas` dependency for lean serverless deploys)
- **Frontend:** Vanilla HTML/CSS/JS (`Fraunces` + `DM Sans`)
- **Hosting:** Vercel (`@vercel/python`)

## Run Locally

```bash
git clone https://github.com/MurasoliB/cadence-timetable.git
cd cadence-timetable
pip install -r requirements.txt
python server.py
```

Open **http://127.0.0.1:8090** in your browser.

## Author

Created by **[Murasoli B](https://github.com/MurasoliB)** · [balajimurasoli@gmail.com](mailto:balajimurasoli@gmail.com)
