"""
Smart Auto-Detecting CSV / TSV / Excel Spreadsheet Importer (zero pandas dependency).

Uses pure Python `csv` + `openpyxl` so serverless deployments (e.g. Vercel) stay lean.
Upload ANY .csv, .tsv, or .xlsx workbook (single sheet or multi-sheet) or paste
directly from Excel / Google Sheets. Automatically predicts:
- Column roles (section, year, course code, course name, faculty, hours/week,
  kind, block size, rooms/labs, phone, cabin, max hrs/day, day, period)
- Multi-sheet roles (faculty, rooms, sections, allocations, locks, grid)
- Short course codes, course kinds (theory/lab/project/fixed), and lab block sizes
- Every unique faculty member + their weekly working hours & recommended max/day
- Every class/section + assigned working hours + FREE hours per week
- Every classroom & lab room + capacity
- Any locked slots present in Day/Period columns or a Day x Period grid
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import openpyxl

DAY_MAP = {
    "mon": "MON", "monday": "MON",
    "tue": "TUE", "tues": "TUE", "tuesday": "TUE",
    "wed": "WED", "wednesday": "WED",
    "thu": "THU", "thur": "THU", "thurs": "THU", "thursday": "THU",
    "fri": "FRI", "friday": "FRI",
    "sat": "SAT", "saturday": "SAT",
}

FIELD_PATTERNS: Dict[str, List[str]] = {
    "section": [
        r"\bsec(?:tion)?\b", r"^cls$", r"\bclass\s*(?:name|id|sec)?\b", r"\bdiv(?:ision)?\b",
        r"\bbatch\b", r"\bgroup\b", r"\bclass/sec\b", r"\byear\s*&?\s*sec\b",
    ],
    "year": [r"^year$", r"^yr$", r"\bacademic\s*year\b", r"\bsem(?:ester)?\b", r"\byear\s*of\s*study\b"],
    "code": [r"\bsub(?:ject)?\s*code\b", r"\bcourse\s*code\b", r"^code$", r"\babbr(?:eviation)?\b", r"\bshort\s*code\b"],
    "name": [
        r"\bsubject\s*name\b", r"\bcourse\s*name\b", r"\bcourse\s*title\b", r"\bpaper\s*(?:name|title)?\b",
        r"^subject$", r"^sub$", r"^course$", r"^title$", r"\bsubject\b", r"\bcourse\b",
    ],
    "faculty": [
        r"\bfaculty\s*name\b", r"\bstaff\s*name\b", r"\bteacher\s*name\b",
        r"\bhandled\s*by\b", r"\bassigned\s*to\b", r"\binstructor\b", r"\blecturer\b",
        r"\bfaculty\b", r"\bstaff\b", r"\bteacher\b", r"\bprof(?:essor)?\b", r"^name$",
    ],
    "hours": [
        r"\bhours?\s*(?:/|per)\s*w(?:eek|k)\b", r"\bhrs?\s*(?:/|per)\s*w(?:eek|k)\b",
        r"\bweekly\s*hours?\b", r"\bworking\s*hours?\b", r"\bno\.?\s*of\s*hours?\b",
        r"\bperiods?\s*(?:/|per)\s*w(?:eek|k)\b", r"\bcredits?\b", r"\bload\b",
        r"^hours?$", r"^hrs?$", r"^periods?$", r"\bcount\b",
    ],
    "kind": [r"\btype\b", r"\bkind\b", r"\bcategory\b", r"\bmode\b", r"\btheory\s*/\s*lab\b"],
    "block_size": [r"\bblock\s*size\b", r"^block$", r"\bconsecutive\b", r"\bcontinuous\b", r"\bslot\s*len"],
    "rooms": [r"\blabs?\s*(?:room|no|number|name)?\b", r"\bclass\s*rooms?\b", r"\brooms?\s*(?:no|number|id|name)?\b", r"\bvenues?\b", r"\bhalls?\b", r"\blocations?\b"],
    "phone": [r"\bphone\b", r"\bmobile\b", r"\bcontact\b", r"\bcell\b", r"\bph\.?\s*no\b"],
    "cabin": [r"\bcabin\b", r"\bstaff\s*room\b", r"\boffice\b"],
    "max_hours_per_day": [r"\bmax\s*(?:hrs?|hours?)\s*(?:/|per)?\s*day\b", r"\bdaily\s*limit\b", r"\bmax\s*load\b"],
    "capacity": [r"\bcapacity\b", r"\bseats?\b", r"\bstrength\b", r"\bsize\b"],
    "day": [r"^day$", r"\bweekday\b", r"\bday\s*of\s*week\b"],
    "period": [r"^period$", r"^hour$", r"^slot$", r"\bperiod\s*no\b", r"\bhour\s*no\b"],
    "reason": [r"\breason\b", r"\bnote\b", r"\bremark\b", r"\bcomment\b"],
}


def _norm(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float):
        if math.isnan(val):
            return ""
        if val.is_integer():
            return str(int(val))
    return str(val).strip()


def _detect_header_row(rows: List[List[str]]) -> int:
    best_idx = 0
    best_score = -1
    all_pats = [p for pats in FIELD_PATTERNS.values() for p in pats]
    for i in range(min(10, len(rows))):
        non_empty = [v.lower() for v in rows[i] if v]
        if len(non_empty) < 2:
            continue
        hits = 0
        for v in non_empty:
            if any(re.search(p, v) for p in all_pats):
                hits += 2
            elif v in DAY_MAP:
                hits += 1
        if hits > best_score:
            best_score = hits
            best_idx = i
    return best_idx


def _rows_to_table(raw_rows: List[List[str]]) -> Tuple[List[str], List[Dict[str, str]]]:
    """Strip empty rows/columns, detect header row, and return (columns, row_dicts)."""
    rows = [[_norm(c) for c in r] for r in raw_rows if any(_norm(c) for c in r)]
    if not rows:
        return [], []
    max_len = max(len(r) for r in rows)
    rows = [r + [""] * (max_len - len(r)) for r in rows]

    # Drop completely empty columns
    keep_cols = [j for j in range(max_len) if any(r[j] for r in rows)]
    rows = [[r[j] for j in keep_cols] for r in rows]
    if not rows:
        return [], []

    hdr_idx = _detect_header_row(rows)
    raw_cols = [c or f"col_{j+1}" for j, c in enumerate(rows[hdr_idx])]
    seen: Dict[str, int] = defaultdict(int)
    cols: List[str] = []
    for c in raw_cols:
        seen[c] += 1
        cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")

    records: List[Dict[str, str]] = []
    for r in rows[hdr_idx + 1:]:
        if any(r):
            records.append({cols[j]: r[j] for j in range(len(cols))})
    return cols, records


def _read_sheets_from_bytes(filename: str, data: bytes) -> List[Tuple[str, List[str], List[Dict[str, str]]]]:
    low = filename.lower()
    sheets: List[Tuple[str, List[str], List[Dict[str, str]]]] = []

    if low.endswith(".xlsx") or low.endswith(".xlsm"):
        wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True, read_only=True)
        for sname in wb.sheetnames:
            ws = wb[sname]
            raw_rows = [[_norm(c) for c in row] for row in ws.iter_rows(values_only=True)]
            cols, records = _rows_to_table(raw_rows)
            if records:
                sheets.append((sname, cols, records))
        wb.close()
    else:
        text = data.decode("utf-8-sig", errors="replace")
        sheets.extend(_read_sheets_from_text(text, filename))

    return sheets


def _read_sheets_from_text(text: str, name: str = "Pasted Data") -> List[Tuple[str, List[str], List[Dict[str, str]]]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    delim = "\t" if "\t" in lines[0] else ","
    reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)
    raw_rows = [list(r) for r in reader]
    cols, records = _rows_to_table(raw_rows)
    return [(name, cols, records)] if records else []


def predict_column_mapping(cols: List[str], records: List[Dict[str, str]]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    used_cols = set()
    priority = [
        "code", "hours", "block_size", "max_hours_per_day", "capacity",
        "phone", "cabin", "rooms", "kind", "day", "period", "reason",
        "section", "year", "name", "faculty",
    ]
    for role in priority:
        pats = FIELD_PATTERNS[role]
        best_col = None
        best_score = 0
        for col in cols:
            if col in used_cols:
                continue
            cl = col.lower().strip()
            for idx, p in enumerate(pats):
                if re.search(p, cl):
                    score = len(pats) - idx + (5 if cl == p.strip("^$") else 0)
                    if score > best_score:
                        best_score = score
                        best_col = col
                    break
        if best_col:
            mapping[role] = best_col
            used_cols.add(best_col)

    for col in cols:
        if col in used_cols:
            continue
        vals = [r.get(col, "") for r in records[:20] if r.get(col, "")]
        if not vals:
            continue
        if "faculty" not in mapping and sum(1 for v in vals if re.search(r"\b(dr|mr|ms|mrs|prof)\.?\s+[a-z]", v.lower())) >= max(1, len(vals) // 3):
            mapping["faculty"] = col
            used_cols.add(col)
        elif "hours" not in mapping and sum(1 for v in vals if re.fullmatch(r"\d{1,2}", v) and 1 <= int(v) <= 16) >= max(2, int(len(vals) * 0.7)):
            mapping["hours"] = col
            used_cols.add(col)
        elif "phone" not in mapping and sum(1 for v in vals if re.fullmatch(r"[6-9]\d{9}", re.sub(r"\D", "", v))) >= max(1, len(vals) // 2):
            mapping["phone"] = col
            used_cols.add(col)

    return mapping


def _predict_sheet_role(sheet_name: str, cols: List[str], records: List[Dict[str, str]], mapping: Dict[str, str]) -> str:
    sn = sheet_name.lower()
    if len(cols) > 1:
        first_col_vals = {r.get(cols[0], "").lower() for r in records[:10]}
        if len(first_col_vals & set(DAY_MAP.keys())) >= 3:
            return "grid"
    if "lock" in sn or ("day" in mapping and "period" in mapping and ("name" in mapping or "code" in mapping)):
        return "locks"
    if "room" in sn or "lab" in sn:
        if "capacity" in mapping or ("rooms" in mapping and "hours" not in mapping):
            return "rooms"
    if "faculty" in sn or "staff" in sn or "teacher" in sn:
        if "hours" not in mapping and "name" not in mapping:
            return "faculty"
    if "section" in sn or "class" in sn:
        if "hours" not in mapping and "code" not in mapping and "name" not in mapping:
            return "sections"
    if "hours" in mapping or "code" in mapping or "name" in mapping:
        return "allocations"
    if "faculty" in mapping and ("phone" in mapping or "cabin" in mapping):
        return "faculty"
    if "rooms" in mapping:
        return "rooms"
    if "section" in mapping:
        return "sections"
    return "allocations"


def _make_short_code(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9\s/&-]", " ", name).strip()
    if not clean:
        return "SUB"
    if len(clean) <= 8 and " " not in clean:
        return clean.upper()
    words = [w for w in clean.split() if w.lower() not in {"and", "of", "the", "in", "for", "to", "with", "using", "on", "a", "an"}]
    if not words:
        return clean[:6].upper()
    is_lab = any(w.lower() in {"lab", "laboratory", "practical", "workshop"} for w in words)
    base_words = [w for w in words if w.lower() not in {"lab", "laboratory", "practical", "workshop"}]
    code = base_words[0][:6].upper() if len(base_words) == 1 else "".join(w[0].upper() for w in base_words[:4])
    return f"{code} LAB" if is_lab else code


def _predict_kind(code: str, name: str, raw_kind: str, rooms_text: str) -> str:
    rk = raw_kind.lower()
    if rk in ("theory", "lab", "project", "fixed", "special"):
        return rk
    blob = f"{code} {name} {rk} {rooms_text}".lower()
    if any(k in blob for k in ["lab", "laboratory", "practical", "workshop"]):
        return "lab"
    if any(k in blob for k in ["project", "capstone", "mini project", "thesis", "pw"]):
        return "project"
    if any(k in blob for k in ["exam", "pst", "seminar", "mentor", "open elective", "elective", "fixed", "common"]):
        return "fixed"
    if any(k in blob for k in ["library", "self study", "sports", "placement", "spd", "club", "free"]):
        return "special"
    return "theory"


def _predict_block_size(kind: str, hours: int, raw_block: str) -> int:
    if raw_block and re.fullmatch(r"\d+", raw_block.strip()):
        bs = max(1, int(raw_block.strip()))
        if hours > 0 and hours % bs == 0:
            return bs
    if kind == "lab":
        if hours >= 3 and hours % 3 == 0:
            return 3
        if hours >= 2 and hours % 2 == 0:
            return 2
    if kind == "project":
        if hours >= 2 and hours % 2 == 0:
            return 2
    return 1


def _split_faculty(raw: str) -> List[str]:
    if not raw:
        return []
    if any(sep in raw for sep in (";", "|", "/", "&")):
        parts = re.split(r"[;|/&]+", raw)
    else:
        parts = re.split(r"\s*,\s*|\s+and\s+", raw, flags=re.I)
    return [p.strip() for p in parts if p.strip() and p.strip() not in ("-", "—", "NA", "N/A", "none")]


def _split_rooms(raw: str, default_room: str) -> List[List[str]]:
    if not raw or raw.strip() in ("-", "—", "NA", "N/A"):
        return [[default_room]]
    groups = []
    for alt in raw.split("|"):
        grp = [r.strip() for r in alt.split("+") if r.strip()]
        if grp:
            groups.append(grp)
    return groups or [[default_room]]


def _parse_int(raw: str, default: int = 0) -> int:
    m = re.search(r"\d+", _norm(raw))
    return int(m.group(0)) if m else default


def _default_bell(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    bell = {
        "days": ["MON", "TUE", "WED", "THU", "FRI", "SAT"],
        "start_time": "09:00",
        "period_duration_min": 50,
        "num_periods": 7,
        "breaks": [
            {"after_period": 2, "label": "Break", "duration_min": 15},
            {"after_period": 4, "label": "Lunch", "duration_min": 50},
            {"after_period": 6, "label": "Break", "duration_min": 15},
        ],
    }
    if overrides:
        for k in ("days", "start_time", "period_duration_min", "num_periods", "breaks"):
            if k in overrides and overrides[k] is not None:
                bell[k] = overrides[k]
    return bell


def smart_parse_spreadsheet(
    filename: str = "pasted.csv",
    file_bytes: Optional[bytes] = None,
    pasted_text: Optional[str] = None,
    bell_override: Optional[Dict[str, Any]] = None,
    meta_override: Optional[Dict[str, Any]] = None,
    mapping_overrides: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    if file_bytes is not None:
        sheets = _read_sheets_from_bytes(filename, file_bytes)
    elif pasted_text:
        sheets = _read_sheets_from_text(pasted_text, filename)
    else:
        return {"ok": False, "errors": ["No file or pasted data provided."], "warnings": []}

    if not sheets:
        return {"ok": False, "errors": ["Could not find any non-empty rows in the uploaded sheet."], "warnings": []}

    bell = _default_bell(bell_override)
    total_weekly_slots = len(bell["days"]) * int(bell["num_periods"])

    meta = {
        "institution": (meta_override or {}).get("institution") or filename.rsplit(".", 1)[0],
        "department": (meta_override or {}).get("department") or "Department Timetable",
        "programme": (meta_override or {}).get("programme") or "",
        "academic_year": (meta_override or {}).get("academic_year") or "2026-2027",
        "year_label": (meta_override or {}).get("year_label") or "Imported from Sheet",
        "semester": (meta_override or {}).get("semester") or "",
    }

    sheet_summaries: List[Dict[str, Any]] = []
    faculty_dir_map: Dict[str, Dict[str, Any]] = {}
    faculty_rules: List[Dict[str, Any]] = []
    rooms_map: Dict[str, Dict[str, Any]] = {}
    sections_map: Dict[str, Dict[str, Any]] = {}
    locked_slots: List[Dict[str, Any]] = []

    def _ensure_faculty(name: str, phone: str = "", cabin: str = "", max_day: int = 0):
        key = name.strip()
        if not key:
            return
        if key not in faculty_dir_map:
            faculty_dir_map[key] = {"name": key, "phone": phone, "cabin": cabin}
        else:
            if phone and not faculty_dir_map[key]["phone"]:
                faculty_dir_map[key]["phone"] = phone
            if cabin and not faculty_dir_map[key]["cabin"]:
                faculty_dir_map[key]["cabin"] = cabin
        if max_day > 0:
            faculty_rules[:] = [
                r for r in faculty_rules if not (r.get("type") == "max_hours_per_day" and r.get("faculty") == key)
            ]
            faculty_rules.append({"type": "max_hours_per_day", "faculty": key, "value": max_day})

    def _ensure_room(rid: str, rtype: str = "classroom", cap: int = 0):
        key = rid.strip()
        if not key:
            return
        if rtype not in ("classroom", "lab"):
            rtype = "lab" if any(k in key.lower() for k in ("lab", "cc", "audio", "comp")) else "classroom"
        if key not in rooms_map:
            rooms_map[key] = {"id": key, "type": rtype, "capacity": cap or (35 if rtype == "lab" else 65)}
        elif rtype == "lab":
            rooms_map[key]["type"] = "lab"

    def _ensure_section(sid: str, label: str = "", classroom: str = "") -> Dict[str, Any]:
        key = sid.strip()
        if key not in sections_map:
            rm = classroom.strip() or f"Room-{key}"
            sections_map[key] = {
                "id": key,
                "label": label.strip() or key,
                "classroom": rm,
                "advisors": [],
                "courses": [],
            }
            _ensure_room(rm, "classroom")
        elif classroom.strip():
            sections_map[key]["classroom"] = classroom.strip()
            _ensure_room(classroom.strip(), "classroom")
        return sections_map[key]

    for sname, cols, records in sheets:
        auto_map = predict_column_mapping(cols, records)
        if mapping_overrides and sname in mapping_overrides:
            for k, v in mapping_overrides[sname].items():
                if v and v in cols:
                    auto_map[k] = v
                elif v == "":
                    auto_map.pop(k, None)

        role = _predict_sheet_role(sname, cols, records, auto_map)
        sheet_summaries.append({
            "sheet_name": sname,
            "role": role,
            "rows": len(records),
            "columns": cols,
            "detected_mapping": auto_map,
            "preview": records[:5],
        })

        def g(row: Dict[str, str], field: str) -> str:
            col = auto_map.get(field)
            return _norm(row.get(col, "")) if col else ""

        if role == "faculty":
            for row in records:
                fname = g(row, "faculty") or g(row, "name")
                if fname:
                    _ensure_faculty(fname, g(row, "phone"), g(row, "cabin"), _parse_int(g(row, "max_hours_per_day")))

        elif role == "rooms":
            for row in records:
                rid = g(row, "rooms") or g(row, "name")
                if rid:
                    rt = g(row, "kind").lower() or ("lab" if any(k in rid.lower() for k in ("lab", "cc", "audio", "comp")) else "classroom")
                    _ensure_room(rid, rt, _parse_int(g(row, "capacity")))

        elif role == "sections":
            for row in records:
                sid = g(row, "section") or g(row, "name")
                yr = g(row, "year")
                if yr and sid and yr.lower() not in sid.lower():
                    sid = f"{yr}-{sid}"
                if sid:
                    _ensure_section(sid, sid, g(row, "rooms"))

        elif role == "locks":
            for row in records:
                sid = g(row, "section") or "ALL"
                yr = g(row, "year")
                if sid != "ALL" and yr and yr.lower() not in sid.lower():
                    sid = f"{yr}-{sid}"
                d_raw = g(row, "day").lower()
                day = DAY_MAP.get(d_raw, d_raw.upper()[:3])
                per = _parse_int(g(row, "period"))
                crs = g(row, "code") or g(row, "name")
                if day in bell["days"] and 1 <= per <= int(bell["num_periods"]) and crs:
                    locked_slots.append({
                        "section": sid,
                        "day": day,
                        "period": per,
                        "course": crs.upper(),
                        "reason": g(row, "reason") or f"Imported from {sname}",
                    })

        elif role == "grid":
            sec_id = sname.strip() or "Section-A"
            sec = _ensure_section(sec_id, sec_id)
            day_col = cols[0]
            period_cols = cols[1:]
            grid_counts: Dict[str, int] = defaultdict(int)
            for row in records:
                day = DAY_MAP.get(row.get(day_col, "").lower())
                if not day or day not in bell["days"]:
                    continue
                for p_idx, pcol in enumerate(period_cols, start=1):
                    if p_idx > int(bell["num_periods"]):
                        break
                    val = row.get(pcol, "").strip()
                    if not val or val in ("-", "—", "FREE", "BREAK", "LUNCH"):
                        continue
                    code = val.upper()
                    locked_slots.append({
                        "section": sec_id,
                        "day": day,
                        "period": p_idx,
                        "course": code,
                        "reason": f"Grid import ({sname})",
                    })
                    grid_counts[code] += 1
            for code, cnt in grid_counts.items():
                sec["courses"].append({
                    "code": code,
                    "course_code": code,
                    "name": code,
                    "kind": _predict_kind(code, code, "", ""),
                    "hours_per_week": cnt,
                    "block_size": 1,
                    "faculty": [],
                    "room_choices": [[sec["classroom"]]],
                })

        else:
            for row in records:
                raw_sec = g(row, "section")
                raw_yr = g(row, "year")
                sid = f"{raw_yr}-{raw_sec}" if (raw_sec and raw_yr and raw_yr.lower() not in raw_sec.lower()) else (raw_sec or raw_yr or "CLASS-A")

                course_name = g(row, "name")
                course_code = g(row, "code")
                if not course_name and not course_code:
                    continue
                if not course_name:
                    course_name = course_code
                if not course_code:
                    course_code = _make_short_code(course_name)
                code_upper = course_code.upper()

                fac_list = _split_faculty(g(row, "faculty"))
                phone = g(row, "phone")
                cabin = g(row, "cabin")
                max_day = _parse_int(g(row, "max_hours_per_day"))
                for f in fac_list:
                    _ensure_faculty(f, phone if len(fac_list) == 1 else "", cabin if len(fac_list) == 1 else "", max_day)

                raw_rooms = g(row, "rooms")
                kind = _predict_kind(code_upper, course_name, g(row, "kind"), raw_rooms)
                sec_classroom = raw_rooms.split("|")[0].split("+")[0].strip() if (kind == "theory" and raw_rooms) else ""
                sec = _ensure_section(sid, sid, sec_classroom)

                hours = _parse_int(g(row, "hours"), default=0)
                if hours <= 0:
                    hours = 3 if kind == "lab" else 4
                    warnings.append(f"{sid} / {code_upper}: missing hours — predicted {hours} hrs/week.")

                block_size = _predict_block_size(kind, hours, g(row, "block_size"))
                if hours % block_size != 0:
                    block_size = 1

                room_choices = _split_rooms(raw_rooms, sec["classroom"])
                for grp in room_choices:
                    for rm in grp:
                        _ensure_room(rm, "lab" if kind == "lab" else "classroom")

                d_raw = g(row, "day").lower()
                per_val = _parse_int(g(row, "period"))
                if d_raw in DAY_MAP and 1 <= per_val <= int(bell["num_periods"]):
                    locked_slots.append({
                        "section": sid,
                        "day": DAY_MAP[d_raw],
                        "period": per_val,
                        "course": code_upper,
                        "reason": g(row, "reason") or "Locked from sheet",
                    })

                sec["courses"].append({
                    "code": code_upper,
                    "course_code": code_upper,
                    "name": course_name,
                    "kind": kind,
                    "hours_per_week": hours,
                    "block_size": block_size,
                    "faculty": fac_list,
                    "room_choices": room_choices,
                })

    sections = list(sections_map.values())
    if not sections:
        errors.append("No classes/sections could be detected. Make sure the sheet has a Course/Subject column.")
    total_allocs = sum(len(s["courses"]) for s in sections)
    if total_allocs == 0:
        errors.append("No courses could be extracted from the sheet.")

    faculty_hours: Dict[str, int] = defaultdict(int)
    faculty_sections: Dict[str, set] = defaultdict(set)
    for sec in sections:
        for c in sec["courses"]:
            for f in c.get("faculty", []):
                faculty_hours[f] += int(c["hours_per_week"])
                faculty_sections[f].add(sec["id"])

    num_days = max(1, len(bell["days"]))
    predicted_faculty = []
    for fname in sorted(faculty_dir_map.keys()):
        hrs = faculty_hours.get(fname, 0)
        rec_max = min(int(bell["num_periods"]), max(2, math.ceil(hrs / num_days) + 1)) if hrs > 0 else 4
        info = faculty_dir_map[fname]
        predicted_faculty.append({
            "name": fname,
            "phone": info.get("phone", ""),
            "cabin": info.get("cabin", ""),
            "weekly_hours": hrs,
            "free_hours_per_week": max(0, total_weekly_slots - hrs),
            "sections": sorted(faculty_sections.get(fname, set())),
            "recommended_max_per_day": rec_max,
        })
    predicted_faculty.sort(key=lambda x: -x["weekly_hours"])

    predicted_sections = []
    for sec in sections:
        assigned = sum(int(c["hours_per_week"]) for c in sec["courses"])
        free = total_weekly_slots - assigned
        if free < 0:
            warnings.append(
                f"Section {sec['id']} has {assigned} assigned hrs/week, exceeding {total_weekly_slots} weekly slots."
            )
        predicted_sections.append({
            "id": sec["id"],
            "classroom": sec["classroom"],
            "courses_count": len(sec["courses"]),
            "labs_count": sum(1 for c in sec["courses"] if c["kind"] == "lab"),
            "assigned_hours": assigned,
            "total_slots": total_weekly_slots,
            "free_hours": max(0, free),
            "overflow": abs(free) if free < 0 else 0,
        })

    predicted_labs = [r for r in rooms_map.values() if r["type"] == "lab"]
    predicted_classrooms = [r for r in rooms_map.values() if r["type"] == "classroom"]

    config = {
        "meta": meta,
        "bell_schedule": bell,
        "rooms": list(rooms_map.values()),
        "faculty_directory": sorted(faculty_dir_map.values(), key=lambda x: x["name"]),
        "sections": sections,
        "locked_slots": locked_slots,
        "faculty_rules": faculty_rules,
        "preferences": {
            "max_same_theory_per_day": 1,
            "avoid_same_day_multiple_labs": True,
            "prefer_lab_blocks_in_allowed_windows": True,
            "lab_start_periods": [2, 5] if int(bell["num_periods"]) >= 7 else [1, 4],
            "strict_lab_windows": True,
            "no_saturday_labs": True,
            "max_one_lab_per_section_day": True,
            "core_theory_once_per_day": True,
            "avoid_saturday_theory": True,
            "balance_faculty_workload": True,
            "avoid_back_to_back_heavy_days": True,
            "avoid_consecutive_classes": True,
            "time_limit_seconds": 20,
        },
    }

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "config": config,
        "sheets": sheet_summaries,
        "predictions": {
            "total_weekly_slots": total_weekly_slots,
            "faculty_count": len(predicted_faculty),
            "sections_count": len(predicted_sections),
            "allocations_count": total_allocs,
            "labs_count": len(predicted_labs),
            "classrooms_count": len(predicted_classrooms),
            "locks_count": len(locked_slots),
            "faculty": predicted_faculty,
            "sections": predicted_sections,
            "labs": predicted_labs,
            "classrooms": predicted_classrooms,
        },
    }
