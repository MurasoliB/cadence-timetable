"""
Hybrid Natural-Language Command Parser for the CP-SAT Timetable Generator.

1. If local Ollama (http://127.0.0.1:11434) is running with a model installed,
   uses Ollama Structured JSON Output to convert natural English/Tanglish
   instructions into timetable actions.
2. Otherwise (or as fallback), uses a fast built-in deterministic NLP parser
   with fuzzy matching for faculty names, courses, sections, days, periods,
   bell timings, locks, and faculty constraints.
"""

from __future__ import annotations

import copy
import json
import re
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

OLLAMA_BASE = "http://127.0.0.1:11434"

DAY_ALIASES = {
    "mon": "MON", "monday": "MON",
    "tue": "TUE", "tues": "TUE", "tuesday": "TUE",
    "wed": "WED", "wednesday": "WED",
    "thu": "THU", "thur": "THU", "thurs": "THU", "thursday": "THU",
    "fri": "FRI", "friday": "FRI",
    "sat": "SAT", "saturday": "SAT",
}

ORDINAL_MAP = {
    "first": 1, "1st": 1, "one": 1,
    "second": 2, "2nd": 2, "two": 2,
    "third": 3, "3rd": 3, "three": 3,
    "fourth": 4, "4th": 4, "four": 4,
    "fifth": 5, "5th": 5, "five": 5,
    "sixth": 6, "6th": 6, "six": 6,
    "seventh": 7, "7th": 7, "seven": 7,
    "eighth": 8, "8th": 8, "eight": 8,
    "ninth": 9, "9th": 9, "nine": 9,
}

COURSE_SYNONYMS = {
    "design and analysis": "DAA",
    "algorithm": "DAA",
    "algorithms": "DAA",
    "operating system": "OS",
    "operating systems": "OS",
    "database lab": "DBMS/PY LAB",
    "dbms lab": "DBMS/PY LAB",
    "dbms/py lab": "DBMS/PY LAB",
    "python lab": "DBMS/PY LAB",
    "py lab": "DBMS/PY LAB",
    "dbms/py": "DBMS/PY LAB",
    "database": "DBMS",
    "python": "PY",
    "discrete math": "DM",
    "discrete": "DM",
    "maths": "DM",
    "math": "DM",
    "communication skill": "CSL LAB",
    "communication lab": "CSL LAB",
    "csl lab": "CSL LAB",
    "csl": "CSL LAB",
    "disaster": "DIS",
    "mini project": "PW",
    "project work": "PW",
    "project": "PW",
    "professional skill": "PST",
    "pst exam": "PST",
    "personality": "SPD",
    "seminar": "SEM",
    "mentoring": "MH",
    "mentor": "MH",
    "ccoa": "CCOA",
}

HONORIFICS = {"dr", "mr", "ms", "mrs", "prof", "sir", "mam", "maam", "madam"}


def get_ollama_status(timeout: float = 0.7) -> Dict[str, Any]:
    """Detect whether local Ollama is reachable and list installed models."""
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            preferred = _pick_best_model(models)
            return {
                "available": bool(models),
                "running": True,
                "models": models,
                "default_model": preferred,
            }
    except Exception:
        return {"available": False, "running": False, "models": [], "default_model": None}


def _pick_best_model(models: List[str]) -> Optional[str]:
    if not models:
        return None
    priority = ["qwen3", "qwen2.5", "llama3.1", "llama3.2", "gemma3", "gemma4", "mistral"]
    for pref in priority:
        for m in models:
            if m.lower().startswith(pref) and "vl" not in m.lower():
                return m
    return models[0]


def _all_faculty(config: Dict[str, Any]) -> List[str]:
    s = set()
    for entry in config.get("faculty_directory", []):
        name = entry.get("name", "").strip() if isinstance(entry, dict) else str(entry).strip()
        if name:
            s.add(name)
    for sec in config.get("sections", []):
        for c in sec.get("courses", []):
            for f in c.get("faculty", []):
                if f.strip():
                    s.add(f.strip())
    return sorted(s)


def _all_courses(config: Dict[str, Any]) -> List[str]:
    s = set()
    for sec in config.get("sections", []):
        for c in sec.get("courses", []):
            s.add(c["code"])
    return sorted(s)


def _clean_tokens(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if t not in HONORIFICS and len(t) > 1]


def _match_faculty(text: str, config: Dict[str, Any]) -> Optional[str]:
    tl = text.lower()
    facs = _all_faculty(config)

    # Exact substring match first
    for f in sorted(facs, key=len, reverse=True):
        if f.lower() in tl:
            return f

    # Distinctive token match (e.g., "sruthi", "nithya", "roopa", "vishnu priya")
    best_fac = None
    best_score = 0.0
    text_toks = set(_clean_tokens(tl))
    for f in facs:
        ftoks = _clean_tokens(f)
        if not ftoks:
            continue
        # Score based on matched tokens
        matched = [t for t in ftoks if t in text_toks]
        if matched:
            score = len(matched) * 1.5 + (len(matched) / len(ftoks))
            if score > best_score:
                best_score = score
                best_fac = f
        else:
            # Fuzzy fallback for voice transcription typos
            for tt in text_toks:
                if len(tt) < 4:
                    continue
                for ft in ftoks:
                    if len(ft) < 4:
                        continue
                    ratio = SequenceMatcher(None, tt, ft).ratio()
                    if ratio >= 0.80 and ratio > best_score:
                        best_score = ratio
                        best_fac = f

    return best_fac


def _match_section(text: str, config: Dict[str, Any]) -> Optional[str]:
    tl = text.lower()
    sections = config.get("sections", [])
    sec_ids = [s["id"] for s in sections]

    if re.search(r"\b(all\s+sections?|all\s+classes?|every\s+section|everyone|all\s+years?)\b", tl):
        return "ALL"

    # Exact id match (e.g. "ii-it-a")
    for sid in sorted(sec_ids, key=len, reverse=True):
        if sid.lower() in tl:
            return sid

    # Friendly patterns like "sec a", "section b", "it a", "a section", "2nd year c"
    m = re.search(r"\b(?:sec(?:tion)?|class|it|year\s*\w*)\s*[-:]?\s*([a-z])\b", tl)
    if not m:
        m = re.search(r"\b([a-z])\s+sec(?:tion)?\b", tl)
    if m:
        letter = m.group(1).upper()
        for sid in sec_ids:
            if sid.upper().endswith("-" + letter) or sid.upper().endswith(" " + letter):
                return sid

    return None


def _match_course(text: str, config: Dict[str, Any]) -> Optional[str]:
    tl = text.lower()
    courses = _all_courses(config)

    # Check multi-word synonyms longest-first
    for phrase, code in sorted(COURSE_SYNONYMS.items(), key=lambda x: len(x[0]), reverse=True):
        if phrase in tl and code in courses:
            return code

    # Exact course code match (word-boundary)
    for code in sorted(courses, key=len, reverse=True):
        pat = r"\b" + re.escape(code.lower()) + r"\b"
        if re.search(pat, tl):
            return code

    return None


def _match_days(text: str, valid_days: List[str]) -> List[str]:
    tl = text.lower()
    if re.search(r"\b(all\s+days?|every\s+day|everyday|daily)\b", tl):
        return ["ALL"]
    if re.search(r"\bweekdays?\b", tl):
        return [d for d in valid_days if d != "SAT"]

    found = []
    for word, code in DAY_ALIASES.items():
        if code in valid_days and re.search(r"\b" + word + r"\b", tl):
            if code not in found:
                found.append(code)
    return found


def _match_periods(text: str, num_periods: int) -> List[int]:
    tl = text.lower()
    found: List[int] = []

    if re.search(r"\b(morning|forenoon|fn)\b", tl):
        return list(range(1, min(4, num_periods) + 1))
    if re.search(r"\b(afternoon|an)\b", tl):
        return list(range(min(5, num_periods), num_periods + 1))
    if re.search(r"\b(last\s+(?:hour|period)|final\s+(?:hour|period))\b", tl):
        return [num_periods]

    # Range: "period 3 to 4", "p3-p4", "periods 2-4"
    for m in re.finditer(r"\b(?:p|period|periods|hour|hours|hr|hrs)?\s*(\d)\s*(?:to|-|–|through)\s*(?:p|period|hour|hr)?\s*(\d)\b", tl):
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= b <= num_periods:
            for p in range(a, b + 1):
                if p not in found:
                    found.append(p)

    # List / single: "p1", "period 3 and 4", "hour 5"
    for m in re.finditer(r"\b(?:p|period|periods|hour|hours|hr|hrs)\s*(\d)(?:\s*(?:,|and|&)\s*(?:p|period|hour|hr)?\s*(\d))*\b", tl):
        for g in re.findall(r"\d", m.group(0)):
            p = int(g)
            if 1 <= p <= num_periods and p not in found:
                found.append(p)

    # Ordinals: "1st hour", "first period", "3rd and 4th hour"
    for word, p in ORDINAL_MAP.items():
        if p <= num_periods and re.search(r"\b" + word + r"\s+(?:hour|hr|period)\b", tl):
            if p not in found:
                found.append(p)
        elif p <= num_periods and re.search(r"\b" + word + r"\s+(?:and|&|,)\s+(?:\w+\s+)?(?:hour|hr|period)\b", tl):
            if p not in found:
                found.append(p)

    # Standalone "p1", "p2" etc. already covered, also check "1st" right before "for"
    if not found:
        for word, p in ORDINAL_MAP.items():
            if p <= num_periods and re.search(r"\b" + word + r"\b", tl):
                if p not in found:
                    found.append(p)

    return sorted(found)


def _parse_time_24h(text: str) -> Optional[str]:
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", text.lower())
    if not m:
        m2 = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text.lower())
        if not m2:
            return None
        hh, mm = int(m2.group(1)), int(m2.group(2))
        return f"{hh:02d}:{mm:02d}"
    hh = int(m.group(1))
    mm = int(m.group(2) or 0)
    ap = m.group(3)
    if ap == "pm" and hh < 12:
        hh += 12
    if ap == "am" and hh == 12:
        hh = 0
    return f"{hh:02d}:{mm:02d}"


def _rule_based_parse(command: str, config: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Deterministic NLP parser returning (actions, warnings)."""
    valid_days = config["bell_schedule"]["days"]
    num_periods = int(config["bell_schedule"]["num_periods"])
    text = command.strip()
    tl = text.lower()
    actions: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if re.search(r"\b(reset\s+(?:all|timetable|default)|restore\s+default)\b", tl):
        return ([{"action": "reset_default"}], [])

    if re.search(r"\b(start\s+from\s+scratch|new\s+blank\s+timetable|blank\s+timetable|clear\s+timetable|create\s+from\s+scratch)\b", tl):
        return ([{"action": "start_scratch"}], [])

    if re.search(r"\b(clear|delete|remove)\s+all\s+(?:custom\s+)?rules\b", tl):
        return ([{"action": "clear_rules"}], [])

    # Bell schedule changes (start time, period duration, break duration, days)
    if any(k in tl for k in ["start time", "start at", "begin at", "starts at", "period duration", "slot duration", "each period", "minutes per period", "min per period", "break duration", "break to", "lunch duration"]):
        bell_patch: Dict[str, Any] = {}
        t_val = _parse_time_24h(tl)
        if t_val and any(k in tl for k in ["start", "begin"]):
            bell_patch["start_time"] = t_val
        dur_m = re.search(r"(\d{2,3})\s*(?:min|mins|minutes?)", tl)
        if dur_m:
            mins = int(dur_m.group(1))
            if "break" in tl or "lunch" in tl:
                label = "Lunch" if "lunch" in tl else "Break"
                actions.append({"action": "update_break", "label": label, "duration_min": mins})
            elif 30 <= mins <= 120:
                bell_patch["period_duration_min"] = mins
        pd_m = re.search(r"\b(\d{1,2})\s+periods?\b", tl)
        if pd_m:
            np_val = int(pd_m.group(1))
            if 4 <= np_val <= 10:
                bell_patch["num_periods"] = np_val
        if re.search(r"\b(no\s+saturday|remove\s+saturday|mon\s*(?:to|-)\s*fri|5\s+days)\b", tl):
            bell_patch["days"] = [d for d in ["MON", "TUE", "WED", "THU", "FRI"]]
        elif re.search(r"\b(include\s+saturday|add\s+saturday|mon\s*(?:to|-)\s*sat|6\s+days)\b", tl):
            bell_patch["days"] = ["MON", "TUE", "WED", "THU", "FRI", "SAT"]
        if bell_patch:
            actions.append({"action": "update_bell", **bell_patch})
        if actions:
            return (actions, warnings)

    # Soft preferences
    if re.search(r"\b(avoid|no)\s+(?:two|2|multiple)\s+labs?\b", tl):
        actions.append({"action": "update_preference", "avoid_same_day_multiple_labs": True})
        return (actions, warnings)
    if re.search(r"\ballow\s+(?:two|2|multiple)\s+labs?\b", tl):
        actions.append({"action": "update_preference", "avoid_same_day_multiple_labs": False})
        return (actions, warnings)
    m_same = re.search(r"\bmax(?:imum)?\s*(\d)\s+(?:same|repeat)", tl)
    if m_same:
        actions.append({"action": "update_preference", "max_same_theory_per_day": int(m_same.group(1))})
        return (actions, warnings)

    # Course weekly hour edit: "change DAA hours to 4 in II-IT-A"
    m_hrs = re.search(r"\b(?:change|set|update)\s+.+\s+(?:hours?|hrs?)\s+(?:to\s+)?(\d{1,2})\b", tl)
    if m_hrs:
        course = _match_course(tl, config)
        sec = _match_section(tl, config) or "ALL"
        if course:
            actions.append({
                "action": "update_course_hours",
                "section": sec,
                "course": course,
                "hours_per_week": int(m_hrs.group(1)),
            })
            return (actions, warnings)

    # Extract common entities
    sec = _match_section(tl, config)
    fac = _match_faculty(tl, config)
    course = _match_course(tl, config)
    days = _match_days(tl, valid_days)
    periods = _match_periods(tl, num_periods)

    # Intent 1: UNLOCK / FREE slot
    if re.search(r"\b(unlock|unfreeze|unpin|remove\s+lock|clear\s+lock)\b", tl):
        target_sec = sec or "ALL"
        target_days = days or ["ALL"]
        target_periods = periods or [None]
        for d in target_days:
            for p in target_periods:
                actions.append({
                    "action": "unlock_slot",
                    "section": target_sec,
                    "day": d,
                    "period": p,
                    "course": course,
                })
        return (actions, warnings)

    # Intent 2: MAX HOURS PER DAY for faculty
    m_max = re.search(r"\b(?:max(?:imum)?|not?\s+more\s+than|at\s+most|limit\s+.*?\s+to|cap\s+.*?\s+at|<=?)\s*(\d)\s*(?:hours?|hrs?|periods?|classes?)\b", tl)
    if m_max:
        val = int(m_max.group(1))
        if not fac:
            warnings.append("Could not detect which faculty member to limit.")
            return ([], warnings)
        actions.append({
            "action": "add_faculty_rule",
            "rule": {"type": "max_hours_per_day", "faculty": fac, "value": val},
        })
        return (actions, warnings)

    # Intent 3: UNAVAILABLE / DON'T ALLOCATE / LEAVE / FREE for faculty
    if re.search(r"\b(unavailable|not\s+available|don'?t\s+allocate|do\s+not\s+allocate|don'?t\s+assign|cannot\s+take|can'?t\s+take|on\s+leave|absent|block|no\s+class(?:es)?\s+for|busy)\b", tl) and fac:
        target_days = days or ["ALL"]
        target_periods = periods if periods else ["ALL"]
        for d in target_days:
            for p in target_periods:
                actions.append({
                    "action": "add_faculty_rule",
                    "rule": {"type": "unavailable", "faculty": fac, "day": d, "period": p},
                })
        return (actions, warnings)

    # Intent 4: LOCK / FREEZE / FIX / PUT slot (requires course, optional day/period)
    is_lock_word = bool(re.search(r"\b(lock|freeze|pin|fix|put|reserve|schedule|keep|assign|force|must\s+(?:take|be|have)|only)\b", tl))
    is_prefer_word = bool(re.search(r"\b(prefer|ideally|try\s+to|if\s+possible|better)\b", tl))

    # Resolve course from faculty if user said "Make Ms. K. Sruthi take 1st hour for II-IT-A"
    if not course and fac:
        for s in config.get("sections", []):
            if sec and sec != "ALL" and s["id"] != sec:
                continue
            matches = [c["code"] for c in s["courses"] if fac in c.get("faculty", []) and c.get("kind") == "theory"]
            if len(matches) == 1:
                course = matches[0]
                if not sec:
                    sec = s["id"]
                break

    if is_prefer_word and course and periods:
        target_sec = sec or config["sections"][0]["id"]
        target_days = days or ["ALL"]
        for d in target_days:
            for p in periods:
                actions.append({
                    "action": "add_faculty_rule",
                    "rule": {
                        "type": "prefer_period",
                        "section": target_sec,
                        "course": course,
                        "day": d,
                        "period": p,
                    },
                })
        return (actions, warnings)

    if (is_lock_word or (course and days and periods)) and course:
        # If no specific day was mentioned but "force/must take 1st hour" was said -> force_period across ALL days
        if not days and periods:
            target_sec = sec or config["sections"][0]["id"]
            for p in periods:
                actions.append({
                    "action": "add_faculty_rule",
                    "rule": {
                        "type": "force_period",
                        "section": target_sec,
                        "course": course,
                        "day": "ALL",
                        "period": p,
                        "count": 1,
                    },
                })
            return (actions, warnings)

        if days and periods:
            target_sec = sec or config["sections"][0]["id"]
            for d in days:
                if d == "ALL":
                    for p in periods:
                        actions.append({
                            "action": "add_faculty_rule",
                            "rule": {
                                "type": "force_period",
                                "section": target_sec,
                                "course": course,
                                "day": "ALL",
                                "period": p,
                            },
                        })
                else:
                    for p in periods:
                        actions.append({
                            "action": "lock_slot",
                            "section": target_sec,
                            "day": d,
                            "period": p,
                            "course": course,
                            "reason": text[:80],
                        })
            return (actions, warnings)

    warnings.append(
        "I couldn't clearly map that command. Try examples like: "
        "'Lock MON period 1 for II-IT-A as DAA', "
        "'Make Ms. K. Sruthi unavailable on Friday morning', "
        "'Limit Mr. M. Nithya Kumar to max 4 hours per day', or "
        "'Start time 9:00 AM, 60 minutes per period'."
    )
    return ([], warnings)


def _ollama_parse(command: str, config: Dict[str, Any], model: str) -> Optional[List[Dict[str, Any]]]:
    """Use local Ollama with strict JSON schema to parse English/Tanglish commands."""
    days = config["bell_schedule"]["days"]
    num_p = int(config["bell_schedule"]["num_periods"])
    sections = [s["id"] for s in config.get("sections", [])]
    courses = _all_courses(config)
    facs = _all_faculty(config)

    system_prompt = (
        "You convert natural-language (English or Tanglish) college timetable commands into JSON actions.\n"
        f"Valid sections: {sections + ['ALL']}\n"
        f"Valid days: {days + ['ALL']}\n"
        f"Valid periods: 1 to {num_p}\n"
        f"Valid courses: {courses}\n"
        f"Valid faculty: {facs}\n"
        "Return ONLY JSON matching the schema. Allowed action types:\n"
        "- lock_slot (section, day, period, course)\n"
        "- unlock_slot (section, day, period, course?)\n"
        "- add_faculty_rule (rule: {type: unavailable|max_hours_per_day|force_period|prefer_period, faculty?, section?, course?, day?, period?, value?})\n"
        "- update_bell (start_time? HH:MM 24h, period_duration_min?, num_periods?, days?)\n"
        "- update_break (label, duration_min)\n"
        "- update_preference (max_same_theory_per_day?, avoid_same_day_multiple_labs?)\n"
        "- clear_rules\n"
        "- reset_default"
    )

    schema = {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string"},
                        "section": {"type": "string"},
                        "day": {"type": "string"},
                        "period": {"type": "integer"},
                        "course": {"type": "string"},
                        "faculty": {"type": "string"},
                        "value": {"type": "integer"},
                        "start_time": {"type": "string"},
                        "period_duration_min": {"type": "integer"},
                        "num_periods": {"type": "integer"},
                        "label": {"type": "string"},
                        "duration_min": {"type": "integer"},
                        "rule": {"type": "object"},
                    },
                    "required": ["action"],
                },
            }
        },
        "required": ["actions"],
    }

    payload = json.dumps({
        "model": model,
        "stream": False,
        "format": schema,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": command},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        content = data.get("message", {}).get("content", "")
        parsed = json.loads(content)
        acts = parsed.get("actions", [])
        return acts if isinstance(acts, list) and acts else None


def apply_actions(config: Dict[str, Any], actions: List[Dict[str, Any]], default_config: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], List[str]]:
    """Apply parsed actions onto a deep copy of config. Returns (new_config, human_summaries)."""
    cfg = copy.deepcopy(config)
    summaries: List[str] = []

    for act in actions:
        kind = act.get("action")

        if kind == "reset_default" and default_config is not None:
            cfg = copy.deepcopy(default_config)
            summaries.append("Reset to a clean empty timetable.")

        elif kind == "start_scratch":
            # Keep faculty_directory, rooms, and bell_schedule; clear courses, locks, and rules
            for s in cfg.get("sections", []):
                s["courses"] = []
                s["advisors"] = []
            cfg["locked_slots"] = []
            cfg["faculty_rules"] = []
            summaries.append(
                f"Cleared all courses, locks, and rules — kept {len(cfg.get('faculty_directory', []))} faculty "
                f"and {len(cfg.get('rooms', []))} rooms. Add courses in the 'Sections & Courses' tab!"
            )

        elif kind == "clear_rules":
            cfg["faculty_rules"] = []
            summaries.append("Cleared all custom faculty rules.")

        elif kind == "lock_slot":
            sec = act.get("section", "ALL")
            day = act.get("day")
            period = int(act.get("period", 1))
            course = act.get("course")
            if not day or not course:
                continue
            # Replace any conflicting lock at same (sec, day, period)
            cfg["locked_slots"] = [
                lk for lk in cfg.get("locked_slots", [])
                if not (lk.get("section") == sec and lk.get("day") == day and int(lk.get("period")) == period)
            ]
            cfg["locked_slots"].append({
                "section": sec,
                "day": day,
                "period": period,
                "course": course,
                "reason": act.get("reason", "Voice/Text command"),
            })
            summaries.append(f"Locked {sec} · {day} P{period} = {course}")

        elif kind == "unlock_slot":
            sec = act.get("section", "ALL")
            day = act.get("day", "ALL")
            period = act.get("period")
            course = act.get("course")
            before = len(cfg.get("locked_slots", []))

            def _keep(lk: Dict[str, Any]) -> bool:
                sec_match = (sec == "ALL") or (lk.get("section") == sec)
                day_match = (day == "ALL") or (lk.get("day") == day)
                per_match = (period is None) or (int(lk.get("period")) == int(period))
                crs_match = (not course) or (lk.get("course") == course)
                return not (sec_match and day_match and per_match and crs_match)

            cfg["locked_slots"] = [lk for lk in cfg.get("locked_slots", []) if _keep(lk)]
            removed = before - len(cfg["locked_slots"])
            summaries.append(f"Unlocked {removed} slot(s) ({sec}, {day}{f' P{period}' if period else ''}).")

        elif kind == "add_faculty_rule":
            rule = act.get("rule") or {}
            rtype = rule.get("type")
            if rtype == "max_hours_per_day":
                fac = rule.get("faculty", "")
                val = int(rule.get("value", 4))
                # Replace previous max_hours_per_day rule for same faculty
                cfg["faculty_rules"] = [
                    r for r in cfg.get("faculty_rules", [])
                    if not (r.get("type") == "max_hours_per_day" and r.get("faculty") == fac)
                ]
                cfg["faculty_rules"].append({"type": "max_hours_per_day", "faculty": fac, "value": val})
                summaries.append(f"Rule: {fac} max {val} hrs/day")
            elif rtype == "unavailable":
                fac = rule.get("faculty", "")
                day = rule.get("day", "ALL")
                period = rule.get("period", "ALL")
                cfg.setdefault("faculty_rules", []).append({
                    "type": "unavailable", "faculty": fac, "day": day, "period": period
                })
                plabel = "All periods" if period == "ALL" else f"P{period}"
                summaries.append(f"Rule: {fac} unavailable ({day}, {plabel})")
            elif rtype in ("force_period", "prefer_period"):
                cfg.setdefault("faculty_rules", []).append(rule)
                tag = "Must be" if rtype == "force_period" else "Prefer"
                summaries.append(
                    f"Rule: {rule.get('section')} {rule.get('course')} — {tag} P{rule.get('period')}"
                    + (f" ({rule.get('day')})" if rule.get("day") not in (None, "ALL") else "")
                )

        elif kind == "update_bell":
            b = cfg["bell_schedule"]
            changes = []
            for k in ("start_time", "period_duration_min", "num_periods", "days"):
                if k in act and act[k] is not None:
                    b[k] = act[k]
                    changes.append(f"{k}={act[k]}")
            if changes:
                summaries.append("Updated bell schedule: " + ", ".join(changes))

        elif kind == "update_break":
            label = act.get("label", "Break")
            dur = int(act.get("duration_min", 15))
            found = False
            for br in cfg["bell_schedule"].get("breaks", []):
                if label.lower() in br.get("label", "").lower():
                    br["duration_min"] = dur
                    found = True
            if found:
                summaries.append(f"Updated {label} duration to {dur} min.")
            else:
                cfg["bell_schedule"].setdefault("breaks", []).append(
                    {"after_period": 2, "label": label, "duration_min": dur}
                )
                summaries.append(f"Added {label} ({dur} min).")

        elif kind == "update_preference":
            p = cfg.setdefault("preferences", {})
            for k in ("max_same_theory_per_day", "avoid_same_day_multiple_labs", "lab_start_periods"):
                if k in act and act[k] is not None:
                    p[k] = act[k]
                    summaries.append(f"Preference {k} = {act[k]}")

        elif kind == "update_course_hours":
            sec = act.get("section", "ALL")
            course = act.get("course")
            hrs = int(act.get("hours_per_week", 0))
            updated = 0
            for s in cfg.get("sections", []):
                if sec != "ALL" and s["id"] != sec:
                    continue
                for c in s.get("courses", []):
                    if c["code"] == course:
                        c["hours_per_week"] = hrs
                        updated += 1
            summaries.append(f"Updated {course} weekly hours to {hrs} ({updated} section(s)).")

    return cfg, summaries


def parse_and_apply_command(
    command: str,
    config: Dict[str, Any],
    default_config: Optional[Dict[str, Any]] = None,
    preferred_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse a voice/text command using Ollama (if available) or built-in NLP, then apply it."""
    ollama_info = get_ollama_status()
    engine = "Smart Parser (Built-in)"
    actions: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if ollama_info["available"]:
        use_model = preferred_model or ollama_info["default_model"]
        if use_model:
            try:
                oa = _ollama_parse(command, config, use_model)
                if oa:
                    actions = oa
                    engine = f"Ollama ({use_model})"
            except Exception as exc:
                warnings.append(f"Ollama fallback ({exc})")

    if not actions:
        actions, w2 = _rule_based_parse(command, config)
        warnings.extend(w2)

    if not actions:
        return {
            "ok": False,
            "engine": engine,
            "ollama": ollama_info,
            "actions": [],
            "summaries": [],
            "warnings": warnings,
            "config": config,
        }

    new_cfg, summaries = apply_actions(config, actions, default_config=default_config)
    return {
        "ok": True,
        "engine": engine,
        "ollama": ollama_info,
        "actions": actions,
        "summaries": summaries,
        "warnings": warnings,
        "config": new_cfg,
    }
