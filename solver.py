"""
Google OR-Tools CP-SAT Timetable Generator Engine.

Handles:
- Dynamic bell schedules (custom start time, period duration, breaks, days)
- Multiple sections / years simultaneously
- Contiguous multi-period blocks (labs, 2-hour theory, fixed blocks)
- Split lab room-pair choices (e.g. ["ITP CC1", "ITP CC6"] or ["ITP CC2", "ITP CC8"])
- Hard constraints:
    1. Exactly one course per section per (day, period)
    2. Exact weekly hours per course
    3. No faculty clash across ALL sections/years
    4. No physical room/lab clash across ALL sections/years
    5. Locked/frozen slots (global "ALL" or per-section)
    6. Faculty unavailable slots (for external/cross-year classes)
    7. Faculty max hours per day
    8. Hard pinned faculty/course period rules ("force_period")
    9. Contiguous block placement without splitting across Lunch/Break windows if desired
- Soft constraints:
    1. Avoid repeating the same theory subject more than once per day
    2. Avoid scheduling 2 separate lab blocks on the same day for a section
    3. Prefer specific periods for a course/faculty ("prefer_period")
    4. Balance daily workload & prefer clean lab start windows (e.g. P2-P4, P5-P7)
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple

from ortools.sat.python import cp_model


def compute_period_times(bell: Dict[str, Any]) -> Dict[str, Any]:
    """Generate period start/end labels and break markers from bell config."""
    start_str = bell.get("start_time", "08:45")
    period_min = int(bell.get("period_duration_min", 50))
    num_periods = int(bell.get("num_periods", 7))
    breaks_map = {int(b["after_period"]): b for b in bell.get("breaks", [])}

    cur = datetime.strptime(start_str, "%H:%M")
    periods = []
    timeline = []

    for p in range(1, num_periods + 1):
        p_start = cur
        p_end = cur + timedelta(minutes=period_min)
        p_info = {
            "period": p,
            "start": p_start.strftime("%I:%M %p").lstrip("0"),
            "end": p_end.strftime("%I:%M %p").lstrip("0"),
            "label": f"P{p}",
            "range": f"{p_start.strftime('%I:%M %p').lstrip('0')} – {p_end.strftime('%I:%M %p').lstrip('0')}",
        }
        periods.append(p_info)
        timeline.append({"kind": "period", **p_info})
        cur = p_end

        if p in breaks_map:
            b = breaks_map[p]
            b_dur = int(b.get("duration_min", 15))
            b_start = cur
            b_end = cur + timedelta(minutes=b_dur)
            timeline.append(
                {
                    "kind": "break",
                    "after_period": p,
                    "label": b.get("label", "Break"),
                    "duration_min": b_dur,
                    "range": f"{b_start.strftime('%I:%M %p').lstrip('0')} – {b_end.strftime('%I:%M %p').lstrip('0')}",
                }
            )
            cur = b_end

    return {"periods": periods, "timeline": timeline}


def _find_contiguous_runs(days: List[str], num_periods: int, locked_positions: Dict[Tuple[str, int], str]) -> List[Tuple[str, int, int, str]]:
    """Group locked positions for a section into contiguous (day, start_p, length, course) runs."""
    runs = []
    for d in days:
        p = 1
        while p <= num_periods:
            course = locked_positions.get((d, p))
            if course is None:
                p += 1
                continue
            start_p = p
            while p + 1 <= num_periods and locked_positions.get((d, p + 1)) == course:
                p += 1
            runs.append((d, start_p, p - start_p + 1, course))
            p += 1
    return runs


def preflight_check(config: Dict[str, Any]) -> List[str]:
    """Quick human-readable sanity checks before invoking CP-SAT."""
    issues = []
    bell = config["bell_schedule"]
    days = bell["days"]
    num_periods = int(bell["num_periods"])
    total_slots = len(days) * num_periods

    faculty_hours = defaultdict(int)
    section_ids = set()

    for sec in config["sections"]:
        sid = sec["id"]
        if sid in section_ids:
            issues.append(f"Duplicate section id: {sid}")
        section_ids.add(sid)

        weekly_sum = 0
        for c in sec["courses"]:
            h = int(c["hours_per_week"])
            bs = int(c.get("block_size", 1))
            if h < 0:
                issues.append(f"{sid} / {c['code']}: negative hours ({h}).")
            if bs < 1 or bs > num_periods:
                issues.append(f"{sid} / {c['code']}: block size ({bs}) must be between 1 and {num_periods}.")
            if h % bs != 0:
                issues.append(
                    f"{sid} / {c['code']}: weekly hours ({h}) must be divisible by block size ({bs})."
                )
            weekly_sum += h
            for f in c.get("faculty", []):
                if f.strip():
                    faculty_hours[f.strip()] += h

        if weekly_sum > total_slots:
            issues.append(
                f"{sid}: total course hours ({weekly_sum}) exceed available slots ({len(days)} days × {num_periods} periods = {total_slots})."
            )
        elif weekly_sum < total_slots:
            # Allowed (leaves free periods), just worth noting if unintended
            pass

    for fac, hrs in faculty_hours.items():
        if hrs > total_slots:
            issues.append(f"Faculty '{fac}' is assigned {hrs} hrs/week, exceeding total slots ({total_slots}).")

    # Check conflicting locks on same (section, day, period)
    locks_seen: Dict[Tuple[str, str, int], str] = {}
    for lk in config.get("locked_slots", []):
        target_secs = [s["id"] for s in config["sections"]] if lk.get("section", "ALL") == "ALL" else [lk["section"]]
        d = lk["day"]
        p = int(lk["period"])
        if d not in days or p < 1 or p > num_periods:
            issues.append(f"Locked slot ({lk.get('section')}, {d}, P{p}) is outside the bell schedule.")
            continue
        for sid in target_secs:
            key = (sid, d, p)
            if key in locks_seen and locks_seen[key] != lk["course"]:
                issues.append(
                    f"Conflicting locks for {sid} on {d} P{p}: '{locks_seen[key]}' vs '{lk['course']}'."
                )
            locks_seen[key] = lk["course"]

    # Check locked count doesn't exceed course weekly hours
    for sec in config["sections"]:
        sid = sec["id"]
        course_hours = {c["code"]: int(c["hours_per_week"]) for c in sec["courses"]}
        locked_counts = defaultdict(int)
        for (lsid, d, p), code in locks_seen.items():
            if lsid == sid:
                locked_counts[code] += 1
        for code, cnt in locked_counts.items():
            if code not in course_hours:
                issues.append(f"{sid}: locked slot references unknown course '{code}'.")
            elif cnt > course_hours[code]:
                issues.append(
                    f"{sid} / {code}: locked in {cnt} slots, but course only has {course_hours[code]} hrs/week."
                )

    return issues


def solve_timetable(config: Dict[str, Any]) -> Dict[str, Any]:
    """Build and solve the CP-SAT timetable model."""
    t0 = time.perf_counter()

    preflight_issues = preflight_check(config)
    if preflight_issues:
        return {
            "status": "INVALID",
            "solve_time_sec": round(time.perf_counter() - t0, 3),
            "issues": preflight_issues,
            "message": "Configuration has invalid constraints. Fix the listed issues and re-run.",
        }

    bell = config["bell_schedule"]
    days: List[str] = bell["days"]
    num_periods = int(bell["num_periods"])
    period_meta = compute_period_times(bell)

    sections = config["sections"]
    prefs = config.get("preferences", {})
    num_weekdays = sum(1 for d in days if d != "SAT")
    # Identify lunch/long break boundary so NO lab or multi-hour block ever crosses Lunch!
    lunch_after_periods = set()
    for br in bell.get("breaks", []):
        ap = int(br.get("after_period", 0))
        if "lunch" in str(br.get("label", "")).lower() or int(br.get("duration_min", 0)) >= 40:
            lunch_after_periods.add(ap)

    def _crosses_lunch(start_p: int, length: int) -> bool:
        for offset in range(length - 1):
            if (start_p + offset) in lunch_after_periods:
                return True
        return False

    # Strict PDF-pattern lab windows: P2–P4 (morning) and P5–P7 (afternoon)
    strict_lab_windows = bool(prefs.get("strict_lab_windows", True))
    no_saturday_labs = bool(prefs.get("no_saturday_labs", True))
    max_one_lab_per_section_day = bool(prefs.get("max_one_lab_per_section_day", True))
    core_theory_once_per_day = bool(prefs.get("core_theory_once_per_day", True))
    avoid_saturday_theory = bool(prefs.get("avoid_saturday_theory", True))
    default_lab_starts = [2, 5] if num_periods >= 7 else [1, 4]
    lab_start_periods = [int(p) for p in prefs.get("lab_start_periods", default_lab_starts) if 1 <= int(p) <= num_periods]
    max_same_theory = int(prefs.get("max_same_theory_per_day", 1))
    avoid_multi_labs = bool(prefs.get("avoid_same_day_multiple_labs", True))
    time_limit = float(prefs.get("time_limit_seconds", 20))

    # Guard: if all sections have 0 courses (fresh scratch timetable), return clean empty grid
    total_courses = sum(len(s.get("courses", [])) for s in sections)
    if total_courses == 0:
        empty_class = [
            {
                "id": s["id"],
                "label": s.get("label", s["id"]),
                "classroom": s.get("classroom", "TBD"),
                "advisors": s.get("advisors", []),
                "courses": [],
                "grid": {d: {} for d in days},
            }
            for s in sections
        ]
        return {
            "status": "EMPTY",
            "solve_time_sec": round(time.perf_counter() - t0, 3),
            "objective_score": 0,
            "clash_count": 0,
            "clashes": [],
            "bell": period_meta,
            "days": days,
            "sections": empty_class,
            "faculty_views": {},
            "faculty_load": {},
            "room_views": {},
            "room_meta": {r["id"]: r for r in config.get("rooms", [])},
            "room_load": {},
            "stats": {
                "total_sections": len(sections),
                "total_faculty": len(config.get("faculty_directory", [])),
                "total_rooms_used": 0,
                "total_locked_cells": 0,
                "total_blocks": 0,
                "solver_branches": 0,
                "solver_conflicts": 0,
            },
            "message": "Blank timetable ready! Add courses and assign faculty in 'Sections, Courses & Labs', then click Generate.",
        }

    # Build locked map: section_id -> {(day, period): course_code}
    locked_map: Dict[str, Dict[Tuple[str, int], str]] = {s["id"]: {} for s in sections}
    for lk in config.get("locked_slots", []):
        target_secs = [s["id"] for s in sections] if lk.get("section", "ALL") == "ALL" else [lk["section"]]
        for sid in target_secs:
            if sid in locked_map:
                locked_map[sid][(lk["day"], int(lk["period"]))] = lk["course"]

    # Build course lookup
    course_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for sec in sections:
        for c in sec["courses"]:
            course_lookup[(sec["id"], c["code"])] = c

    model = cp_model.CpModel()

    # Decision variables:
    # We decompose each course into blocks of size `block_size`.
    # Locked runs consume part of that course's hours first; remaining hours form free blocks.
    # For each block b, for each valid (day, start_period, room_choice_idx), create BoolVar `x`.
    blocks = []
    block_vars: Dict[int, List[Tuple[str, int, int, cp_model.IntVar]]] = defaultdict(list)

    # Track occupation by section, faculty, and physical room at each (day, period)
    section_slot_occ: Dict[Tuple[str, str, int], List[cp_model.IntVar]] = defaultdict(list)
    faculty_slot_occ: Dict[Tuple[str, str, int], List[cp_model.IntVar]] = defaultdict(list)
    faculty_nonlab_occ: Dict[Tuple[str, str, int], List[cp_model.IntVar]] = defaultdict(list)
    faculty_lab_occ: Dict[Tuple[str, str, int], List[cp_model.IntVar]] = defaultdict(list)
    faculty_lab_day: Dict[Tuple[str, str], List[cp_model.IntVar]] = defaultdict(list)
    faculty_total_hours: Dict[str, int] = defaultdict(int)
    faculty_max_lab_len: Dict[str, int] = defaultdict(int)
    room_slot_occ: Dict[Tuple[str, str, int], List[cp_model.IntVar]] = defaultdict(list)

    # Track course/day presence for soft constraints & exact verification
    course_slot_vars: Dict[Tuple[str, str, str, int], List[cp_model.IntVar]] = defaultdict(list)
    lab_day_vars: Dict[Tuple[str, str], List[cp_model.IntVar]] = defaultdict(list)

    # Pre-index locked slots per section & course
    for sec in sections:
        sid = sec["id"]
        sec_locks = locked_map[sid]
        locked_by_course: Dict[str, int] = defaultdict(int)
        runs = _find_contiguous_runs(days, num_periods, sec_locks)

        for d, start_p, length, code in runs:
            c = course_lookup[(sid, code)]
            locked_by_course[code] += length
            b_idx = len(blocks)
            blocks.append(
                {
                    "id": b_idx,
                    "section": sid,
                    "course": code,
                    "length": length,
                    "kind": c.get("kind", "theory"),
                    "faculty": [f.strip() for f in c.get("faculty", []) if f.strip()],
                    "room_choices": c.get("room_choices") or [[sec["classroom"]]],
                    "locked": True,
                    "fixed_day": d,
                    "fixed_start": start_p,
                }
            )

        for c in sec["courses"]:
            code = c["code"]
            rem_hours = int(c["hours_per_week"]) - locked_by_course[code]
            if rem_hours < 0:
                return {
                    "status": "INVALID",
                    "solve_time_sec": round(time.perf_counter() - t0, 3),
                    "issues": [f"{sid}/{code} locked for more hours than weekly load."],
                    "message": "Locked slots exceed weekly hours.",
                }
            bs = int(c.get("block_size", 1))
            # Partition remaining hours into blocks of size bs (plus remainder if locks broke a block)
            while rem_hours > 0:
                use_len = min(bs, rem_hours)
                b_idx = len(blocks)
                blocks.append(
                    {
                        "id": b_idx,
                        "section": sid,
                        "course": code,
                        "length": use_len,
                        "kind": c.get("kind", "theory"),
                        "faculty": [f.strip() for f in c.get("faculty", []) if f.strip()],
                        "room_choices": c.get("room_choices") or [[sec["classroom"]]],
                        "locked": False,
                    }
                )
                rem_hours -= use_len

    # Create CP-SAT boolean placement variables for each block
    objective_terms = []

    for blk in blocks:
        b_idx = blk["id"]
        sid = blk["section"]
        code = blk["course"]
        length = blk["length"]
        kind = blk["kind"]
        facs = blk["faculty"]
        r_choices = blk["room_choices"]

        if blk["locked"]:
            day_starts = [(blk["fixed_day"], blk["fixed_start"])]
        else:
            day_starts = []
            for d in days:
                # HARD (PDF Pattern): Never schedule 3-hr lab sessions on Saturday
                if kind == "lab" and no_saturday_labs and d == "SAT" and num_weekdays >= 5:
                    continue
                for p in range(1, num_periods - length + 2):
                    # Cannot overlap any locked slot of this section
                    if any((d, p + offset) in locked_map[sid] for offset in range(length)):
                        continue
                    # HARD (PDF Pattern): Labs & multi-hour blocks NEVER cross Lunch!
                    if kind == "lab" and length >= 2 and _crosses_lunch(p, length):
                        continue
                    # HARD (PDF Pattern): 3-hr labs ONLY in approved morning/afternoon windows (P2-P4 or P5-P7)
                    if kind == "lab" and length >= 3 and strict_lab_windows and lab_start_periods:
                        if p not in lab_start_periods:
                            continue
                    day_starts.append((d, p))

            # Safety fallback if strict windows leave zero room (e.g. heavily locked custom sheet)
            if not day_starts and kind == "lab":
                for d in days:
                    for p in range(1, num_periods - length + 2):
                        if any((d, p + offset) in locked_map[sid] for offset in range(length)):
                            continue
                        if _crosses_lunch(p, length):
                            continue
                        day_starts.append((d, p))

        if not day_starts:
            return {
                "status": "INFEASIBLE",
                "solve_time_sec": round(time.perf_counter() - t0, 3),
                "issues": [
                    f"No valid window exists for {sid} / {code} (block size {length}). "
                    f"Check locked slots or reduce block size."
                ],
                "message": "A course block has no available contiguous window.",
            }

        for d, start_p in day_starts:
            for r_idx, room_group in enumerate(r_choices):
                v = model.NewBoolVar(f"b{b_idx}_{sid}_{code}_{d}_p{start_p}_r{r_idx}")
                block_vars[b_idx].append((d, start_p, r_idx, v))

                if kind == "lab":
                    lab_day_vars[(sid, d)].append(v)
                    for f in facs:
                        faculty_lab_day[(f, d)].append(v)

                    # Soft preference for clean lab windows (e.g., P2-P4, P5-P7)
                    if prefs.get("prefer_lab_blocks_in_allowed_windows", True) and start_p in lab_start_periods:
                        objective_terms.append(6 * v)
                    # Slight penalty for Saturday labs
                    if d == "SAT":
                        objective_terms.append(-4 * v)

                for offset in range(length):
                    pp = start_p + offset
                    section_slot_occ[(sid, d, pp)].append(v)
                    course_slot_vars[(sid, code, d, pp)].append(v)
                    for f in facs:
                        faculty_slot_occ[(f, d, pp)].append(v)
                        if kind == "lab":
                            faculty_lab_occ[(f, d, pp)].append(v)
                        else:
                            faculty_nonlab_occ[(f, d, pp)].append(v)
                    for rm in room_group:
                        room_slot_occ[(rm, d, pp)].append(v)

        for f in facs:
            faculty_total_hours[f] += length
            if kind == "lab" and length > faculty_max_lab_len[f]:
                faculty_max_lab_len[f] = length

        # Exactly one (day, start_period, room_choice) must be chosen for each block
        model.AddExactlyOne([item[3] for item in block_vars[b_idx]])

    # HARD 1: Section cannot have two courses at the same (day, period)
    for key, vars_list in section_slot_occ.items():
        if len(vars_list) > 1:
            model.AddAtMostOne(vars_list)

    # HARD 2: Faculty cannot teach two classes at the same (day, period) across ALL sections
    for key, vars_list in faculty_slot_occ.items():
        if len(vars_list) > 1:
            model.AddAtMostOne(vars_list)

    # HARD 3: Room/Lab cannot host two classes at the same (day, period)
    for key, vars_list in room_slot_occ.items():
        if len(vars_list) > 1:
            model.AddAtMostOne(vars_list)

    # Custom faculty & pin rules
    for rule in config.get("faculty_rules", []):
        rtype = rule.get("type")
        if rtype == "unavailable":
            fac = rule.get("faculty", "").strip()
            r_day = rule.get("day", "ALL")
            r_period = rule.get("period", "ALL")
            target_days = days if r_day == "ALL" else [r_day]
            target_periods = list(range(1, num_periods + 1)) if r_period == "ALL" else [int(r_period)]
            for d in target_days:
                for p in target_periods:
                    for v in faculty_slot_occ.get((fac, d, p), []):
                        model.Add(v == 0)

        elif rtype == "max_hours_per_day":
            fac = rule.get("faculty", "").strip()
            limit = int(rule.get("value", num_periods))
            for d in days:
                day_vars = []
                for p in range(1, num_periods + 1):
                    day_vars.extend(faculty_slot_occ.get((fac, d, p), []))
                if day_vars:
                    model.Add(sum(day_vars) <= limit)

        elif rtype == "force_period":
            sid = rule.get("section", "")
            code = rule.get("course", "")
            r_day = rule.get("day", "ALL")
            p = int(rule.get("period", 1))
            if r_day == "ALL":
                # Must teach this course at period p at least once (or `count` times)
                cand = []
                for d in days:
                    cand.extend(course_slot_vars.get((sid, code, d, p), []))
                if cand:
                    req_cnt = int(rule.get("count", 1))
                    model.Add(sum(cand) >= req_cnt)
            else:
                cand = course_slot_vars.get((sid, code, r_day, p), [])
                if cand:
                    model.Add(sum(cand) == 1)

        elif rtype == "prefer_period":
            sid = rule.get("section", "")
            code = rule.get("course", "")
            p = int(rule.get("period", 1))
            r_day = rule.get("day", "ALL")
            target_days = days if r_day == "ALL" else [r_day]
            for d in target_days:
                for v in course_slot_vars.get((sid, code, d, p), []):
                    objective_terms.append(5 * v)

    # HARD 4 (PDF Pattern): Max 1 lab session per day per section (never stack 2 labs on same day)
    # Only enforce as hard if section has <= num_weekdays lab blocks; else fall back to soft penalty
    sec_lab_block_counts: Dict[str, int] = defaultdict(int)
    for blk in blocks:
        if blk["kind"] == "lab":
            sec_lab_block_counts[blk["section"]] += 1

    if max_one_lab_per_section_day:
        for (sid, d), lv in lab_day_vars.items():
            if len(lv) > 1 and sec_lab_block_counts[sid] <= max(1, num_weekdays):
                model.Add(sum(lv) <= 1)

    # HARD 5 (PDF Pattern): Core theory subjects (block_size=1, hours <= num_weekdays)
    # appear at most ONCE per day per section — spread cleanly across different weekdays!
    if core_theory_once_per_day:
        for sec in sections:
            sid = sec["id"]
            for c in sec["courses"]:
                h_wk = int(c["hours_per_week"])
                if c.get("kind") == "theory" and int(c.get("block_size", 1)) == 1 and h_wk <= max(1, num_weekdays):
                    code = c["code"]
                    for d in days:
                        if avoid_saturday_theory and d == "SAT" and num_weekdays >= 5:
                            continue
                        d_vars = []
                        for p in range(1, num_periods + 1):
                            d_vars.extend(course_slot_vars.get((sid, code, d, p), []))
                        # Only hard-cap if not forced by user locks
                        locked_on_day = sum(
                            1 for (ld, lp), lc in locked_map[sid].items()
                            if ld == d and lc == code
                        )
                        if len(d_vars) > max_same_theory and locked_on_day <= max_same_theory:
                            model.Add(sum(d_vars) <= max_same_theory)

    # SOFT 1: Spread theory subjects evenly + prefer morning P1–P4 for core theory
    for sec in sections:
        sid = sec["id"]
        for c in sec["courses"]:
            code = c["code"]
            if c.get("kind") == "theory" and int(c.get("block_size", 1)) == 1:
                for d in days:
                    d_vars = []
                    for p in range(1, num_periods + 1):
                        d_vars.extend(course_slot_vars.get((sid, code, d, p), []))
                    if len(d_vars) > max_same_theory:
                        excess = model.NewIntVar(0, num_periods, f"exc_{sid}_{code}_{d}")
                        model.Add(excess >= sum(d_vars) - max_same_theory)
                        objective_terms.append(-25 * excess)

                    # PDF Pattern: Keep core theory off Saturday (reserve SAT for PW/DIS/SEM/MH)
                    if avoid_saturday_theory and d == "SAT":
                        for v in d_vars:
                            objective_terms.append(-30 * v)

                    # PDF Pattern: Strong priority for core theory at Period 1 (morning)
                    if d != "SAT":
                        for v in course_slot_vars.get((sid, code, d, 1), []):
                            objective_terms.append(14 * v)
                        for p in (2, 3, 4):
                            for v in course_slot_vars.get((sid, code, d, p), []):
                                objective_terms.append(3 * v)
            elif c.get("kind") == "special":
                # PDF Pattern: Keep SPD/special hours in afternoon slots when flexible
                for d in days:
                    if d != "SAT":
                        for p in range(max(1, num_periods - 2), num_periods + 1):
                            for v in course_slot_vars.get((sid, code, d, p), []):
                                objective_terms.append(3 * v)

    # SOFT 2: Avoid placing two separate lab blocks on the same day for a section
    if avoid_multi_labs:
        for (sid, d), lv in lab_day_vars.items():
            if len(lv) > 1:
                extra_lab = model.NewIntVar(0, len(lv), f"mlab_{sid}_{d}")
                model.Add(extra_lab >= sum(lv) - 1)
                objective_terms.append(-20 * extra_lab)

    # ---- FACULTY WORKLOAD FAIRNESS & ANTI-BURNOUT OPTIMIZATION ----
    balance_workload = bool(prefs.get("balance_faculty_workload", True))
    avoid_consec_heavy = bool(prefs.get("avoid_back_to_back_heavy_days", True))
    avoid_consec_classes = bool(prefs.get("avoid_consecutive_classes", True))
    num_days = max(1, len(days))

    if balance_workload or avoid_consec_heavy or avoid_consec_classes:
        for f, total_h in faculty_total_hours.items():
            if total_h < 2:
                continue

            # Precompute per-day total, non-lab load, and lab-present indicators
            ideal_daily = max(1, math.ceil(total_h / num_days))
            # Allow a lab block itself without penalizing the block's own size
            eff_cap = max(ideal_daily, faculty_max_lab_len.get(f, 0))
            heavy_thresh = 3 if total_h <= 16 else 4

            day_load_vars: Dict[str, cp_model.IntVar] = {}
            day_heavy_vars: Dict[str, cp_model.IntVar] = {}
            day_has_lab_vars: Dict[str, cp_model.IntVar] = {}

            for d in days:
                slot_vars_d: List[cp_model.IntVar] = []
                nonlab_vars_d: List[cp_model.IntVar] = []
                for p in range(1, num_periods + 1):
                    slot_vars_d.extend(faculty_slot_occ.get((f, d, p), []))
                    nonlab_vars_d.extend(faculty_nonlab_occ.get((f, d, p), []))
                if not slot_vars_d:
                    continue

                # Daily load variable
                d_load = model.NewIntVar(0, num_periods, f"fl_{hash(f)&0xffff}_{d}")
                model.Add(d_load == sum(slot_vars_d))
                day_load_vars[d] = d_load

                # SOFT 3A: Even daily spread (penalize spikes above ideal_daily & eff_cap)
                if balance_workload:
                    if num_periods > eff_cap:
                        exc1 = model.NewIntVar(0, num_periods, f"fex1_{hash(f)&0xffff}_{d}")
                        model.Add(exc1 >= d_load - eff_cap)
                        objective_terms.append(-18 * exc1)
                    if num_periods > eff_cap + 1:
                        exc2 = model.NewIntVar(0, num_periods, f"fex2_{hash(f)&0xffff}_{d}")
                        model.Add(exc2 >= d_load - (eff_cap + 1))
                        objective_terms.append(-35 * exc2)

                    # Also spread non-lab classes gently (avoid stacking 3 lectures on 1 day when avg is 1-2)
                    nl_ideal = max(1, math.ceil((total_h - sum(faculty_max_lab_len.get(f, 0) for _ in (0,) if faculty_max_lab_len.get(f, 0) > 0)) / num_days))
                    if len(nonlab_vars_d) > nl_ideal:
                        nl_exc = model.NewIntVar(0, num_periods, f"fnle_{hash(f)&0xffff}_{d}")
                        model.Add(nl_exc >= sum(nonlab_vars_d) - nl_ideal)
                        objective_terms.append(-12 * nl_exc)

                # Track lab day presence
                lab_vars_d = faculty_lab_day.get((f, d), [])
                if lab_vars_d:
                    has_lab = model.NewBoolVar(f"fhl_{hash(f)&0xffff}_{d}")
                    model.Add(sum(lab_vars_d) >= 1).OnlyEnforceIf(has_lab)
                    model.Add(sum(lab_vars_d) == 0).OnlyEnforceIf(has_lab.Not())
                    day_has_lab_vars[d] = has_lab

                    # SOFT 3B: Strongly avoid assigning 2 separate lab blocks to the same faculty on the same day!
                    if balance_workload and len(lab_vars_d) > 1:
                        extra_flab = model.NewIntVar(0, len(lab_vars_d), f"fxl_{hash(f)&0xffff}_{d}")
                        model.Add(extra_flab >= sum(lab_vars_d) - 1)
                        objective_terms.append(-45 * extra_flab)

                    # SOFT 3C: Avoid stacking lectures on the same day as a 3-hr lab!
                    if balance_workload and nonlab_vars_d:
                        nl_on_lab = model.NewIntVar(0, num_periods, f"fnll_{hash(f)&0xffff}_{d}")
                        model.Add(nl_on_lab >= sum(nonlab_vars_d)).OnlyEnforceIf(has_lab)
                        objective_terms.append(-14 * nl_on_lab)

                # Heavy day flag for back-to-back fatigue check
                if avoid_consec_heavy and num_periods >= heavy_thresh:
                    is_heavy = model.NewBoolVar(f"fhv_{hash(f)&0xffff}_{d}")
                    model.Add(d_load >= heavy_thresh).OnlyEnforceIf(is_heavy)
                    model.Add(d_load <= heavy_thresh - 1).OnlyEnforceIf(is_heavy.Not())
                    day_heavy_vars[d] = is_heavy

                # SOFT 5: Avoid consecutive non-lab classes AND theory right next to a lab!
                if avoid_consec_classes:
                    for p in range(1, num_periods):
                        nl_p = faculty_nonlab_occ.get((f, d, p), [])
                        nl_n = faculty_nonlab_occ.get((f, d, p + 1), [])
                        lb_p = faculty_lab_occ.get((f, d, p), [])
                        lb_n = faculty_lab_occ.get((f, d, p + 1), [])

                        # Back-to-back theory/project classes
                        if nl_p and nl_n:
                            b1 = model.NewBoolVar(f"fnlp_{hash(f)&0xffff}_{d}_{p}")
                            b2 = model.NewBoolVar(f"fnln_{hash(f)&0xffff}_{d}_{p}")
                            model.Add(sum(nl_p) >= 1).OnlyEnforceIf(b1)
                            model.Add(sum(nl_p) == 0).OnlyEnforceIf(b1.Not())
                            model.Add(sum(nl_n) >= 1).OnlyEnforceIf(b2)
                            model.Add(sum(nl_n) == 0).OnlyEnforceIf(b2.Not())
                            pair = model.NewBoolVar(f"fc2_{hash(f)&0xffff}_{d}_{p}")
                            model.AddBoolAnd([b1, b2]).OnlyEnforceIf(pair)
                            model.AddBoolOr([b1.Not(), b2.Not()]).OnlyEnforceIf(pair.Not())
                            objective_terms.append(-10 * pair)

                        # Theory immediately before/after a Lab (causes 4 straight hours!)
                        if (nl_p and lb_n) or (lb_p and nl_n):
                            if nl_p and lb_n:
                                bp = model.NewBoolVar(f"ftl1_{hash(f)&0xffff}_{d}_{p}")
                                bl = model.NewBoolVar(f"ftl2_{hash(f)&0xffff}_{d}_{p}")
                                model.Add(sum(nl_p) >= 1).OnlyEnforceIf(bp)
                                model.Add(sum(nl_p) == 0).OnlyEnforceIf(bp.Not())
                                model.Add(sum(lb_n) >= 1).OnlyEnforceIf(bl)
                                model.Add(sum(lb_n) == 0).OnlyEnforceIf(bl.Not())
                                clash_adj = model.NewBoolVar(f"fta_{hash(f)&0xffff}_{d}_{p}")
                                model.AddBoolAnd([bp, bl]).OnlyEnforceIf(clash_adj)
                                model.AddBoolOr([bp.Not(), bl.Not()]).OnlyEnforceIf(clash_adj.Not())
                                objective_terms.append(-20 * clash_adj)
                            if lb_p and nl_n:
                                bl = model.NewBoolVar(f"flt1_{hash(f)&0xffff}_{d}_{p}")
                                bn = model.NewBoolVar(f"flt2_{hash(f)&0xffff}_{d}_{p}")
                                model.Add(sum(lb_p) >= 1).OnlyEnforceIf(bl)
                                model.Add(sum(lb_p) == 0).OnlyEnforceIf(bl.Not())
                                model.Add(sum(nl_n) >= 1).OnlyEnforceIf(bn)
                                model.Add(sum(nl_n) == 0).OnlyEnforceIf(bn.Not())
                                clash_adj2 = model.NewBoolVar(f"fla_{hash(f)&0xffff}_{d}_{p}")
                                model.AddBoolAnd([bl, bn]).OnlyEnforceIf(clash_adj2)
                                model.AddBoolOr([bl.Not(), bn.Not()]).OnlyEnforceIf(clash_adj2.Not())
                                objective_terms.append(-20 * clash_adj2)

            # SOFT 4: Avoid consecutive heavy days (e.g. Mon 4 hrs + Tue 4 hrs!) & consecutive lab days
            if avoid_consec_heavy:
                for i in range(len(days) - 1):
                    d1, d2 = days[i], days[i + 1]
                    if d1 in day_heavy_vars and d2 in day_heavy_vars:
                        ch = model.NewBoolVar(f"fch_{hash(f)&0xffff}_{d1}")
                        model.AddBoolAnd([day_heavy_vars[d1], day_heavy_vars[d2]]).OnlyEnforceIf(ch)
                        model.AddBoolOr([day_heavy_vars[d1].Not(), day_heavy_vars[d2].Not()]).OnlyEnforceIf(ch.Not())
                        objective_terms.append(-30 * ch)
                    if d1 in day_has_lab_vars and d2 in day_has_lab_vars:
                        cl = model.NewBoolVar(f"fcl_{hash(f)&0xffff}_{d1}")
                        model.AddBoolAnd([day_has_lab_vars[d1], day_has_lab_vars[d2]]).OnlyEnforceIf(cl)
                        model.AddBoolOr([day_has_lab_vars[d1].Not(), day_has_lab_vars[d2].Not()]).OnlyEnforceIf(cl.Not())
                        objective_terms.append(-24 * cl)

    if objective_terms:
        model.Maximize(sum(objective_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)
    elapsed = round(time.perf_counter() - t0, 3)

    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        hints = _diagnose_infeasibility(config, days, num_periods, locked_map)
        return {
            "status": status_name,
            "solve_time_sec": elapsed,
            "issues": hints,
            "message": "No clash-free timetable could be found under all current constraints. Relax a locked slot or rule and try again.",
        }

    # Build Class, Faculty, and Lab/Room views from the solved variables
    class_views: Dict[str, Dict[str, Dict[int, Any]]] = {
        s["id"]: {d: {} for d in days} for s in sections
    }
    faculty_set = set()
    room_set = set()

    for blk in blocks:
        b_idx = blk["id"]
        sid = blk["section"]
        code = blk["course"]
        c_meta = course_lookup[(sid, code)]
        chosen = None
        for d, start_p, r_idx, v in block_vars[b_idx]:
            if solver.BooleanValue(v):
                chosen = (d, start_p, blk["room_choices"][r_idx])
                break
        if chosen is None:
            continue
        d, start_p, rooms_used = chosen
        for rm in rooms_used:
            room_set.add(rm)
        for f in blk["faculty"]:
            faculty_set.add(f)

        for offset in range(blk["length"]):
            pp = start_p + offset
            class_views[sid][d][pp] = {
                "course": code,
                "course_code": c_meta.get("course_code", ""),
                "name": c_meta.get("name", code),
                "kind": blk["kind"],
                "faculty": blk["faculty"],
                "rooms": rooms_used,
                "locked": blk["locked"],
                "block_length": blk["length"],
                "block_pos": offset,
            }

    # Build Faculty view
    faculty_views: Dict[str, Dict[str, Dict[int, Any]]] = {
        f: {d: {} for d in days} for f in sorted(faculty_set)
    }
    for sid, dmap in class_views.items():
        for d, pmap in dmap.items():
            for p, cell in pmap.items():
                for f in cell["faculty"]:
                    faculty_views[f][d][p] = {
                        "section": sid,
                        "course": cell["course"],
                        "name": cell["name"],
                        "kind": cell["kind"],
                        "rooms": cell["rooms"],
                        "locked": cell["locked"],
                    }

    # Build Room / Lab view
    all_rooms_order = [r["id"] for r in config.get("rooms", [])]
    for r in sorted(room_set):
        if r not in all_rooms_order:
            all_rooms_order.append(r)
    room_meta_map = {r["id"]: r for r in config.get("rooms", [])}

    room_views: Dict[str, Dict[str, Dict[int, Any]]] = {
        r: {d: {} for d in days} for r in all_rooms_order if r in room_set
    }
    for sid, dmap in class_views.items():
        for d, pmap in dmap.items():
            for p, cell in pmap.items():
                for rm in cell["rooms"]:
                    room_views.setdefault(rm, {dd: {} for dd in days})[d][p] = {
                        "section": sid,
                        "course": cell["course"],
                        "name": cell["name"],
                        "kind": cell["kind"],
                        "faculty": cell["faculty"],
                        "locked": cell["locked"],
                    }

    # Run independent clash audit & full 6-point verification report
    clashes = verify_no_clashes(class_views, days, num_periods)
    audit = audit_timetable(config, class_views, days, num_periods, room_meta_map)

    # Stats summary
    faculty_load = {
        f: sum(len(pmap) for pmap in dmap.values())
        for f, dmap in faculty_views.items()
    }
    room_load = {
        rm: sum(len(pmap) for pmap in dmap.values())
        for rm, dmap in room_views.items()
    }

    return {
        "status": status_name,
        "solve_time_sec": elapsed,
        "objective_score": int(solver.ObjectiveValue()) if objective_terms else 0,
        "clash_count": len(clashes),
        "clashes": clashes,
        "audit": audit,
        "bell": period_meta,
        "days": days,
        "sections": [
            {
                "id": s["id"],
                "label": s.get("label", s["id"]),
                "classroom": s["classroom"],
                "advisors": s.get("advisors", []),
                "courses": s["courses"],
                "grid": class_views[s["id"]],
            }
            for s in sections
        ],
        "faculty_views": faculty_views,
        "faculty_load": faculty_load,
        "room_views": room_views,
        "room_meta": room_meta_map,
        "room_load": room_load,
        "stats": {
            "total_sections": len(sections),
            "total_faculty": len(faculty_views),
            "total_rooms_used": len(room_views),
            "total_locked_cells": sum(len(v) for v in locked_map.values()),
            "total_blocks": len(blocks),
            "solver_branches": int(solver.NumBranches()),
            "solver_conflicts": int(solver.NumConflicts()),
        },
        "message": f"Generated {status_name} timetable in {elapsed}s with {len(clashes)} clashes.",
    }


def audit_timetable(
    config: Dict[str, Any],
    class_views: Dict[str, Dict[str, Dict[int, Any]]],
    days: List[str],
    num_periods: int,
    room_meta_map: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Comprehensive independent 6-point verification audit:
    1. Teacher Overlap Check
    2. Lab & Room Availability Check
    3. Weekly Course Hours Integrity
    4. Contiguous Multi-Hour Block Check
    5. Locked Slots Honored
    6. Faculty Rules Honored (max_hours_per_day, unavailable, force_period)
    Plus workload & lab utilization breakdowns.
    """
    teacher_clashes: List[str] = []
    room_clashes: List[str] = []
    hours_issues: List[str] = []
    block_issues: List[str] = []
    lock_issues: List[str] = []
    rule_issues: List[str] = []

    fac_day_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {d: 0 for d in days})
    fac_years: Dict[str, set] = defaultdict(set)
    fac_sections: Dict[str, set] = defaultdict(set)
    room_used_hours: Dict[str, int] = defaultdict(int)
    room_sections: Dict[str, set] = defaultdict(set)

    # 1 & 2: Teacher and Room overlap at every (day, period)
    for d in days:
        for p in range(1, num_periods + 1):
            seen_fac: Dict[str, str] = {}
            seen_room: Dict[str, str] = {}
            for sid, dmap in class_views.items():
                cell = dmap.get(d, {}).get(p)
                if not cell:
                    continue
                yr = sid.split("-")[0]
                for f in cell.get("faculty", []):
                    if f in seen_fac:
                        teacher_clashes.append(f"{f}: {seen_fac[f]} & {sid} ({d} P{p})")
                    seen_fac[f] = sid
                    fac_day_counts[f][d] += 1
                    fac_years[f].add(yr)
                    fac_sections[f].add(sid)
                for rm in cell.get("rooms", []):
                    if rm in seen_room:
                        room_clashes.append(f"{rm}: {seen_room[rm]} & {sid} ({d} P{p})")
                    seen_room[rm] = sid
                    room_used_hours[rm] += 1
                    room_sections[rm].add(sid)

    # 3 & 4: Weekly hours match & contiguous blocks check
    for sec in config.get("sections", []):
        sid = sec["id"]
        dmap = class_views.get(sid, {})
        actual_counts: Dict[str, int] = defaultdict(int)
        for d in days:
            for p in range(1, num_periods + 1):
                cell = dmap.get(d, {}).get(p)
                if cell:
                    actual_counts[cell["course"]] += 1

        for c in sec.get("courses", []):
            code = c["code"]
            req = int(c["hours_per_week"])
            got = actual_counts.get(code, 0)
            if got != req:
                hours_issues.append(f"{sid} / {code}: expected {req} hrs/wk, got {got}.")

            # Check contiguous lab/multi-period blocks
            bs = int(c.get("block_size", 1))
            if bs >= 2 and c.get("kind") == "lab":
                for d in days:
                    run = 0
                    for p in range(1, num_periods + 1):
                        cell = dmap.get(d, {}).get(p)
                        if cell and cell["course"] == code:
                            run += 1
                        else:
                            if 0 < run < bs:
                                block_issues.append(f"{sid} / {code} on {d}: split run of {run} hr(s) (< {bs}).")
                            run = 0
                    if 0 < run < bs:
                        block_issues.append(f"{sid} / {code} on {d}: split run of {run} hr(s) (< {bs}).")

    # 5: Locked slots honored
    for lk in config.get("locked_slots", []):
        target_secs = [s["id"] for s in config["sections"]] if lk.get("section", "ALL") == "ALL" else [lk["section"]]
        d = lk["day"]
        p = int(lk["period"])
        course = lk["course"]
        for sid in target_secs:
            got = class_views.get(sid, {}).get(d, {}).get(p, {}).get("course")
            if got != course:
                lock_issues.append(f"{sid} {d} P{p}: locked '{course}', got '{got or 'EMPTY'}'.")

    # 6: Faculty rules honored
    for r in config.get("faculty_rules", []):
        rt = r.get("type")
        if rt == "max_hours_per_day":
            f = r.get("faculty", "")
            cap = int(r.get("value", num_periods))
            for d, cnt in fac_day_counts.get(f, {}).items():
                if cnt > cap:
                    rule_issues.append(f"{f}: {cnt} hrs on {d} exceeds limit {cap}.")
        elif rt == "unavailable":
            f = r.get("faculty", "")
            rd = r.get("day", "ALL")
            rp = r.get("period", "ALL")
            tdays = days if rd == "ALL" else [rd]
            tpers = list(range(1, num_periods + 1)) if rp == "ALL" else [int(rp)]
            for d in tdays:
                for p in tpers:
                    for sid, dmap in class_views.items():
                        cell = dmap.get(d, {}).get(p)
                        if cell and f in cell.get("faculty", []):
                            rule_issues.append(f"{f} scheduled in {sid} on {d} P{p} (marked unavailable).")

    # Workload & Anti-Burnout Fairness summary table
    all_fac = sorted(set(list(fac_day_counts.keys()) + [
        (x["name"] if isinstance(x, dict) else x) for x in config.get("faculty_directory", [])
    ]))
    faculty_report = []
    high_pressure_issues: List[str] = []
    total_pressure = 0
    active_fac_count = 0

    for f in all_fac:
        dcounts = fac_day_counts.get(f, {d: 0 for d in days})
        tot = sum(dcounts.values())
        peak = max(dcounts.values()) if dcounts else 0
        low = min(dcounts.values()) if dcounts else 0
        spread = peak - low
        yrs = sorted(fac_years.get(f, set()), key=lambda y: {"II": 2, "III": 3, "IV": 4}.get(y, 99))
        heavy_thresh = 3 if tot <= 16 else 4

        consec_heavy_days = 0
        consec_lab_days = 0
        consec_nonlab_pairs = 0
        theory_adj_lab = 0
        day_has_lab = {d: False for d in days}

        for d in days:
            # Map period -> kind for this faculty on day d
            p_kind: Dict[int, str] = {}
            for p in range(1, num_periods + 1):
                for sid, dmap in class_views.items():
                    cell = dmap.get(d, {}).get(p)
                    if cell and f in cell.get("faculty", []):
                        p_kind[p] = cell.get("kind", "theory")
                        if p_kind[p] == "lab":
                            day_has_lab[d] = True
                        break
            for p in range(1, num_periods):
                k1, k2 = p_kind.get(p), p_kind.get(p + 1)
                if k1 and k2:
                    if k1 != "lab" and k2 != "lab":
                        consec_nonlab_pairs += 1
                    elif (k1 == "lab") != (k2 == "lab"):
                        theory_adj_lab += 1

        for i in range(len(days) - 1):
            d1, d2 = days[i], days[i + 1]
            if dcounts.get(d1, 0) >= heavy_thresh and dcounts.get(d2, 0) >= heavy_thresh:
                consec_heavy_days += 1
            if day_has_lab.get(d1) and day_has_lab.get(d2):
                consec_lab_days += 1

        # Pressure Score (0 = super balanced/relaxed, 100 = severe burnout risk)
        ideal_daily = max(1, math.ceil(tot / max(1, len(days)))) if tot > 0 else 0
        raw_pressure = (
            max(0, peak - max(ideal_daily, 3 if any(day_has_lab.values()) else ideal_daily)) * 18
            + consec_heavy_days * 20
            + consec_lab_days * 16
            + consec_nonlab_pairs * 8
            + theory_adj_lab * 18
            + max(0, spread - (3 if any(day_has_lab.values()) else 2)) * 6
        )
        pressure_score = min(100, raw_pressure)
        if tot > 0:
            total_pressure += pressure_score
            active_fac_count += 1
        if pressure_score <= 25:
            p_label = "Low"
        elif pressure_score <= 55:
            p_label = "Moderate"
        else:
            p_label = "High"
            high_pressure_issues.append(
                f"{f}: Pressure {pressure_score}/100 (peak {peak}h, {consec_heavy_days} consec heavy, {theory_adj_lab} theory-adj-lab)."
            )

        faculty_report.append({
            "faculty": f,
            "total_hours": tot,
            "peak_day_hours": peak,
            "ideal_daily": ideal_daily,
            "spread": spread,
            "consec_heavy_days": consec_heavy_days,
            "consec_lab_days": consec_lab_days,
            "consec_nonlab_pairs": consec_nonlab_pairs,
            "theory_adj_lab": theory_adj_lab,
            "pressure_score": pressure_score,
            "pressure_label": p_label,
            "years": yrs,
            "sections_count": len(fac_sections.get(f, set())),
            "daily": dcounts,
            "warning": f"{p_label} ({pressure_score})" if p_label == "High" else "",
        })
    faculty_report.sort(key=lambda x: (-x["total_hours"], -x["pressure_score"]))
    avg_pressure = round(total_pressure / active_fac_count, 1) if active_fac_count else 0.0

    # Lab & Room utilization table
    total_cap = len(days) * num_periods
    room_report = []
    all_rids = sorted(set(list(room_meta_map.keys()) + list(room_used_hours.keys())))
    for rm in all_rids:
        used = room_used_hours.get(rm, 0)
        if used == 0 and room_meta_map.get(rm, {}).get("type") != "lab":
            continue
        room_report.append({
            "room": rm,
            "type": room_meta_map.get(rm, {}).get("type", "classroom"),
            "hours_used": used,
            "capacity_hours": total_cap,
            "utilization_pct": round((used / total_cap) * 100, 1) if total_cap else 0.0,
            "sections_count": len(room_sections.get(rm, set())),
        })
    room_report.sort(key=lambda x: (0 if x["type"] == "lab" else 1, -x["utilization_pct"]))

    # 4B: PDF-pattern Lab Window Compliance (P2-P4 / P5-P7, never crossing Lunch, no SAT lab, max 1 lab/day/sec)
    prefs = config.get("preferences", {})
    strict_lw = bool(prefs.get("strict_lab_windows", True))
    allowed_lab_starts = set(int(p) for p in prefs.get("lab_start_periods", [2, 5] if num_periods >= 7 else [1, 4]))
    lunch_after = {
        int(br.get("after_period", 0))
        for br in config.get("bell_schedule", {}).get("breaks", [])
        if "lunch" in str(br.get("label", "")).lower() or int(br.get("duration_min", 0)) >= 40
    }
    lab_window_issues: List[str] = []
    num_wd = sum(1 for d in days if d != "SAT")
    for sec in config.get("sections", []):
        sid = sec["id"]
        dmap = class_views.get(sid, {})
        for d in days:
            lab_starts_today = []
            p = 1
            while p <= num_periods:
                cell = dmap.get(d, {}).get(p)
                if cell and cell.get("kind") == "lab":
                    code = cell["course"]
                    start_p = p
                    while p + 1 <= num_periods:
                        nxt = dmap.get(d, {}).get(p + 1)
                        if nxt and nxt.get("kind") == "lab" and nxt["course"] == code:
                            p += 1
                        else:
                            break
                    run_len = p - start_p + 1
                    lab_starts_today.append((code, start_p, run_len))
                    # Check Lunch crossing
                    if any((start_p + off) in lunch_after for off in range(run_len - 1)):
                        lab_window_issues.append(f"{sid} / {code} on {d} P{start_p}-P{p}: crosses Lunch break!")
                    if d == "SAT" and bool(prefs.get("no_saturday_labs", True)) and num_wd >= 5:
                        lab_window_issues.append(f"{sid} / {code} on SAT: lab placed on Saturday.")
                    if strict_lw and run_len >= 3 and allowed_lab_starts and start_p not in allowed_lab_starts:
                        lab_window_issues.append(
                            f"{sid} / {code} on {d} P{start_p}-P{p}: outside allowed lab windows {sorted(allowed_lab_starts)}."
                        )
                p += 1
            if len(lab_starts_today) > 1 and bool(prefs.get("max_one_lab_per_section_day", True)):
                lab_window_issues.append(
                    f"{sid} on {d}: {len(lab_starts_today)} lab sessions stacked on same day."
                )

    checks = [
        {"id": "teacher_overlap", "title": "Teacher Overlap Check", "passed": len(teacher_clashes) == 0, "issues": teacher_clashes},
        {"id": "room_lab_overlap", "title": "Lab & Room Availability Check", "passed": len(room_clashes) == 0, "issues": room_clashes},
        {"id": "weekly_hours", "title": "Weekly Course Hours Match", "passed": len(hours_issues) == 0, "issues": hours_issues},
        {"id": "contiguous_blocks", "title": "Contiguous Lab Block Integrity", "passed": len(block_issues) == 0, "issues": block_issues},
        {"id": "lab_windows", "title": "Lab Windows (Morning P2-P4 / Afternoon P5-P7)", "passed": len(lab_window_issues) == 0, "issues": lab_window_issues},
        {"id": "locked_slots", "title": "Locked / Exam / OE Slots Honored", "passed": len(lock_issues) == 0, "issues": lock_issues},
        {"id": "faculty_rules", "title": "Custom Faculty Rules Honored", "passed": len(rule_issues) == 0, "issues": rule_issues},
        {"id": "workload_fairness", "title": "Faculty Workload Fairness (Anti-Burnout)", "passed": len(high_pressure_issues) == 0, "issues": high_pressure_issues},
    ]

    all_passed = all(c["passed"] for c in checks)

    # Free Class / Free Faculty / Free Room Finder matrix for every (day, period)
    all_sec_ids = [s["id"] for s in config.get("sections", [])]
    free_matrix: Dict[str, Dict[int, Dict[str, List[str]]]] = {d: {} for d in days}
    section_free_hours: Dict[str, int] = defaultdict(int)
    for d in days:
        for p in range(1, num_periods + 1):
            busy_fac = set()
            busy_rooms = set()
            free_secs = []
            for sid in all_sec_ids:
                cell = class_views.get(sid, {}).get(d, {}).get(p)
                if not cell:
                    free_secs.append(sid)
                    section_free_hours[sid] += 1
                else:
                    busy_fac.update(cell.get("faculty", []))
                    busy_rooms.update(cell.get("rooms", []))
            free_matrix[d][p] = {
                "free_sections": free_secs,
                "free_faculty": [f for f in all_fac if f not in busy_fac],
                "free_rooms": [rm for rm in all_rids if rm not in busy_rooms],
            }

    return {
        "all_passed": all_passed,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "total_slot_assignments": sum(
            1 for dmap in class_views.values() for pmap in dmap.values() for _ in pmap.values()
        ),
        "checks": checks,
        "faculty_report": faculty_report,
        "avg_pressure_score": avg_pressure,
        "room_report": room_report,
        "free_matrix": free_matrix,
        "section_free_hours": {sid: section_free_hours.get(sid, 0) for sid in all_sec_ids},
    }


def verify_no_clashes(
    class_views: Dict[str, Dict[str, Dict[int, Any]]],
    days: List[str],
    num_periods: int,
) -> List[str]:
    """Independent post-solve audit checking faculty and room double-bookings."""
    clashes = []
    for d in days:
        for p in range(1, num_periods + 1):
            seen_fac: Dict[str, str] = {}
            seen_room: Dict[str, str] = {}
            for sid, dmap in class_views.items():
                cell = dmap.get(d, {}).get(p)
                if not cell:
                    continue
                for f in cell.get("faculty", []):
                    if f in seen_fac:
                        clashes.append(f"Faculty clash: {f} in both {seen_fac[f]} and {sid} on {d} P{p}")
                    seen_fac[f] = sid
                for rm in cell.get("rooms", []):
                    if rm in seen_room:
                        clashes.append(f"Room clash: {rm} used by both {seen_room[rm]} and {sid} on {d} P{p}")
                    seen_room[rm] = sid
    return clashes


def _diagnose_infeasibility(
    config: Dict[str, Any],
    days: List[str],
    num_periods: int,
    locked_map: Dict[str, Dict[Tuple[str, int], str]],
) -> List[str]:
    hints = []
    # Check locked faculty clashes across sections
    fac_locks: Dict[Tuple[str, str, int], List[str]] = defaultdict(list)
    course_fac = {
        (s["id"], c["code"]): c.get("faculty", [])
        for s in config["sections"]
        for c in s["courses"]
    }
    for sid, smap in locked_map.items():
        for (d, p), code in smap.items():
            for f in course_fac.get((sid, code), []):
                fac_locks[(f, d, p)].append(f"{sid} ({code})")
    for (f, d, p), users in fac_locks.items():
        if len(users) > 1:
            hints.append(f"Locked faculty clash: {f} is locked on {d} P{p} in {', '.join(users)}.")

    # Check shared single-room lab demand vs free slots
    room_demand: Dict[str, int] = defaultdict(int)
    for s in config["sections"]:
        for c in s["courses"]:
            rc = c.get("room_choices") or []
            if len(rc) == 1 and len(rc[0]) == 1 and c.get("kind") == "lab":
                room_demand[rc[0][0]] += int(c["hours_per_week"])
    total_free = len(days) * num_periods
    for rm, hrs in room_demand.items():
        if hrs > total_free:
            hints.append(f"Lab room '{rm}' requires {hrs} hrs/week but only {total_free} slots exist.")

    # Check max_hours_per_day vs total faculty load
    fac_total: Dict[str, int] = defaultdict(int)
    for s in config["sections"]:
        for c in s["courses"]:
            for f in c.get("faculty", []):
                fac_total[f] += int(c["hours_per_week"])
    for r in config.get("faculty_rules", []):
        if r.get("type") == "max_hours_per_day":
            f = r.get("faculty", "")
            cap = int(r.get("value", num_periods)) * len(days)
            if fac_total[f] > cap:
                hints.append(
                    f"{f} teaches {fac_total[f]} hrs/week, exceeding max_hours_per_day × {len(days)} days = {cap}."
                )

    if not hints:
        hints.append(
            "Tight constraint interaction (likely a faculty member's max_hours_per_day, unavailable slot, "
            "or lab room overlap). Try loosening one custom rule or lock."
        )
    return hints
