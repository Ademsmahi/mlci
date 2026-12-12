"""Agent 3: Synthesis & Verification Agent (Alignment & Formatting Pass).

Deduplicates overlapping Agent 2 fine events, enforces strict chronological
ordering, filters non-matching segments (e.g. padded intros/outros), verifies
that every cited timestamp is grounded inside Agent 1's shortlisted windows,
re-samples ambiguous boundaries on disk when visual cuts sit nearby, optionally
runs a VLM timeline verification pass on CUDA, and formats user-adapted
summaries (concise vs. step-by-step lab notes; Markdown or JSON chapters).
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from agents.event_recognition_agent import (
    _resize_to_pixel_budget,
    recognize_fine_events,
)
from agents.schemas import (
    VALID_DETAIL_LEVELS,
    VALID_OUTPUT_FORMATS,
    VALID_STEP_TYPES,
    SynthesisResult,
    VerifiedEvent,
)
from agents.segmentation_agent import (
    DEFAULT_RESULTS_DIR,
    load_or_generate_transcript,
    segment_video_coarse,
)
from models.model_manager import (
    get_model_manager,
    is_cuda_available,
    missing_identifiers,
    parse_json_salvage,
)
from utils.video_manager import format_timestamp

_OUTRO_INTRO_NOISE_PATTERNS: tuple[str, ...] = (
    "thanks for watching",
    "like and subscribe",
    "make sure to like",
    "stay tuned",
    "see you in the next",
    "this has been",
    "welcome to this video",
    "welcome to this course",
    "in this video we will",
)


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _temporal_overlap(s1: float, e1: float, s2: float, e2: float) -> tuple[float, float, float]:
    """Return (overlap_sec, iou, min_ratio)."""
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(1e-6, max(e1, e2) - min(s1, s2))
    min_dur = max(1e-6, min(e1 - s1, e2 - s2))
    return inter, inter / union, inter / min_dur


def _dedupe_str_list(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        clean = str(item).strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            out.append(clean)
    return out


def _is_non_matching_noise(ev: dict[str, Any], focus: str) -> bool:
    """Detect outro/intro fluff or off-focus items when focus is targeted."""
    if focus == "all":
        return False

    title = str(ev.get("event_title", "")).lower()
    actions = " ".join(str(a) for a in (ev.get("actions") or [])).lower()
    combined = f"{title} {actions}"
    objects = ev.get("key_objects_or_code") or []
    step_type = str(ev.get("step_type", "demonstration"))

    if any(pat in combined for pat in _OUTRO_INTRO_NOISE_PATTERNS) and not objects:
        return True

    if focus in ("practical_demos", "troubleshooting") and step_type == "explanation" and not objects:
        return True

    return False


def _filter_non_matching_events(
    events: list[dict[str, Any]],
    focus: str,
) -> tuple[list[dict[str, Any]], int]:
    """Remove non-matching segments while ensuring a non-empty fallback if inputs exist."""
    if not events:
        return [], 0
    kept = [ev for ev in events if not _is_non_matching_noise(ev, focus)]
    filtered_count = len(events) - len(kept)
    if not kept:
        # Safety guard: preserve highest-confidence event if everything was filtered
        best = max(events, key=lambda x: float(x.get("confidence", 0.0)))
        return [best], max(0, len(events) - 1)
    return kept, filtered_count


def _should_merge(a: dict[str, Any], b: dict[str, Any]) -> bool:
    s1, e1 = float(a.get("start_sec", 0.0)), float(a.get("end_sec", 0.0))
    s2, e2 = float(b.get("start_sec", 0.0)), float(b.get("end_sec", 0.0))
    inter, iou, min_ratio = _temporal_overlap(s1, e1, s2, e2)

    if iou >= 0.35 or min_ratio >= 0.50:
        return True

    title_a = str(a.get("event_title", "")).strip().lower()
    title_b = str(b.get("event_title", "")).strip().lower()
    actions_a = _token_set(" ".join(a.get("actions") or []) + " " + title_a)
    actions_b = _token_set(" ".join(b.get("actions") or []) + " " + title_b)
    sim = _jaccard(actions_a, actions_b)

    gap = max(0.0, s2 - e1)
    if (inter > 0 or gap <= 2.0) and (title_a == title_b or sim >= 0.55):
        return True
    return False


def _merge_two_events(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    s = min(float(a.get("start_sec", 0.0)), float(b.get("start_sec", 0.0)))
    e = max(float(a.get("end_sec", s)), float(b.get("end_sec", s)))
    conf_a = float(a.get("confidence", 0.0))
    conf_b = float(b.get("confidence", 0.0))
    primary = a if conf_a >= conf_b else b

    wins_a = a.get("source_window_ids") or ([a.get("source_window_id")] if a.get("source_window_id") else [])
    wins_b = b.get("source_window_ids") or ([b.get("source_window_id")] if b.get("source_window_id") else [])

    return {
        "event_title": str(primary.get("event_title", "")).strip(),
        "start_sec": round(s, 2),
        "end_sec": round(max(e, s + 0.5), 2),
        "actions": _dedupe_str_list([*(a.get("actions") or []), *(b.get("actions") or [])])[:6],
        "key_objects_or_code": _dedupe_str_list(
            [*(a.get("key_objects_or_code") or []), *(b.get("key_objects_or_code") or [])]
        )[:8],
        "step_type": str(primary.get("step_type", "demonstration")),
        "source_window_ids": _dedupe_str_list([*wins_a, *wins_b]),
        "confidence": round(max(conf_a, conf_b), 3),
    }


def _deduplicate_and_order_events(
    events: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Merge overlapping/duplicate clips and enforce strict non-overlapping chronological order."""
    if not events:
        return [], 0

    ordered = sorted(
        events,
        key=lambda ev: (float(ev.get("start_sec", 0.0)), float(ev.get("end_sec", 0.0))),
    )
    merged: list[dict[str, Any]] = []
    merges_count = 0

    for item in ordered:
        normalized = dict(item)
        if "source_window_ids" not in normalized:
            wid = str(normalized.get("source_window_id", "")).strip()
            normalized["source_window_ids"] = [wid] if wid else []

        merged_into_existing = False
        for k_idx in range(len(merged) - 1, max(-1, len(merged) - 5), -1):
            candidate = merged[k_idx]
            if _should_merge(candidate, normalized):
                merged[k_idx] = _merge_two_events(candidate, normalized)
                merges_count += 1
                merged_into_existing = True
                break
            if float(normalized.get("start_sec", 0.0)) - float(candidate.get("end_sec", 0.0)) > 15.0:
                break
        if not merged_into_existing:
            merged.append(normalized)

    # Resolve any remaining minor seam overlap between distinct consecutive events
    for idx in range(len(merged) - 1):
        curr = merged[idx]
        nxt = merged[idx + 1]
        if float(curr["end_sec"]) > float(nxt["start_sec"]):
            mid = round((float(curr["end_sec"]) + float(nxt["start_sec"])) / 2.0, 2)
            mid = max(float(curr["start_sec"]) + 0.5, min(float(nxt["end_sec"]) - 0.5, mid))
            curr["end_sec"] = round(mid, 2)
            nxt["start_sec"] = round(mid, 2)

    return merged, merges_count


def _find_boundary_transition(
    cap: cv2.VideoCapture,
    native_fps: float,
    total_dur: float,
    target_sec: float,
    min_bound: float,
    max_bound: float,
    radius_sec: float = 2.0,
    sample_fps: float = 3.0,
) -> tuple[float | None, int]:
    """Re-sample frames locally around `target_sec` to snap ambiguous cuts to sharp visual changes."""
    lo = max(min_bound, target_sec - radius_sec)
    hi = min(max_bound, total_dur, target_sec + radius_sec)
    if hi - lo < 0.75:
        return None, 0

    step = max(1, int(round(native_fps / max(1.0, sample_fps))))
    start_f = max(0, int(math.floor(lo * native_fps)))
    end_f = max(start_f + 1, int(math.ceil(hi * native_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    prev_gray: np.ndarray | None = None
    best_ts: float | None = None
    best_score = 0.0
    frames_read = 0
    f_idx = start_f

    while f_idx <= end_f:
        if not cap.grab():
            break
        if (f_idx - start_f) % step == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                frames_read += 1
                gray = cv2.cvtColor(
                    cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                ts = round(f_idx / native_fps, 2)
                if prev_gray is not None:
                    diff = float(np.mean(cv2.absdiff(prev_gray, gray)) / 255.0)
                    if diff > best_score:
                        best_score = diff
                        best_ts = ts
                prev_gray = gray
        f_idx += 1

    if best_ts is not None and best_score >= 0.14 and abs(best_ts - target_sec) >= 0.75:
        return best_ts, frames_read
    return None, frames_read


def _refine_ambiguous_boundaries(
    events: list[dict[str, Any]],
    video_path: str | Path,
    duration_sec: float,
) -> tuple[int, int]:
    """Re-sample only outer/cross-window ambiguous boundaries to keep Agent 3 fast."""
    vp = Path(video_path) if video_path else None
    if not vp or not vp.exists() or not vp.is_file() or not events:
        return 0, 0

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        return 0, 0

    refined_count = 0
    frames_checked = 0
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        actual_dur = (total_frames / native_fps) if total_frames > 0 else duration_sec
        bound_dur = actual_dur if actual_dur > 0 else duration_sec

        for idx, ev in enumerate(events):
            s = float(ev["start_sec"])
            e = float(ev["end_sec"])
            prev_end = float(events[idx - 1]["end_sec"]) if idx > 0 else 0.0
            next_start = float(events[idx + 1]["start_sec"]) if idx + 1 < len(events) else bound_dur

            curr_wins = set(ev.get("source_window_ids") or [])
            prev_wins = set(events[idx - 1].get("source_window_ids") or []) if idx > 0 else set()
            next_wins = set(events[idx + 1].get("source_window_ids") or []) if idx + 1 < len(events) else set()

            check_start = (idx == 0) or (curr_wins != prev_wins)
            check_end = (idx == len(events) - 1) or (curr_wins != next_wins)

            changed = False
            if check_start:
                new_s, n1 = _find_boundary_transition(
                    cap, native_fps, bound_dur, s, min_bound=prev_end, max_bound=e - 1.0
                )
                frames_checked += n1
                if new_s is not None and prev_end <= new_s < e - 1.0:
                    ev["start_sec"] = round(new_s, 2)
                    s = float(ev["start_sec"])
                    changed = True

            if check_end:
                new_e, n2 = _find_boundary_transition(
                    cap, native_fps, bound_dur, e, min_bound=s + 1.0, max_bound=next_start
                )
                frames_checked += n2
                if new_e is not None and s + 1.0 < new_e <= next_start:
                    ev["end_sec"] = round(new_e, 2)
                    changed = True

            ev["boundary_refined"] = changed
            if changed:
                refined_count += 1
    finally:
        cap.release()

    return refined_count, frames_checked


def _is_timestamp_grounded(
    start_sec: float,
    end_sec: float,
    shortlisted_windows: Sequence[dict[str, Any]],
    pad_tolerance_sec: float = 5.0,
) -> bool:
    """Check whether [start_sec, end_sec] falls inside the union of padded shortlisted windows."""
    if not shortlisted_windows:
        return True
    intervals = sorted(
        (
            max(0.0, float(w.get("start_sec", 0.0)) - pad_tolerance_sec),
            float(w.get("end_sec", 0.0)) + pad_tolerance_sec,
        )
        for w in shortlisted_windows
    )
    merged: list[list[float]] = []
    for ws, we in intervals:
        if merged and ws <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], we)
        else:
            merged.append([ws, we])
    return any(start_sec >= ws and end_sec <= we for ws, we in merged)


def _format_event_summary(ev: dict[str, Any], detail_level: str) -> str:
    title = str(ev.get("event_title", "")).strip()
    actions = [str(a).strip() for a in (ev.get("actions") or []) if str(a).strip()]
    objs = [str(o).strip() for o in (ev.get("key_objects_or_code") or []) if str(o).strip()]
    step_type = str(ev.get("step_type", "demonstration")).replace("_", " ")

    if detail_level == "concise":
        lead = actions[0] if actions else title
        tools_suffix = f" [{', '.join(objs[:4])}]" if objs else ""
        if title and title.lower() not in lead.lower():
            return f"{title}: {lead}{tools_suffix}"
        return f"{lead}{tools_suffix}"

    # step_by_step lab-notes summary
    parts = [f"[{step_type}] {title}"]
    if actions:
        parts.append("Steps: " + "; ".join(actions))
    if objs:
        parts.append("Tools/Code: " + ", ".join(objs))
    return " | ".join(parts)


def _render_markdown_summary(
    verified_events: list[VerifiedEvent],
    video_id: str,
    user_query: str,
    focus: str,
    detail_level: str,
) -> str:
    lines = [
        f"# Verified Video Summary: `{video_id}`",
        f"- **Focus:** `{focus}` | **Detail Level:** `{detail_level}`",
        f"- **Query:** {user_query}",
        "",
    ]
    if not verified_events:
        lines.append("_No matching verified events found._")
        return "\n".join(lines)

    for ev in verified_events:
        ts_range = f"{format_timestamp(ev.start_sec)} – {format_timestamp(ev.end_sec)}"
        lines.append(f"## {ev.event_id}: {ev.title} (`{ts_range}`)")
        if detail_level == "concise":
            lines.append(f"{ev.summary}")
        else:
            lines.append(f"- **Step Type:** `{ev.step_type}`")
            if ev.key_objects_or_code:
                lines.append(
                    "- **Key Objects / Code:** "
                    + ", ".join(f"`{o}`" for o in ev.key_objects_or_code)
                )
            if ev.actions:
                lines.append("- **Actions:**")
                for act in ev.actions:
                    lines.append(f"  - {act}")
        lines.append("")
    return "\n".join(lines).strip()


def _sample_representative_frames(
    video_path: Path,
    events: list[dict[str, Any]],
    max_pixels: int = 256 * 256,
) -> list[tuple[float, Image.Image]]:
    """Sample 1 midpoint frame per candidate event for optional VLM verification."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    sampled: list[tuple[float, Image.Image]] = []
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        for ev in events:
            mid = (float(ev["start_sec"]) + float(ev["end_sec"])) / 2.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(mid * native_fps))))
            ok, frame = cap.read()
            if ok and frame is not None:
                sampled.append((round(mid, 2), _resize_to_pixel_budget(frame, max_pixels)))
    finally:
        cap.release()
    return sampled


def _review_with_vlm(
    events: list[dict[str, Any]],
    video_path: str | Path,
    user_query: str,
    focus: str,
    detail_level: str,
    shortlisted_windows: Sequence[dict[str, Any]],
    transcript_evidence: str = "",
    pad_tolerance_sec: float = 5.0,
    max_pixels: int = 256 * 256,
) -> tuple[list[dict[str, Any]] | None, float, int]:
    """Have Qwen2.5-VL review the candidate timeline + midpoint frames via ModelManager."""
    mgr = get_model_manager()
    vp = Path(video_path) if video_path else None
    rep_frames = (
        _sample_representative_frames(vp, events, max_pixels=max_pixels)
        if (vp and vp.exists() and vp.is_file())
        else []
    )
    mgr.load_vlm()

    labels = [f"Candidate Step {idx + 1} Midpoint (t={ts:.1f}s):" for idx, (ts, _) in enumerate(rep_frames)]
    pil_images = [img for _, img in rep_frames]

    compact_timeline = []
    for ev in events:
        entry: dict[str, Any] = {
            "event_title": ev["event_title"],
            "start_sec": ev["start_sec"],
            "end_sec": ev["end_sec"],
            "actions": ev.get("actions", []),
            "key_objects_or_code": ev.get("key_objects_or_code", []),
            "step_type": ev.get("step_type", "demonstration"),
        }
        if transcript_evidence:
            unheard = missing_identifiers(
                f"{ev['event_title']}. {' '.join(ev.get('actions') or [])}",
                transcript_evidence,
            )
            if unheard:
                entry["verify_on_screen_terms"] = unheard[:5]
        compact_timeline.append(entry)

    prompt = (
        "You are Agent 3 (Synthesis & Verification Agent).\n"
        f"User Query: {user_query}\n"
        f"Focus: {focus} | Detail Level: {detail_level}\n"
        f"Candidate Timeline JSON:\n{json.dumps(compact_timeline, indent=2)}\n\n"
        "Verify strict chronological order, remove any off-focus/duplicate steps, reject any "
        "verify_on_screen_terms not visible on the frames, tighten event_title and actions, "
        "and keep every start_sec/end_sec grounded inside the candidate intervals.\n"
        "Return ONLY valid JSON:\n"
        '{"events": [{"event_title": "...", "start_sec": 0.0, "end_sec": 0.0, '
        '"actions": ["..."], "key_objects_or_code": ["..."], "step_type": "..."}]}'
    )

    mgr.reset_peak()
    raw_text = mgr.generate(
        prompt=prompt,
        images=pil_images,
        labels=labels,
        max_new_tokens=900,
        max_pixels=max_pixels,
    )
    peak_vram_gb = mgr.peak_gb()
    parsed_obj = parse_json_salvage(raw_text)
    if isinstance(parsed_obj, dict):
        parsed = parsed_obj.get("events", [])
    elif isinstance(parsed_obj, list):
        parsed = parsed_obj
    else:
        parsed = []

    verified_list: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        title = str(item.get("event_title") or item.get("summary") or "").strip()
        if not title:
            continue
        s = float(item.get("start_sec", 0.0))
        e = max(s, float(item.get("end_sec", s)))
        if not _is_timestamp_grounded(s, e, shortlisted_windows, pad_tolerance_sec=pad_tolerance_sec):
            continue
        step = str(item.get("step_type", "demonstration")).strip()
        if step not in VALID_STEP_TYPES:
            step = "demonstration"
        verified_list.append(
            {
                "event_title": title,
                "start_sec": round(s, 2),
                "end_sec": round(e, 2),
                "actions": [str(a) for a in (item.get("actions") or [])],
                "key_objects_or_code": [str(o) for o in (item.get("key_objects_or_code") or [])],
                "step_type": step,
                "source_window_ids": [],
                "confidence": 0.85,
            }
        )

    if not verified_list:
        return None, peak_vram_gb, len(rep_frames)
    return verified_list, peak_vram_gb, len(rep_frames)


def synthesize_and_verify(
    agent2_result: dict[str, Any] | None = None,
    agent1_result: dict[str, Any] | None = None,
    video_path: str | Path = "",
    video_id: str | None = None,
    detail_level: str = "step_by_step",
    output_format: str = "markdown",
    pad_tolerance_sec: float = 5.0,
    refine_boundaries: bool = True,
    force_cpu_mode: bool = False,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    save_output: bool = True,
) -> dict[str, Any]:
    """
    Execute Agent 3 (Synthesis & Verification — Alignment & Formatting Pass).

    1. Loads Agent 2 fine events (and Agent 1 shortlisted windows for grounding).
    2. Filters non-matching segments (e.g. outro tails) against requested `focus`.
    3. Deduplicates overlapping padded windows & enforces strict chronological ordering.
    4. Optionally re-samples ambiguous boundary neighborhoods on disk (4 fps) and
       runs a Qwen2.5-VL timeline verification pass when CUDA is active.
    5. Checks grounding + chronological invariants and formats user-adapted output
       (Markdown outline / JSON chapters + Phase 1/2/3 standardized `events`).
    """
    t0 = time.perf_counter()
    out_dir = Path(results_dir)
    vp_str = str(video_path) if video_path else ""
    resolved_detail = detail_level if detail_level in VALID_DETAIL_LEVELS else "step_by_step"
    resolved_format = output_format if output_format in VALID_OUTPUT_FORMATS else "markdown"

    resolved_id = (
        video_id
        or (str(agent2_result.get("video_id")) if agent2_result else "")
        or (str(agent1_result.get("video_id")) if agent1_result else "")
        or (Path(vp_str).stem if vp_str else "")
        or "video_sample"
    )

    if agent2_result is None:
        a2_path = out_dir / f"agent2_events_{resolved_id}.json"
        if not a2_path.exists():
            raise FileNotFoundError(
                f"Agent 2 output not found at {a2_path}. Run Agent 2 before Agent 3."
            )
        agent2_result = json.loads(a2_path.read_text(encoding="utf-8"))

    if agent1_result is None:
        a1_path = out_dir / f"agent1_segments_{resolved_id}.json"
        if a1_path.exists():
            agent1_result = json.loads(a1_path.read_text(encoding="utf-8"))

    user_query = str(agent2_result.get("user_query", ""))
    focus = str(agent2_result.get("focus", "practical_demos"))
    shortlisted = (
        list(agent1_result.get("shortlisted_windows", [])) if agent1_result else []
    )
    duration_sec = float(agent1_result.get("duration_sec", 0.0) or 0.0) if agent1_result else 0.0

    raw_events = [dict(ev) for ev in agent2_result.get("events", []) if isinstance(ev, dict)]
    filtered_events, filtered_count = _filter_non_matching_events(raw_events, focus)
    ordered_events, merges_count = _deduplicate_and_order_events(filtered_events)

    warnings: list[str] = []
    peak_vram_gb = float(agent2_result.get("peak_vram_gb", 0.0) or 0.0)
    boundary_frames_checked = 0
    vlm_frames_checked = 0
    use_vlm = not force_cpu_mode and is_cuda_available() and bool(ordered_events)

    chunks, _ = load_or_generate_transcript(
        video_id=resolved_id,
        video_path="",
        results_dir=out_dir,
        allow_mock_transcript=False,
    )
    transcript_evidence = " ".join(c.text for c in chunks)

    if use_vlm:
        try:
            vlm_events, vlm_vram, vlm_frames = _review_with_vlm(
                events=ordered_events,
                video_path=vp_str,
                user_query=user_query,
                focus=focus,
                detail_level=resolved_detail,
                shortlisted_windows=shortlisted,
                transcript_evidence=transcript_evidence,
                pad_tolerance_sec=pad_tolerance_sec,
            )
            peak_vram_gb = max(peak_vram_gb, vlm_vram)
            vlm_frames_checked += vlm_frames
            if vlm_events:
                ordered_events, extra_merges = _deduplicate_and_order_events(vlm_events)
                merges_count += extra_merges
        except Exception as exc:
            warnings.append(
                f"Agent 3 VLM review skipped ({type(exc).__name__}: {exc}); used deterministic verification."
            )

    refined_count = 0
    if refine_boundaries and vp_str and Path(vp_str).exists():
        refined_count, resampled_frames = _refine_ambiguous_boundaries(
            ordered_events, vp_str, duration_sec
        )
        boundary_frames_checked += resampled_frames

    verified_events: list[VerifiedEvent] = []
    all_grounded = True
    chronological_ok = True
    prev_end = 0.0

    for idx, ev in enumerate(ordered_events):
        s = round(max(0.0, float(ev.get("start_sec", 0.0))), 2)
        e = round(max(s, float(ev.get("end_sec", s))), 2)
        if s < prev_end - 0.01 or e < s:
            chronological_ok = False
        prev_end = e

        grounded = _is_timestamp_grounded(
            s, e, shortlisted, pad_tolerance_sec=pad_tolerance_sec
        )
        if not grounded:
            all_grounded = False

        summary_text = _format_event_summary(ev, resolved_detail)
        verified_events.append(
            VerifiedEvent(
                event_id=f"step_{idx + 1:02d}",
                title=str(ev.get("event_title", "")).strip(),
                start_sec=s,
                end_sec=e,
                summary=summary_text,
                actions=list(ev.get("actions") or []),
                key_objects_or_code=list(ev.get("key_objects_or_code") or []),
                step_type=str(ev.get("step_type", "demonstration")),
                source_window_ids=list(ev.get("source_window_ids") or []),
                confidence=float(ev.get("confidence", 0.7)),
                grounded=grounded,
                boundary_refined=bool(ev.get("boundary_refined", False)),
            )
        )

    markdown_summary = _render_markdown_summary(
        verified_events=verified_events,
        video_id=resolved_id,
        user_query=user_query,
        focus=focus,
        detail_level=resolved_detail,
    )

    a1_time = float(agent1_result.get("inference_time_sec", 0.0) or 0.0) if agent1_result else 0.0
    a2_time = float(agent2_result.get("inference_time_sec", 0.0) or 0.0)
    a3_time = time.perf_counter() - t0
    a2_frames = int(agent2_result.get("frames_inspected", 0) or 0)

    unheard_terms_count = 0
    if transcript_evidence:
        prefix_re = re.compile(
            r"^(?:setup or config|code editing|command execution|debugging|verification|demonstration|explanation)\s*:\s*",
            flags=re.IGNORECASE,
        )
        for ve in verified_events:
            clean_title = prefix_re.sub("", ve.title)
            if missing_identifiers(f"{clean_title}. {' '.join(ve.actions)}", transcript_evidence):
                unheard_terms_count += 1

    mode = "qwen2.5-vl-7b-verified" if use_vlm and not warnings else "deterministic_alignment+boundary_check"
    grounding_report = {
        "input_fine_events": len(raw_events),
        "non_matching_filtered": filtered_count,
        "duplicates_merged": merges_count,
        "verified_events_count": len(verified_events),
        "boundaries_refined": refined_count,
        "chronological_order_valid": chronological_ok,
        "all_timestamps_grounded": all_grounded,
        "events_with_unheard_terms": unheard_terms_count,
    }

    result_obj = SynthesisResult(
        video_id=resolved_id,
        user_query=user_query,
        focus=focus,
        detail_level=resolved_detail,
        output_format=resolved_format,
        inference_mode=mode,
        inference_time_sec=a3_time,
        total_pipeline_time_sec=a1_time + a2_time + a3_time,
        peak_vram_gb=peak_vram_gb,
        total_frames_inspected=a2_frames + boundary_frames_checked + vlm_frames_checked,
        boundary_frames_inspected=boundary_frames_checked,
        grounding_report=grounding_report,
        markdown_summary=markdown_summary,
        verified_events=verified_events,
        warnings=warnings,
    )
    payload = result_obj.to_dict()

    if save_output:
        out_path = out_dir / f"agent3_summary_{resolved_id}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload


def run_3agent_pipeline(
    video_path: str | Path = "",
    user_query: str = "Find practical coding demonstrations and hands-on steps.",
    focus: str = "practical_demos",
    detail_level: str = "step_by_step",
    output_format: str = "markdown",
    video_id: str | None = None,
    duration_sec: float | None = None,
    sample_fps: float = 0.5,
    min_segment_sec: float = 20.0,
    min_confidence: float = 0.30,
    fine_fps: float = 1.5,
    max_frames_per_window: int = 8,
    max_pixels: int = 256 * 256,
    pad_sec: float = 4.0,
    force_cpu_mode: bool = False,
    preload_model: bool = True,
    transcript_chunks: Sequence[Any] | None = None,
    ground_truth_events: Sequence[dict[str, Any]] | None = None,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Run Agent 1 -> Agent 2 -> Agent 3 end-to-end (optionally preloading VLM on CUDA)."""
    a1 = segment_video_coarse(
        video_path=video_path,
        user_query=user_query,
        focus=focus,
        video_id=video_id,
        duration_sec=duration_sec,
        sample_fps=sample_fps,
        min_segment_sec=min_segment_sec,
        min_confidence=min_confidence,
        transcript_chunks=transcript_chunks,
        ground_truth_events=ground_truth_events,
        results_dir=results_dir,
    )
    if preload_model and not force_cpu_mode and is_cuda_available():
        get_model_manager().load_vlm()
    a2 = recognize_fine_events(
        agent1_result=a1,
        video_path=video_path,
        video_id=a1["video_id"],
        fine_fps=fine_fps,
        max_frames_per_window=max_frames_per_window,
        max_pixels=max_pixels,
        pad_sec=pad_sec,
        force_cpu_mode=force_cpu_mode,
        transcript_chunks=transcript_chunks,
        ground_truth_events=ground_truth_events,
        results_dir=results_dir,
    )
    a3 = synthesize_and_verify(
        agent2_result=a2,
        agent1_result=a1,
        video_path=video_path,
        video_id=a1["video_id"],
        detail_level=detail_level,
        output_format=output_format,
        pad_tolerance_sec=pad_sec + 1.0,
        force_cpu_mode=force_cpu_mode,
        results_dir=results_dir,
    )
    return {
        "agent1": a1,
        "agent2": a2,
        "agent3": a3,
    }
