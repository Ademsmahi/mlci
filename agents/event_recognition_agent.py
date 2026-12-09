"""Agent 2: Event & Action Recognition Agent (Fine Pass).

Inspects ONLY the shortlisted candidate windows from Agent 1 at higher frame
sampling rates (with change-adaptive keyframe deduplication and boundary padding)
paired with full local transcript context, emitting strict typed FineEvent
records: {event_title, start_sec, end_sec, actions, key_objects_or_code, step_type}.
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

from agents.schemas import (
    VALID_STEP_TYPES,
    FineEvent,
    FinePassResult,
    TranscriptChunk,
)
from agents.segmentation_agent import (
    DEFAULT_RESULTS_DIR,
    load_or_generate_transcript,
)
from models.qwen_baseline import (
    _load_qwen_model,
    _parse_model_json_output,
    is_cuda_available,
)
from utils.video_manager import format_timestamp

_STEP_TYPE_PATTERNS: dict[str, tuple[str, ...]] = {
    "command_execution": (
        "run ", "running ", "docker build", "docker run", "terminal", "command",
        "execute", "cli", "pip ", "npm ", "git ", "pytest", "bash", "shell",
    ),
    "code_editing": (
        "write", "code", "dockerfile", "implement", "function", "class ",
        "import ", "def ", "const ", "script", "edit", "decimal", "integer",
        "variable", "endpoint", "query",
    ),
    "setup_or_config": (
        "create ", "install", "dependencies", "environment variable", "env ",
        "config", "setup", "template", "base image", "from ", "cmd", "port",
        "volume", "network",
    ),
    "debugging": (
        "error", "bug", "fix", "debug", "exception", "traceback", "issue",
        "broken", "crash", "fail",
    ),
    "verification": (
        "test", "verify", "check", "output", "inspect", "assert", "confirm",
        "result", "browser", "watch what happens",
    ),
    "explanation": (
        "concept", "means", "snapshot", "immutable", "architecture", "theory",
        "overview", "because", "therefore",
    ),
}

_TECH_ENTITY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bdocker\s+files?\b|\bdockerfile\b", "Dockerfile"),
    (r"\bdocker\s+build\b", "docker build"),
    (r"\bdocker\s+run\b", "docker run"),
    (r"\bdocker\s+compose\b", "docker compose"),
    (r"\bfrom\b(?=.*\b(?:template|ubuntu|image)\b)", "FROM"),
    (r"\brun\b(?=.*\b(?:terminal|command|install|dependenc)\b)", "RUN"),
    (r"\bdefault\s+command\b|\bcmd\b", "CMD"),
    (r"\bubuntu\b", "Ubuntu"),
    (r"\bpython\b", "Python"),
    (r"\bdecimal\b", "Decimal"),
    (r"\bfastapi\b", "FastAPI"),
    (r"\bflask\b", "Flask"),
    (r"\bpostgres(?:ql)?\b", "PostgreSQL"),
    (r"\bkubernetes\b", "Kubernetes"),
    (r"\bpytorch\b", "PyTorch"),
    (r"\bgit\b", "Git"),
    (r"\bterminal\b", "Terminal"),
    (r"\bcontainer(?:s)?\b", "Docker container"),
    (r"\bimage(?:\s+file)?\b", "Docker image"),
    (r"\bregistries\b|\bregistry\b", "Container registry"),
    (r"\benvironment\s+variables?\b", "Environment variables"),
)

_SUBEVENT_BREAK_PHRASES: tuple[str, ...] = (
    "and now",
    "we can then",
    "from there",
    "then the last",
    "create a",
    "now let's",
    "next,",
    "after that",
    "finally",
)


def _resize_to_pixel_budget(bgr_frame: np.ndarray, max_pixels: int) -> Image.Image:
    """Convert BGR OpenCV frame to RGB PIL Image capped within `max_pixels`."""
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    current_pixels = h * w
    if max_pixels > 0 and current_pixels > max_pixels:
        scale = math.sqrt(max_pixels / float(current_pixels))
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return Image.fromarray(rgb)


def sample_window_keyframes(
    video_path: str | Path,
    window_start: float,
    window_end: float,
    video_duration: float = 0.0,
    pad_sec: float = 4.0,
    fine_fps: float = 2.0,
    max_frames_per_window: int = 16,
    max_pixels: int = 336 * 336,
    diff_threshold: float = 0.025,
    max_gap_sec: float = 8.0,
) -> tuple[list[tuple[float, Image.Image]], int, list[float], float, float]:
    """
    Sample dense keyframes inside a padded window with change-adaptive deduplication.

    Skips redundant static frames (e.g., unchanged code/slide pauses) while
    preserving visual transitions and periodic anchors so higher-resolution frames
    fit inside T4 VRAM budgets.

    Returns:
        (keyframes[(ts, PIL.Image)], raw_frames_scanned, internal_change_peaks_sec, eff_start, eff_end)
    """
    eff_start = max(0.0, float(window_start) - max(0.0, pad_sec))
    eff_end = float(window_end) + max(0.0, pad_sec)
    if video_duration > 0:
        eff_end = min(float(video_duration), eff_end)
    if eff_end <= eff_start:
        eff_end = eff_start + 1.0

    vp = Path(video_path)
    if not video_path or not vp.exists() or not vp.is_file():
        return [], 0, [], round(eff_start, 2), round(eff_end, 2)

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        return [], 0, [], round(eff_start, 2), round(eff_end, 2)

    kept_entries: list[tuple[float, Image.Image]] = []
    change_peaks: list[float] = []
    raw_scanned = 0

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if native_fps <= 0.0:
            native_fps = 25.0
        actual_dur = total_frames / native_fps if total_frames > 0 else eff_end
        eff_end = min(eff_end, actual_dur) if actual_dur > eff_start else eff_end

        step = max(1, int(round(native_fps / max(0.5, fine_fps))))
        start_frame = max(0, int(math.floor(eff_start * native_fps)))
        end_frame = max(start_frame + 1, int(math.ceil(eff_end * native_fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        prev_kept_gray: np.ndarray | None = None
        last_kept_ts = -1e9
        last_frame_pair: tuple[float, np.ndarray] | None = None
        frame_idx = start_frame

        while frame_idx <= end_frame:
            grabbed = cap.grab()
            if not grabbed:
                break
            if (frame_idx - start_frame) % step == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    frame_idx += 1
                    continue

                raw_scanned += 1
                ts = round(frame_idx / native_fps, 2)
                small_gray = cv2.cvtColor(
                    cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                last_frame_pair = (ts, frame)

                if prev_kept_gray is None:
                    kept_entries.append((ts, _resize_to_pixel_budget(frame, max_pixels)))
                    prev_kept_gray = small_gray
                    last_kept_ts = ts
                else:
                    mad = float(np.mean(cv2.absdiff(prev_kept_gray, small_gray)) / 255.0)
                    if mad >= max(diff_threshold * 2.0, 0.05):
                        if not change_peaks or (ts - change_peaks[-1]) >= 3.0:
                            change_peaks.append(ts)
                    if mad >= diff_threshold or (ts - last_kept_ts) >= max_gap_sec:
                        kept_entries.append((ts, _resize_to_pixel_budget(frame, max_pixels)))
                        prev_kept_gray = small_gray
                        last_kept_ts = ts
            frame_idx += 1

        if last_frame_pair is not None and kept_entries:
            last_ts, last_bgr = last_frame_pair
            if last_ts - kept_entries[-1][0] >= 1.0:
                kept_entries.append((last_ts, _resize_to_pixel_budget(last_bgr, max_pixels)))
    finally:
        cap.release()

    if len(kept_entries) > max_frames_per_window >= 2:
        indices = np.linspace(0, len(kept_entries) - 1, num=max_frames_per_window, dtype=int)
        seen: set[int] = set()
        capped: list[tuple[float, Image.Image]] = []
        for idx in indices:
            i = int(idx)
            if i not in seen:
                seen.add(i)
                capped.append(kept_entries[i])
        kept_entries = capped

    return kept_entries, raw_scanned, change_peaks, round(eff_start, 2), round(eff_end, 2)


def _extract_local_chunks(
    chunks: list[TranscriptChunk],
    start_sec: float,
    end_sec: float,
) -> list[TranscriptChunk]:
    return [c for c in chunks if c.end_sec > start_sec and c.start_sec < end_sec]


def _format_transcript_lines(chunks: list[TranscriptChunk]) -> str:
    if not chunks:
        return "(No spoken transcript available for this window.)"
    return "\n".join(
        f"[{format_timestamp(c.start_sec)} ({c.start_sec:.1f}s) - "
        f"{format_timestamp(c.end_sec)} ({c.end_sec:.1f}s)] {c.text}"
        for c in chunks
    )


def _extract_objects_and_code(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    seen: set[str] = set()
    for pattern, label in _TECH_ENTITY_PATTERNS:
        if re.search(pattern, lower) and label.lower() not in seen:
            seen.add(label.lower())
            found.append(label)
    for token in re.findall(r"`([^`]{2,40})`", text):
        clean = token.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            found.append(clean)
    return found[:8]


def _classify_step_type(text: str, brief_tag: str) -> str:
    lower = text.lower()
    scores: dict[str, int] = {k: 0 for k in _STEP_TYPE_PATTERNS}
    for step_type, cues in _STEP_TYPE_PATTERNS.items():
        scores[step_type] = sum(1 for cue in cues if cue in lower)

    best_type = max(scores, key=lambda k: scores[k])
    if scores[best_type] > 0:
        return best_type
    if brief_tag == "code_walkthrough":
        return "code_editing"
    if brief_tag == "troubleshooting":
        return "debugging"
    if brief_tag == "practical_demo":
        return "demonstration"
    return "explanation"


def _extract_actions(chunks: list[TranscriptChunk]) -> list[str]:
    actions: list[str] = []
    for chunk in chunks:
        sentence = chunk.text.strip().rstrip(".")
        if not sentence:
            continue
        actions.append(sentence if len(sentence) <= 130 else sentence[:127].rstrip() + "...")
    return actions[:5]


def _synthesize_step_title(
    chunks: list[TranscriptChunk],
    key_objects: list[str],
    step_type: str,
) -> str:
    combined = " ".join(c.text.strip() for c in chunks).strip()
    if not combined:
        return f"Visual {step_type.replace('_', ' ')} step"
    first_clause = re.split(r"[.!?]", combined, maxsplit=1)[0].strip()
    if len(first_clause) <= 72:
        return first_clause
    if key_objects:
        return f"{step_type.replace('_', ' ').title()}: {', '.join(key_objects[:3])}"
    return first_clause[:69].rstrip() + "..."


def _extract_cpu_fine_events(
    window: dict[str, Any],
    eff_start: float,
    eff_end: float,
    local_chunks: list[TranscriptChunk],
    keyframes: list[tuple[float, Image.Image]],
    change_peaks: list[float],
    event_counter_start: int,
) -> list[FineEvent]:
    """Build fine-grained sub-events from local ASR chunks + visual change peaks on CPU."""
    win_id = str(window.get("window_id", "win"))
    brief_tag = str(window.get("brief_tag", "practical_demo"))
    win_conf = float(window.get("confidence", 0.6))
    frame_timestamps = [ts for ts, _ in keyframes]

    def _count_frames_in(s: float, e: float) -> int:
        if not frame_timestamps:
            return 0
        return sum(1 for ts in frame_timestamps if s <= ts <= e)

    if not local_chunks:
        # Visual-only fine split using detected intra-window visual peaks
        cuts = [eff_start, *[p for p in change_peaks if eff_start + 3.0 < p < eff_end - 3.0], eff_end]
        cuts = sorted({round(c, 2) for c in cuts})
        events: list[FineEvent] = []
        for idx in range(len(cuts) - 1):
            s, e = cuts[idx], cuts[idx + 1]
            if e <= s:
                continue
            events.append(
                FineEvent(
                    event_id=f"ev_{event_counter_start + len(events):02d}",
                    source_window_id=win_id,
                    event_title=f"Visual transition segment ({format_timestamp(s)} – {format_timestamp(e)})",
                    start_sec=s,
                    end_sec=e,
                    actions=[f"Observed {max(1, _count_frames_in(s, e))} distinct screen states inside {brief_tag}."],
                    key_objects_or_code=[],
                    step_type="demonstration" if brief_tag == "practical_demo" else "code_editing",
                    confidence=win_conf,
                    frames_used=_count_frames_in(s, e),
                )
            )
        return events

    # Group local transcript chunks into chronological sub-steps
    groups: list[list[TranscriptChunk]] = [[local_chunks[0]]]
    for chunk in local_chunks[1:]:
        curr_group = groups[-1]
        group_start = curr_group[0].start_sec
        prev_end = curr_group[-1].end_sec
        lower = chunk.text.lower()

        crossed_visual_peak = any(prev_end - 1.5 <= p <= chunk.start_sec + 1.5 for p in change_peaks)
        has_step_cue = any(phrase in lower for phrase in _SUBEVENT_BREAK_PHRASES)
        span_exceeded = (chunk.end_sec - group_start) >= 20.0

        if (crossed_visual_peak or has_step_cue or span_exceeded) and (chunk.start_sec - group_start) >= 6.0:
            groups.append([chunk])
        else:
            curr_group.append(chunk)

    fine_events: list[FineEvent] = []
    for grp in groups:
        s = round(max(eff_start, grp[0].start_sec), 2)
        e = round(min(eff_end, grp[-1].end_sec), 2)
        if e <= s:
            e = round(s + 1.0, 2)
        text = " ".join(c.text.strip() for c in grp)
        step_type = _classify_step_type(text, brief_tag)
        objs = _extract_objects_and_code(text)
        actions = _extract_actions(grp)
        title = _synthesize_step_title(grp, objs, step_type)
        fine_events.append(
            FineEvent(
                event_id=f"ev_{event_counter_start + len(fine_events):02d}",
                source_window_id=win_id,
                event_title=title,
                start_sec=s,
                end_sec=e,
                actions=actions,
                key_objects_or_code=objs,
                step_type=step_type,
                confidence=win_conf,
                frames_used=_count_frames_in(s, e),
            )
        )
    return fine_events


def _run_vlm_on_window(
    window: dict[str, Any],
    eff_start: float,
    eff_end: float,
    local_chunks: list[TranscriptChunk],
    keyframes: list[tuple[float, Image.Image]],
    user_query: str,
    focus: str,
    event_counter_start: int,
) -> tuple[list[FineEvent], float]:
    """Run Qwen2.5-VL-7B over timestamped keyframes + local transcript for a single window."""
    import torch

    model, processor = _load_qwen_model()
    win_id = str(window.get("window_id", "win"))
    brief_tag = str(window.get("brief_tag", "practical_demo"))
    win_conf = float(window.get("confidence", 0.7))

    content: list[dict[str, Any]] = []
    pil_images: list[Image.Image] = []
    for idx, (ts, pil_img) in enumerate(keyframes):
        content.append({"type": "text", "text": f"Frame {idx + 1} (t={ts:.1f}s):"})
        content.append({"type": "image", "image": pil_img})
        pil_images.append(pil_img)

    transcript_block = _format_transcript_lines(local_chunks)
    valid_steps_str = "|".join(VALID_STEP_TYPES)
    prompt = (
        "You are Agent 2 (Event & Action Recognition — Fine Pass) analyzing one shortlisted window "
        f"({eff_start:.1f}s to {eff_end:.1f}s, coarse tag: {brief_tag}).\n"
        f"User Query: {user_query}\n"
        f"Requested Focus: {focus}\n\n"
        f"Local Transcript:\n{transcript_block}\n\n"
        "Identify concrete practical sub-steps in chronological order using the EXACT global video "
        f"timestamps shown above (between {eff_start:.1f} and {eff_end:.1f}).\n"
        "Return ONLY valid JSON with this exact schema:\n"
        '{"events": [{"event_title": "...", "start_sec": 0.0, "end_sec": 0.0, '
        '"actions": ["..."], "key_objects_or_code": ["..."], '
        f'"step_type": "{valid_steps_str}"' + "}]}"
    )
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=pil_images if pil_images else None,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024**3))

    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    raw_text = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    parsed = _parse_model_json_output(raw_text)

    fine_events: list[FineEvent] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        title = str(item.get("event_title") or item.get("summary") or "").strip()
        if not title:
            continue
        s = max(eff_start, min(eff_end, float(item.get("start_sec", eff_start))))
        e = max(s, min(eff_end, float(item.get("end_sec", eff_end))))
        actions = item.get("actions") or []
        if not isinstance(actions, list):
            actions = [str(actions)]
        objs = item.get("key_objects_or_code") or []
        if not isinstance(objs, list):
            objs = [str(objs)]
        step_type = str(item.get("step_type") or "demonstration").strip()
        if step_type not in VALID_STEP_TYPES:
            step_type = "demonstration"
        frames_in_ev = sum(1 for ts, _ in keyframes if s <= ts <= e) or len(keyframes)
        fine_events.append(
            FineEvent(
                event_id=f"ev_{event_counter_start + len(fine_events):02d}",
                source_window_id=win_id,
                event_title=title,
                start_sec=round(s, 2),
                end_sec=round(e, 2),
                actions=[str(a) for a in actions],
                key_objects_or_code=[str(o) for o in objs],
                step_type=step_type,
                confidence=win_conf,
                frames_used=frames_in_ev,
            )
        )
    return fine_events, peak_vram_gb


def recognize_fine_events(
    agent1_result: dict[str, Any] | None = None,
    video_path: str | Path = "",
    video_id: str | None = None,
    fine_fps: float = 2.0,
    max_frames_per_window: int = 16,
    max_pixels: int = 336 * 336,
    pad_sec: float = 4.0,
    force_cpu_mode: bool = False,
    transcript_chunks: Sequence[Any] | None = None,
    ground_truth_events: Sequence[dict[str, Any]] | None = None,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    save_output: bool = True,
) -> dict[str, Any]:
    """
    Execute Agent 2 (Event & Action Recognition — Fine Pass).

    1. Loads Agent 1's shortlisted candidate windows (either passed directly or
       from results/agent1_segments_<video_id>.json).
    2. Loads the full local transcript (cached ASR, supplied, or offline stub).
    3. For each shortlisted window only, pads boundaries slightly and samples
       change-deduplicated dense frames at higher resolution.
    4. Runs Qwen2.5-VL-7B on timestamped keyframes (when CUDA is available and
       `force_cpu_mode=False`) or deterministic visual+ASR fine extraction on CPU.
    5. Persists typed FinePassResult JSON to results/agent2_events_<video_id>.json.
    """
    t0 = time.perf_counter()
    out_dir = Path(results_dir)
    vp_str = str(video_path) if video_path else ""
    resolved_id = (
        video_id
        or (str(agent1_result.get("video_id")) if agent1_result else "")
        or (Path(vp_str).stem if vp_str else "")
        or "video_sample"
    )

    if agent1_result is None:
        a1_path = out_dir / f"agent1_segments_{resolved_id}.json"
        if not a1_path.exists():
            raise FileNotFoundError(
                f"Agent 1 output not found at {a1_path}. Run Agent 1 before running Agent 2."
            )
        agent1_result = json.loads(a1_path.read_text(encoding="utf-8"))

    user_query = str(agent1_result.get("user_query", ""))
    focus = str(agent1_result.get("focus", "practical_demos"))
    video_duration = float(agent1_result.get("duration_sec", 0.0) or 0.0)
    shortlisted = list(agent1_result.get("shortlisted_windows", []))
    if not shortlisted:
        shortlisted = [
            w for w in agent1_result.get("all_windows", []) if w.get("keep_for_fine_pass")
        ]

    warnings: list[str] = []
    chunks, transcript_source = load_or_generate_transcript(
        video_id=resolved_id,
        video_path=vp_str,
        transcript_chunks=transcript_chunks,
        results_dir=out_dir,
        duration_sec=video_duration or None,
        ground_truth_events=ground_truth_events,
        allow_mock_transcript=not (vp_str and Path(vp_str).exists()),
        warnings=warnings,
    )

    use_vlm = (
        not force_cpu_mode
        and is_cuda_available()
        and bool(vp_str and Path(vp_str).exists())
    )

    all_events: list[FineEvent] = []
    raw_frames_total = 0
    frames_inspected_total = 0
    total_win_dur = 0.0
    peak_vram_gb = 0.0

    for win in shortlisted:
        w_start = float(win.get("start_sec", 0.0))
        w_end = float(win.get("end_sec", w_start))
        total_win_dur += max(0.0, w_end - w_start)

        keyframes, raw_scanned, change_peaks, eff_start, eff_end = sample_window_keyframes(
            video_path=vp_str,
            window_start=w_start,
            window_end=w_end,
            video_duration=video_duration,
            pad_sec=pad_sec,
            fine_fps=fine_fps,
            max_frames_per_window=max_frames_per_window,
            max_pixels=max_pixels,
        )
        raw_frames_total += raw_scanned
        frames_inspected_total += len(keyframes)

        local_chunks = _extract_local_chunks(chunks, eff_start, eff_end)
        if not local_chunks and win.get("transcript_excerpt"):
            local_chunks = [
                TranscriptChunk(
                    start_sec=w_start,
                    end_sec=w_end,
                    text=str(win["transcript_excerpt"]),
                )
            ]

        win_events: list[FineEvent] = []
        if use_vlm and keyframes:
            try:
                win_events, win_vram = _run_vlm_on_window(
                    window=win,
                    eff_start=eff_start,
                    eff_end=eff_end,
                    local_chunks=local_chunks,
                    keyframes=keyframes,
                    user_query=user_query,
                    focus=focus,
                    event_counter_start=len(all_events) + 1,
                )
                peak_vram_gb = max(peak_vram_gb, win_vram)
            except Exception as exc:
                warnings.append(
                    f"VLM fine pass failed on {win.get('window_id', '?')} ({type(exc).__name__}: {exc}); "
                    "used CPU visual+ASR fallback."
                )

        if not win_events:
            win_events = _extract_cpu_fine_events(
                window=win,
                eff_start=eff_start,
                eff_end=eff_end,
                local_chunks=local_chunks,
                keyframes=keyframes,
                change_peaks=change_peaks,
                event_counter_start=len(all_events) + 1,
            )

        all_events.extend(win_events)

    all_events.sort(key=lambda e: (e.start_sec, e.end_sec))

    if use_vlm:
        mode = "qwen2.5-vl-7b-fine"
    elif vp_str and Path(vp_str).exists():
        mode = f"cpu_visual_asr_fine_pass+{transcript_source}"
    else:
        mode = f"offline_fine_stub+{transcript_source}"

    result_obj = FinePassResult(
        video_id=resolved_id,
        user_query=user_query,
        focus=focus,
        inference_mode=mode,
        inference_time_sec=time.perf_counter() - t0,
        peak_vram_gb=peak_vram_gb,
        windows_inspected=len(shortlisted),
        total_window_duration_sec=total_win_dur,
        raw_frames_scanned=raw_frames_total,
        frames_inspected=frames_inspected_total,
        max_pixels_per_frame=int(max_pixels),
        events=all_events,
        warnings=warnings,
    )
    payload = result_obj.to_dict()

    if save_output:
        out_path = out_dir / f"agent2_events_{resolved_id}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload
