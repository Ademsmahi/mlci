"""Agent 1: Temporal Grounding & Segmentation Agent (Coarse Pass).

Splits long educational videos into typed candidate windows
[start_sec, end_sec, confidence, brief_tag] by fusing lightweight visual
boundary cues (HSV histogram + luminance diffs via OpenCV) with speech/ASR
transcript cues, then filtering for the user's requested focus before handing
shortlisted windows to Agent 2.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from agents.schemas import (
    VALID_FOCUSES,
    CandidateWindow,
    SegmentationResult,
    TranscriptChunk,
)
from models.model_manager import (
    _preload_cuda12_libs,
    get_model_manager,
    get_whisper_size,
    is_cuda_available,
)

DEFAULT_RESULTS_DIR = Path("results")

# Speech-cue lexicons tuned for educational / programming / lab walkthroughs.
_TAG_CUE_PATTERNS: dict[str, tuple[str, ...]] = {
    "practical_demo": (
        "let's test",
        "now let's",
        "in the terminal",
        "open terminal",
        "run this",
        "let's run",
        "execute",
        "live demo",
        "live coding",
        "demo",
        "watch what happens",
        "output",
        "console",
        "browser",
        "docker run",
        "command line",
        "let's try",
        "hands-on",
    ),
    "code_walkthrough": (
        "implement",
        "write the code",
        "let's write",
        "function",
        "class ",
        "import ",
        "def ",
        "const ",
        "python",
        "decimal",
        "integer",
        "dockerfile",
        "compose",
        "endpoint",
        "query",
        "script",
        "variable",
        "tensor",
        "loop",
        "code",
        "cli",
    ),
    "troubleshooting": (
        "error",
        "bug",
        "fix",
        "debug",
        "exception",
        "traceback",
        "failed",
        "issue",
        "broken",
        "crash",
        "mistake",
        "why did",
    ),
    "slide_lecture": (
        "theory",
        "concept",
        "architecture",
        "diagram",
        "definition",
        "formula",
        "equation",
        "asymptotic",
        "ieee 754",
        "representation",
        "overview",
        "historical",
        "slide",
        "historically",
        "motivation",
        "conceptually",
    ),
    "intro_outro": (
        "welcome",
        "in this video",
        "in this course",
        "what we will cover",
        "prerequisites",
        "thanks for watching",
        "subscribe",
        "see you in the next",
        "outro",
    ),
    "qa_or_recap": (
        "recap",
        "to summarize",
        "in summary",
        "key takeaways",
        "best practices",
        "q&a",
        "questions",
    ),
}

_FOCUS_ALLOWED_TAGS: dict[str, set[str]] = {
    "practical_demos": {"practical_demo", "code_walkthrough", "troubleshooting"},
    "concepts_and_theory": {"slide_lecture", "code_walkthrough", "qa_or_recap"},
    "troubleshooting": {"troubleshooting", "practical_demo", "code_walkthrough"},
    "all": {
        "practical_demo",
        "code_walkthrough",
        "troubleshooting",
        "slide_lecture",
        "intro_outro",
        "qa_or_recap",
        "general_segment",
    },
}

_TRANSITION_PHRASES: tuple[str, ...] = (
    "now let's",
    "next, let's",
    "next we",
    "moving on",
    "let's test",
    "let's run",
    "let's switch",
    "let's open",
    "let's build",
    "let's implement",
    "time to",
)


def _normalize_transcript(raw_chunks: Sequence[Any] | None) -> list[TranscriptChunk]:
    """Convert dicts or TranscriptChunk instances into sorted TranscriptChunk objects."""
    if not raw_chunks:
        return []
    normalized: list[TranscriptChunk] = []
    for item in raw_chunks:
        if isinstance(item, TranscriptChunk):
            if item.text.strip():
                normalized.append(item)
        elif isinstance(item, dict):
            text = str(item.get("text") or item.get("summary") or "").strip()
            if not text:
                continue
            start = float(item.get("start_sec", item.get("start", 0.0)))
            end = float(item.get("end_sec", item.get("end", start)))
            normalized.append(
                TranscriptChunk(start_sec=max(0.0, start), end_sec=max(start, end), text=text)
            )
    normalized.sort(key=lambda c: (c.start_sec, c.end_sec))
    return normalized


def _decode_audio_with_pyav(
    video_path: Path,
    sample_rate: int = 16000,
) -> tuple[np.ndarray | None, str | None]:
    """
    Decode audio from a video file into a 16 kHz mono float32 NumPy array via PyAV.

    Bypasses faster-whisper's `av.open(..., metadata_errors="ignore")` call which
    raises TypeError on PyAV >= 19, and explicitly detects video-only files.
    """
    if importlib.util.find_spec("av") is None:
        return None, None

    import av

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=sample_rate,
    )
    pcm_parts: list[np.ndarray] = []
    with av.open(str(video_path), mode="r") as container:
        if not container.streams.audio:
            return None, (
                "Video file has no audio stream; running visual-only "
                "(with yt-dlp without ffmpeg, use `-f \"best[ext=mp4][acodec!=none][vcodec!=none]\"`)."
            )
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                if arr.size:
                    pcm_parts.append(arr.reshape(-1))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            if arr.size:
                pcm_parts.append(arr.reshape(-1))

    if not pcm_parts:
        return None, "Audio stream was empty; running visual-only."

    audio = np.concatenate(pcm_parts).astype(np.float32) / 32768.0
    return audio, None


def _transcribe_with_asr(
    video_path: Path,
    warnings: list[str] | None = None,
) -> tuple[list[TranscriptChunk], str]:
    """Run local ASR via faster-whisper or openai-whisper if installed."""
    if not video_path.exists():
        return [], "none"

    has_faster_whisper = importlib.util.find_spec("faster_whisper") is not None
    has_whisper = importlib.util.find_spec("whisper") is not None

    if has_faster_whisper:
        try:
            from faster_whisper import WhisperModel

            audio_input: Any = str(video_path)
            decoded_audio, audio_warning = _decode_audio_with_pyav(video_path)
            if audio_warning is not None:
                if warnings is not None:
                    warnings.append(audio_warning)
                return [], "none"
            if decoded_audio is not None:
                audio_input = decoded_audio

            # Single-owner GPU lifecycle: unload VLM before loading Whisper
            mgr = get_model_manager()
            mgr.unload()
            w_size = get_whisper_size()
            force_cpu = os.environ.get("MLCI_WHISPER_DEVICE", "").lower() == "cpu"
            attempts = (
                [("cpu", "int8", 1)]
                if (force_cpu or not is_cuda_available())
                else [("cuda", "int8_float16", 5), ("cpu", "int8", 1)]
            )

            last_exc: Exception | None = None
            for device, compute_type, beam_size in attempts:
                try:
                    if device == "cuda":
                        _preload_cuda12_libs()
                    model = WhisperModel(w_size, device=device, compute_type=compute_type)
                    segments, _ = model.transcribe(
                        audio_input,
                        vad_filter=True,
                        beam_size=beam_size,
                    )
                    chunks = [
                        TranscriptChunk(start_sec=float(s.start), end_sec=float(s.end), text=s.text)
                        for s in segments
                        if s.text and s.text.strip()
                    ]
                    del model
                    mgr.unload()
                    return _normalize_transcript(chunks), f"faster_whisper:{w_size}"
                except Exception as exc:
                    last_exc = exc
                    mgr.unload()
            if last_exc is not None and warnings is not None:
                warnings.append(f"faster-whisper failed ({type(last_exc).__name__}: {last_exc})")
        except Exception as exc:
            if warnings is not None:
                warnings.append(f"faster-whisper failed ({type(exc).__name__}: {exc})")

    if has_whisper:
        try:
            import whisper

            model = whisper.load_model("tiny")
            out = model.transcribe(str(video_path))
            chunks = [
                TranscriptChunk(
                    start_sec=float(s["start"]),
                    end_sec=float(s["end"]),
                    text=str(s["text"]),
                )
                for s in out.get("segments", [])
                if str(s.get("text", "")).strip()
            ]
            return _normalize_transcript(chunks), "whisper:tiny"
        except Exception as exc:
            if warnings is not None:
                warnings.append(f"openai-whisper failed ({type(exc).__name__}: {exc})")

    if not has_faster_whisper and not has_whisper and warnings is not None:
        warnings.append(
            "No local ASR engine installed (install `faster-whisper` to enable speech+visual fusion; running visual-only)."
        )

    return [], "none"


def _save_transcript_cache(
    chunks: list[TranscriptChunk],
    source: str,
    video_id: str,
    results_dir: str | Path,
) -> None:
    """Persist real ASR transcripts to results/transcript_<video_id>.json for reuse."""
    if not chunks:
        return
    cache_path = Path(results_dir) / f"transcript_{video_id}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "video_id": video_id,
        "source": source,
        "chunks": [c.to_dict() for c in chunks],
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_or_generate_transcript(
    video_id: str,
    video_path: str | Path = "",
    transcript_chunks: Sequence[Any] | None = None,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    duration_sec: float | None = None,
    ground_truth_events: Sequence[dict[str, Any]] | None = None,
    allow_mock_transcript: bool = True,
    warnings: list[str] | None = None,
) -> tuple[list[TranscriptChunk], str]:
    """
    Resolve timestamped transcript chunks in priority order:
    1. Explicitly supplied transcript_chunks
    2. Cached results/transcript_<video_id>.json
    3. Local faster-whisper / openai-whisper ASR (if installed & .mp4 exists; cached on success)
    4. Deterministic offline fallback ONLY when no real .mp4 exists on disk
    """
    if transcript_chunks:
        return _normalize_transcript(transcript_chunks), "provided"

    cached_path = Path(results_dir) / f"transcript_{video_id}.json"
    if cached_path.exists():
        try:
            payload = json.loads(cached_path.read_text(encoding="utf-8"))
            raw = payload.get("chunks", payload) if isinstance(payload, dict) else payload
            parsed = _normalize_transcript(raw)
            if parsed:
                return parsed, "cached_json"
        except Exception:
            pass

    vp = Path(video_path) if video_path else None
    has_real_video = bool(vp and vp.exists() and vp.is_file())
    if has_real_video and vp is not None:
        asr_chunks, source = _transcribe_with_asr(vp, warnings=warnings)
        if asr_chunks:
            _save_transcript_cache(asr_chunks, source, video_id, results_dir)
            return asr_chunks, source
        # Never pollute a real .mp4 with fabricated offline_synthetic speech cues.
        return [], "none"

    if not allow_mock_transcript:
        return [], "none"

    if ground_truth_events:
        synthetic: list[TranscriptChunk] = []
        for ev in ground_truth_events:
            start = float(ev.get("start_sec", 0.0))
            end = float(ev.get("end_sec", start + 60.0))
            summary = str(ev.get("summary", "")).strip()
            if not summary:
                continue
            synthetic.append(
                TranscriptChunk(
                    start_sec=start,
                    end_sec=max(start + 5.0, end),
                    text=summary,
                )
            )
        if synthetic:
            return _normalize_transcript(synthetic), "offline_metadata_stub"

    total = float(duration_sec) if duration_sec and duration_sec > 30 else 480.0
    fallback = [
        TranscriptChunk(0.0, total * 0.15, "Welcome! In this video we introduce the setup and prerequisites."),
        TranscriptChunk(total * 0.15, total * 0.42, "Conceptually, here is the core architecture and theory diagram."),
        TranscriptChunk(total * 0.42, total * 0.78, "Now let's open the terminal, write the code, and run a live demo."),
        TranscriptChunk(total * 0.78, total, "To fix edge-case errors and recap key takeaways, let's test the output."),
    ]
    return fallback, "offline_synthetic"


def detect_visual_boundaries(
    video_path: str | Path,
    sample_fps: float = 1.0,
    min_segment_sec: float = 20.0,
    sensitivity_sigma: float = 1.25,
    min_change_threshold: float = 0.18,
    cache_dir: str | Path | None = None,
) -> tuple[list[float], float, list[tuple[float, float]]]:
    """
    Detect shot, slide, and screen-transition boundaries using lightweight OpenCV cues.

    Combines normalized HSV histogram distance (sensitive to slide/IDE/terminal palette
    changes) with grayscale frame difference (sensitive to layout/scroll changes) at
    low sampling FPS without loading any VLM into memory. Results are cached by file
    fingerprint when `cache_dir` is provided so repeat runs take <10 ms.

    Returns:
        (boundary_timestamps_sec, detected_duration_sec, timeline_change_scores)
    """
    vp = Path(video_path)
    if not vp.exists() or not vp.is_file():
        return [], 0.0, []

    cache_file: Path | None = None
    if cache_dir is not None:
        st = vp.stat()
        key_raw = json.dumps(
            [
                st.st_size,
                st.st_mtime_ns,
                round(float(sample_fps), 3),
                round(float(min_segment_sec), 2),
                round(float(sensitivity_sigma), 3),
                round(float(min_change_threshold), 3),
            ]
        ).encode()
        cache_file = Path(cache_dir) / f"probe_{hashlib.sha1(key_raw).hexdigest()[:10]}.json"
        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                return (
                    [float(t) for t in cached.get("boundaries", [])],
                    float(cached.get("duration_sec", 0.0)),
                    [(float(ts), float(sc)) for ts, sc in cached.get("scores", [])],
                )
            except Exception:
                pass

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        return [], 0.0, []

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if native_fps <= 0.0:
            native_fps = 25.0
        duration_sec = total_frames / native_fps if total_frames > 0 else 0.0

        step = max(1, int(round(native_fps / max(0.2, sample_fps))))
        prev_hist: np.ndarray | None = None
        prev_gray: np.ndarray | None = None

        scores: list[tuple[float, float]] = []
        frame_idx = 0

        while True:
            grabbed = cap.grab()
            if not grabbed:
                break
            if frame_idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    frame_idx += 1
                    continue

                timestamp_sec = frame_idx / native_fps
                small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
                cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)

                if prev_hist is not None and prev_gray is not None:
                    hist_dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                    gray_diff = float(np.mean(cv2.absdiff(prev_gray, gray)) / 255.0)
                    combined = 0.65 * min(1.0, max(0.0, hist_dist)) + 0.35 * min(1.0, max(0.0, gray_diff))
                    scores.append((round(timestamp_sec, 2), round(combined, 4)))

                prev_hist = hist
                prev_gray = gray
            frame_idx += 1

        if duration_sec <= 0.0 and frame_idx > 0:
            duration_sec = frame_idx / native_fps
    finally:
        cap.release()

    if not scores:
        return [], round(duration_sec, 2), []

    vals = np.array([s for _, s in scores], dtype=np.float32)
    adaptive_thresh = max(
        float(min_change_threshold),
        float(np.mean(vals) + sensitivity_sigma * np.std(vals)),
    )

    boundaries: list[float] = []
    last_boundary = 0.0
    for idx, (ts, score) in enumerate(scores):
        if ts < min_segment_sec or (duration_sec - ts) < (min_segment_sec * 0.5):
            continue
        is_local_peak = True
        if idx > 0 and scores[idx - 1][1] > score:
            is_local_peak = False
        if idx + 1 < len(scores) and scores[idx + 1][1] > score:
            is_local_peak = False

        if score >= adaptive_thresh and is_local_peak and (ts - last_boundary) >= min_segment_sec:
            boundaries.append(round(ts, 2))
            last_boundary = ts

    rounded_dur = round(duration_sec, 2)
    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(
                    {
                        "boundaries": boundaries,
                        "duration_sec": rounded_dur,
                        "scores": scores,
                    }
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    return boundaries, rounded_dur, scores


def _query_keywords(user_query: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_]+", user_query.lower())
    stop = {
        "the", "and", "for", "this", "that", "with", "from", "into", "each",
        "video", "tutorial", "segment", "summarize", "summary", "clearly",
        "events", "chronological", "section", "sections", "focus", "only",
        "find", "freecodecamp", "course", "explain", "show", "walk", "through",
    }
    return {t for t in tokens if len(t) >= 3 and t not in stop}


def _score_and_tag_window(
    start_sec: float,
    end_sec: float,
    duration_sec: float,
    transcript_chunks: list[TranscriptChunk],
    visual_scores: list[tuple[float, float]],
    boundary_score_map: dict[float, float],
    user_query: str,
    focus: str,
) -> tuple[str, float, float, float, str]:
    """Classify a candidate window's brief_tag and compute visual/speech/confidence scores."""
    overlapping = [
        c for c in transcript_chunks if c.end_sec > start_sec and c.start_sec < end_sec
    ]
    excerpt = " ".join(c.text.strip() for c in overlapping).strip()
    lower_text = excerpt.lower()

    has_visual_signal = bool(visual_scores)
    # 1. Visual cue score: average intra-window visual dynamics + incoming boundary strength
    if has_visual_signal:
        in_window_scores = [s for ts, s in visual_scores if start_sec <= ts <= end_sec]
        mean_activity = float(np.mean(in_window_scores)) if in_window_scores else 0.15
        boundary_boost = boundary_score_map.get(round(start_sec, 2), 0.15)
        visual_cue_score = min(
            1.0, max(0.0, 0.55 * min(1.0, mean_activity * 2.2) + 0.45 * boundary_boost)
        )
    else:
        visual_cue_score = 0.0

    # 2. Speech cue matching across educational segment archetypes
    tag_scores: dict[str, float] = {tag: 0.0 for tag in _TAG_CUE_PATTERNS}
    for tag, phrases in _TAG_CUE_PATTERNS.items():
        hits = sum(1 for p in phrases if p in lower_text)
        if hits > 0:
            tag_scores[tag] = min(1.0, 0.40 + 0.22 * hits)

    # Positional prior for short opening/closing segments when speech cues are weak
    if start_sec <= 5.0 and (end_sec - start_sec) <= max(45.0, duration_sec * 0.15):
        tag_scores["intro_outro"] += 0.25
    if end_sec >= max(0.0, duration_sec - 5.0) and (end_sec - start_sec) <= max(45.0, duration_sec * 0.15):
        tag_scores["qa_or_recap"] += 0.2

    # Boost practical/code tags slightly when real visual change activity is high (IDE/terminal motion)
    if has_visual_signal and visual_cue_score >= 0.45:
        tag_scores["practical_demo"] += 0.12
        tag_scores["code_walkthrough"] += 0.08

    best_tag = "general_segment"
    best_tag_score = 0.0
    for tag, val in tag_scores.items():
        if val > best_tag_score:
            best_tag = tag
            best_tag_score = val

    # 3. Query keyword alignment (acts as a relevance boost rather than penalizing generic prompts)
    q_terms = _query_keywords(user_query)
    if q_terms and lower_text:
        matched = sum(1 for t in q_terms if t in lower_text)
        query_overlap = min(1.0, matched / max(1, min(len(q_terms), 3)))
    else:
        query_overlap = 0.0

    if query_overlap > 0:
        speech_cue_score = min(1.0, max(0.0, 0.72 * best_tag_score + 0.28 * query_overlap))
    elif lower_text:
        speech_cue_score = min(1.0, max(0.0, best_tag_score if best_tag_score > 0 else 0.20))
    else:
        speech_cue_score = 0.0

    # 4. Intent-aware confidence
    allowed_tags = _FOCUS_ALLOWED_TAGS.get(focus, _FOCUS_ALLOWED_TAGS["all"])
    intent_alignment = 1.0 if best_tag in allowed_tags else 0.30
    if best_tag == "general_segment":
        intent_alignment = 0.65

    if has_visual_signal and not lower_text:
        # Visual-only mode (no transcript): score directly from visual activity & boundary cues
        base_conf = min(0.95, 0.15 + 0.85 * visual_cue_score)
        if best_tag == "general_segment":
            intent_alignment = 0.75
    elif has_visual_signal:
        base_conf = 0.55 * speech_cue_score + 0.35 * visual_cue_score + 0.10 * query_overlap
    else:
        base_conf = 0.88 * speech_cue_score + 0.12 * query_overlap

    raw_conf = base_conf * intent_alignment
    confidence = min(0.99, max(0.05, round(raw_conf, 3)))

    trimmed_excerpt = excerpt[:220] + ("..." if len(excerpt) > 220 else "")
    return best_tag, confidence, round(visual_cue_score, 3), round(speech_cue_score, 3), trimmed_excerpt


def _build_cutpoints(
    duration_sec: float,
    visual_boundaries: list[float],
    transcript_chunks: list[TranscriptChunk],
    min_segment_sec: float = 20.0,
    max_window_sec: float = 180.0,
    fallback_window_sec: float = 120.0,
) -> list[float]:
    """Fuse visual cutpoints with transcript boundaries/transition cues."""
    cutpoints: list[float] = [0.0, *visual_boundaries, duration_sec]

    # When no visual boundaries were detected (e.g., offline mode without .mp4),
    # align initial windows with transcript chunks or coarse fixed intervals.
    if not visual_boundaries:
        if len(transcript_chunks) >= 2:
            for chunk in transcript_chunks:
                cutpoints.append(chunk.start_sec)
                cutpoints.append(chunk.end_sec)
        else:
            cursor = fallback_window_sec
            while cursor < duration_sec - min_segment_sec:
                cutpoints.append(cursor)
                cursor += fallback_window_sec

    # Split overly long visual windows if speech indicates a mode transition inside them.
    sorted_pts = sorted({round(max(0.0, min(duration_sec, p)), 2) for p in cutpoints})
    refined: list[float] = [sorted_pts[0]]
    for idx in range(len(sorted_pts) - 1):
        seg_start = sorted_pts[idx]
        seg_end = sorted_pts[idx + 1]
        if (seg_end - seg_start) > max_window_sec:
            last_added = seg_start
            for chunk in transcript_chunks:
                if chunk.start_sec <= last_added + min_segment_sec:
                    continue
                if chunk.start_sec >= seg_end - min_segment_sec:
                    break
                lower = chunk.text.lower()
                if any(phrase in lower for phrase in _TRANSITION_PHRASES) or (
                    chunk.start_sec - last_added >= max_window_sec
                ):
                    refined.append(round(chunk.start_sec, 2))
                    last_added = chunk.start_sec
        refined.append(seg_end)

    # Deduplicate points closer than min_segment_sec (except 0.0 and duration_sec)
    final_pts: list[float] = [0.0]
    for pt in sorted(set(refined)):
        if pt <= 0.0 or pt >= duration_sec:
            continue
        if (pt - final_pts[-1]) >= min_segment_sec and (duration_sec - pt) >= (min_segment_sec * 0.5):
            final_pts.append(round(pt, 2))
    if duration_sec > final_pts[-1]:
        final_pts.append(round(duration_sec, 2))
    return final_pts


def segment_video_coarse(
    video_path: str | Path = "",
    user_query: str = "Identify practical coding demonstrations and hands-on walkthroughs.",
    focus: str = "practical_demos",
    video_id: str | None = None,
    duration_sec: float | None = None,
    sample_fps: float = 1.0,
    min_segment_sec: float = 20.0,
    max_window_sec: float = 180.0,
    min_confidence: float = 0.30,
    transcript_chunks: Sequence[Any] | None = None,
    ground_truth_events: Sequence[dict[str, Any]] | None = None,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    allow_mock_transcript: bool = True,
    save_output: bool = True,
) -> dict[str, Any]:
    """
    Execute Agent 1 (Temporal Grounding & Segmentation — Coarse Pass).

    1. Extracts lightweight visual change boundaries via OpenCV (if .mp4 exists).
    2. Loads/transcribes timestamped speech cues (supplied, cached, Whisper, or fallback).
    3. Fuses visual + speech cues into typed CandidateWindow objects and filters
       for segments matching `focus` (e.g. practical_demos).
    4. Persists the typed JSON handoff to results/agent1_segments_<video_id>.json.
    """
    t0 = time.perf_counter()
    resolved_focus = focus if focus in VALID_FOCUSES else "practical_demos"
    vp_str = str(video_path) if video_path else ""
    resolved_id = video_id or (Path(vp_str).stem if vp_str else "") or "video_sample"

    visual_boundaries, detected_dur, visual_scores = detect_visual_boundaries(
        vp_str,
        sample_fps=sample_fps,
        min_segment_sec=min_segment_sec,
        cache_dir=Path(results_dir) / "cache" / resolved_id,
    )
    resolved_duration = (
        detected_dur
        if detected_dur > 0
        else (float(duration_sec) if duration_sec and duration_sec > 0 else 480.0)
    )

    warnings: list[str] = []
    chunks, transcript_source = load_or_generate_transcript(
        video_id=resolved_id,
        video_path=vp_str,
        transcript_chunks=transcript_chunks,
        results_dir=results_dir,
        duration_sec=resolved_duration,
        ground_truth_events=ground_truth_events,
        allow_mock_transcript=allow_mock_transcript,
        warnings=warnings,
    )

    if transcript_chunks and not detected_dur and not duration_sec and chunks:
        resolved_duration = max(resolved_duration, chunks[-1].end_sec)

    cutpoints = _build_cutpoints(
        duration_sec=resolved_duration,
        visual_boundaries=visual_boundaries,
        transcript_chunks=chunks,
        min_segment_sec=min_segment_sec,
        max_window_sec=max_window_sec,
    )

    boundary_score_map = {round(ts, 2): score for ts, score in visual_scores}
    allowed_tags = _FOCUS_ALLOWED_TAGS.get(resolved_focus, _FOCUS_ALLOWED_TAGS["all"])

    all_windows: list[CandidateWindow] = []
    for idx in range(len(cutpoints) - 1):
        start_sec = cutpoints[idx]
        end_sec = cutpoints[idx + 1]
        if end_sec <= start_sec:
            continue

        tag, conf, vis_score, sp_score, excerpt = _score_and_tag_window(
            start_sec=start_sec,
            end_sec=end_sec,
            duration_sec=resolved_duration,
            transcript_chunks=chunks,
            visual_scores=visual_scores,
            boundary_score_map=boundary_score_map,
            user_query=user_query,
            focus=resolved_focus,
        )

        keep = (tag in allowed_tags or resolved_focus == "all") and conf >= min_confidence
        if tag == "general_segment" and conf >= max(min_confidence, 0.42):
            keep = True

        all_windows.append(
            CandidateWindow(
                window_id=f"win_{idx + 1:02d}",
                start_sec=start_sec,
                end_sec=end_sec,
                confidence=conf,
                brief_tag=tag,
                keep_for_fine_pass=keep,
                visual_cue_score=vis_score,
                speech_cue_score=sp_score,
                transcript_excerpt=excerpt,
            )
        )

    shortlisted = [w for w in all_windows if w.keep_for_fine_pass]
    # Safety fallback: never pass an empty shortlist to Agent 2 if windows exist.
    if not shortlisted and all_windows:
        top_ids = {
            w.window_id
            for w in sorted(all_windows, key=lambda x: x.confidence, reverse=True)[:3]
        }
        all_windows = [
            CandidateWindow(
                window_id=w.window_id,
                start_sec=w.start_sec,
                end_sec=w.end_sec,
                confidence=w.confidence,
                brief_tag=w.brief_tag,
                keep_for_fine_pass=(w.window_id in top_ids),
                visual_cue_score=w.visual_cue_score,
                speech_cue_score=w.speech_cue_score,
                transcript_excerpt=w.transcript_excerpt,
            )
            for w in all_windows
        ]
        shortlisted = [w for w in all_windows if w.keep_for_fine_pass]

    has_video_signal = bool(visual_scores)
    if has_video_signal and transcript_source != "none":
        method = f"cv2_boundary_fusion+{transcript_source}"
    elif has_video_signal:
        method = "cv2_boundary_only"
    else:
        method = f"transcript_coarse_fallback+{transcript_source}"

    result_obj = SegmentationResult(
        video_id=resolved_id,
        user_query=user_query,
        focus=resolved_focus,
        duration_sec=resolved_duration,
        method=method,
        inference_time_sec=time.perf_counter() - t0,
        visual_boundaries_sec=visual_boundaries,
        transcript_source=transcript_source,
        total_windows_detected=len(all_windows),
        shortlisted_windows=shortlisted,
        all_windows=all_windows,
        warnings=warnings,
    )
    payload = result_obj.to_dict()

    if save_output:
        out_path = Path(results_dir) / f"agent1_segments_{resolved_id}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload
