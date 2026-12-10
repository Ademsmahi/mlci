"""Typed JSON data contracts for the 3-agent video summarization pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

FocusType = Literal[
    "practical_demos",
    "concepts_and_theory",
    "troubleshooting",
    "all",
]

BriefTag = Literal[
    "practical_demo",
    "code_walkthrough",
    "slide_lecture",
    "intro_outro",
    "qa_or_recap",
    "general_segment",
]

VALID_FOCUSES: tuple[str, ...] = (
    "practical_demos",
    "concepts_and_theory",
    "troubleshooting",
    "all",
)

VALID_BRIEF_TAGS: tuple[str, ...] = (
    "practical_demo",
    "code_walkthrough",
    "slide_lecture",
    "intro_outro",
    "qa_or_recap",
    "general_segment",
)

StepType = Literal[
    "setup_or_config",
    "code_editing",
    "command_execution",
    "debugging",
    "verification",
    "demonstration",
    "explanation",
]

VALID_STEP_TYPES: tuple[str, ...] = (
    "setup_or_config",
    "code_editing",
    "command_execution",
    "debugging",
    "verification",
    "demonstration",
    "explanation",
)


@dataclass(frozen=True)
class TranscriptChunk:
    """Timestamped speech segment produced by ASR or supplied captions."""

    start_sec: float
    end_sec: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sec": round(float(self.start_sec), 2),
            "end_sec": round(max(float(self.end_sec), float(self.start_sec)), 2),
            "text": self.text.strip(),
        }


@dataclass(frozen=True)
class CandidateWindow:
    """
    Agent 1 -> Agent 2 typed handoff unit.

    Represents a coarse temporal window likely to match the user's focus.
    """

    window_id: str
    start_sec: float
    end_sec: float
    confidence: float
    brief_tag: str
    keep_for_fine_pass: bool = True
    visual_cue_score: float = 0.0
    speech_cue_score: float = 0.0
    transcript_excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        start = round(max(0.0, float(self.start_sec)), 2)
        end = round(max(start, float(self.end_sec)), 2)
        conf = round(min(1.0, max(0.0, float(self.confidence))), 3)
        tag = self.brief_tag if self.brief_tag in VALID_BRIEF_TAGS else "general_segment"
        return {
            "window_id": str(self.window_id),
            "start_sec": start,
            "end_sec": end,
            "confidence": conf,
            "brief_tag": tag,
            "keep_for_fine_pass": bool(self.keep_for_fine_pass),
            "visual_cue_score": round(min(1.0, max(0.0, float(self.visual_cue_score))), 3),
            "speech_cue_score": round(min(1.0, max(0.0, float(self.speech_cue_score))), 3),
            "transcript_excerpt": self.transcript_excerpt.strip(),
        }


@dataclass
class SegmentationResult:
    """Complete structured output from Agent 1 (Temporal Grounding & Segmentation)."""

    video_id: str
    user_query: str
    focus: str
    duration_sec: float
    method: str
    inference_time_sec: float
    visual_boundaries_sec: list[float] = field(default_factory=list)
    transcript_source: str = "none"
    total_windows_detected: int = 0
    shortlisted_windows: list[CandidateWindow] = field(default_factory=list)
    all_windows: list[CandidateWindow] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["inference_time_sec"] = round(float(self.inference_time_sec), 3)
        data["duration_sec"] = round(float(self.duration_sec), 2)
        data["visual_boundaries_sec"] = [round(float(t), 2) for t in self.visual_boundaries_sec]
        data["shortlisted_windows"] = [w.to_dict() for w in self.shortlisted_windows]
        data["all_windows"] = [w.to_dict() for w in self.all_windows]
        return data


@dataclass(frozen=True)
class FineEvent:
    """
    Agent 2 -> Agent 3 typed handoff unit.

    Captures a concrete practical step, actions, tools/code objects, and step type
    grounded inside one of Agent 1's shortlisted windows.
    """

    event_title: str
    start_sec: float
    end_sec: float
    actions: list[str] = field(default_factory=list)
    key_objects_or_code: list[str] = field(default_factory=list)
    step_type: str = "demonstration"
    event_id: str = ""
    source_window_id: str = ""
    confidence: float = 0.0
    frames_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        start = round(max(0.0, float(self.start_sec)), 2)
        end = round(max(start, float(self.end_sec)), 2)
        step = self.step_type if self.step_type in VALID_STEP_TYPES else "demonstration"
        clean_actions = [str(a).strip() for a in self.actions if str(a).strip()]
        clean_objects = [str(o).strip() for o in self.key_objects_or_code if str(o).strip()]
        return {
            "event_id": str(self.event_id),
            "source_window_id": str(self.source_window_id),
            "event_title": str(self.event_title).strip(),
            "start_sec": start,
            "end_sec": end,
            "actions": clean_actions,
            "key_objects_or_code": clean_objects,
            "step_type": step,
            "confidence": round(min(1.0, max(0.0, float(self.confidence))), 3),
            "frames_used": max(0, int(self.frames_used)),
        }


@dataclass
class FinePassResult:
    """Complete structured output from Agent 2 (Event & Action Recognition — Fine Pass)."""

    video_id: str
    user_query: str
    focus: str
    inference_mode: str
    inference_time_sec: float
    peak_vram_gb: float = 0.0
    windows_inspected: int = 0
    total_window_duration_sec: float = 0.0
    raw_frames_scanned: int = 0
    frames_inspected: int = 0
    max_pixels_per_frame: int = 336 * 336
    events: list[FineEvent] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["inference_time_sec"] = round(float(self.inference_time_sec), 3)
        data["peak_vram_gb"] = round(float(self.peak_vram_gb), 2)
        data["total_window_duration_sec"] = round(float(self.total_window_duration_sec), 2)
        data["events"] = [e.to_dict() for e in self.events]
        return data
