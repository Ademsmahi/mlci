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
