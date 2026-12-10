"""Unit tests for Agent 2 (Event & Action Recognition — Fine Pass)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from agents.event_recognition_agent import (
    recognize_fine_events,
    sample_window_keyframes,
)
from agents.schemas import VALID_STEP_TYPES
from agents.segmentation_agent import segment_video_coarse


def _write_static_then_changing_mp4(dest: Path, fps: float = 2.0) -> None:
    """Create a 30s MP4: 0-15s static dark frame, 15-30s shifting bright UI blocks."""
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open mp4v stream.")
    try:
        static_frame = np.full((180, 320, 3), (30, 30, 30), dtype=np.uint8)
        for _ in range(int(15 * fps)):
            writer.write(static_frame)

        for idx in range(int(15 * fps)):
            frame = np.full((180, 320, 3), (30, 30, 30), dtype=np.uint8)
            x = 20 + (idx * 8) % 200
            cv2.rectangle(frame, (x, 40), (x + 80, 120), (40, 220, 100), -1)
            writer.write(frame)
    finally:
        writer.release()


class TestAgent2Recognition(unittest.TestCase):
    def test_sample_window_keyframes_dedups_static_and_respects_pixel_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "static_change.mp4"
            _write_static_then_changing_mp4(mp4, fps=2.0)

            keyframes, raw_scanned, peaks, eff_s, eff_e = sample_window_keyframes(
                video_path=mp4,
                window_start=4.0,
                window_end=26.0,
                video_duration=30.0,
                pad_sec=4.0,
                fine_fps=2.0,
                max_frames_per_window=24,
                max_pixels=160 * 90,
            )
            self.assertEqual(eff_s, 0.0)
            self.assertEqual(eff_e, 30.0)
            self.assertGreater(raw_scanned, len(keyframes))
            self.assertGreaterEqual(len(keyframes), 4)
            self.assertTrue(any(13.0 <= p <= 18.0 for p in peaks))
            for _, img in keyframes:
                w, h = img.size
                self.assertLessEqual(w * h, 160 * 90 + 200)

    def test_recognize_fine_events_inspects_shortlist_only_and_emits_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4 = tmp_path / "demo.mp4"
            _write_static_then_changing_mp4(mp4, fps=2.0)

            transcript = [
                {"start_sec": 0.0, "end_sec": 12.0, "text": "Welcome! Overview of container concepts and theory."},
                {"start_sec": 12.0, "end_sec": 21.0, "text": "Create a Dockerfile from an Ubuntu base image and set CMD."},
                {"start_sec": 21.0, "end_sec": 30.0, "text": "And now run docker build and docker run in the terminal to verify output."},
            ]

            a1 = {
                "video_id": "demo_vid",
                "user_query": "Find Dockerfile and terminal commands",
                "focus": "practical_demos",
                "duration_sec": 30.0,
                "shortlisted_windows": [
                    {
                        "window_id": "win_02",
                        "start_sec": 12.0,
                        "end_sec": 30.0,
                        "confidence": 0.85,
                        "brief_tag": "practical_demo",
                        "keep_for_fine_pass": True,
                    }
                ],
                "all_windows": [],
            }

            a2 = recognize_fine_events(
                agent1_result=a1,
                video_path=mp4,
                video_id="demo_vid",
                fine_fps=2.0,
                pad_sec=2.0,
                force_cpu_mode=True,
                transcript_chunks=transcript,
                results_dir=tmp_path,
            )

            self.assertEqual(a2["video_id"], "demo_vid")
            self.assertEqual(a2["windows_inspected"], 1)
            self.assertGreater(a2["raw_frames_scanned"], 0)
            self.assertGreater(a2["frames_inspected"], 0)
            self.assertGreaterEqual(len(a2["events"]), 2)

            required_keys = {
                "event_id",
                "source_window_id",
                "event_title",
                "start_sec",
                "end_sec",
                "actions",
                "key_objects_or_code",
                "step_type",
                "confidence",
                "frames_used",
            }
            all_objects: list[str] = []
            for ev in a2["events"]:
                self.assertSetEqual(set(ev.keys()), required_keys)
                self.assertIn(ev["step_type"], VALID_STEP_TYPES)
                self.assertGreater(ev["end_sec"], ev["start_sec"])
                self.assertIsInstance(ev["actions"], list)
                all_objects.extend(ev["key_objects_or_code"])

            self.assertIn("Dockerfile", all_objects)
            self.assertIn("docker build", all_objects)
            self.assertTrue((tmp_path / "agent2_events_demo_vid.json").exists())

    def test_recognize_fine_events_loads_agent1_json_and_errors_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                recognize_fine_events(video_id="missing_vid", results_dir=tmp)

            gt = [
                {"start_sec": 0.0, "end_sec": 120.0, "summary": "Architecture overview."},
                {"start_sec": 120.0, "end_sec": 300.0, "summary": "Write Python Decimal fix and test in terminal."},
            ]
            segment_video_coarse(
                video_path="",
                user_query="Find practical coding fixes",
                focus="practical_demos",
                video_id="auto_load_vid",
                duration_sec=300.0,
                ground_truth_events=gt,
                results_dir=tmp,
            )
            a2 = recognize_fine_events(
                video_id="auto_load_vid",
                ground_truth_events=gt,
                results_dir=tmp,
            )
            self.assertEqual(a2["windows_inspected"], 1)
            self.assertGreaterEqual(len(a2["events"]), 1)
            persisted = json.loads((Path(tmp) / "agent2_events_auto_load_vid.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["video_id"], "auto_load_vid")

    def test_visual_only_fine_pass_uses_change_peaks_without_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "vis_only.mp4"
            _write_static_then_changing_mp4(mp4, fps=2.0)

            a1 = {
                "video_id": "vis_only",
                "user_query": "Find changes",
                "focus": "practical_demos",
                "duration_sec": 30.0,
                "shortlisted_windows": [
                    {
                        "window_id": "win_01",
                        "start_sec": 5.0,
                        "end_sec": 28.0,
                        "confidence": 0.7,
                        "brief_tag": "practical_demo",
                        "keep_for_fine_pass": True,
                    }
                ],
            }
            a2 = recognize_fine_events(
                agent1_result=a1,
                video_path=mp4,
                video_id="vis_only",
                pad_sec=2.0,
                force_cpu_mode=True,
                results_dir=tmp,
            )
            self.assertGreaterEqual(len(a2["events"]), 2)
            self.assertIn("cpu_visual_asr_fine_pass", a2["inference_mode"])


if __name__ == "__main__":
    unittest.main()
