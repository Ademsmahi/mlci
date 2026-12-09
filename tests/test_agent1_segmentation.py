"""Unit tests for Agent 1 (Temporal Grounding & Segmentation — Coarse Pass)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from agents.segmentation_agent import (
    _decode_audio_with_pyav,
    detect_visual_boundaries,
    segment_video_coarse,
)


def _write_synthetic_multiscene_mp4(
    dest: Path,
    fps: float = 2.0,
    width: int = 160,
    height: int = 90,
) -> None:
    """Create a 75s synthetic MP4 with three distinct visual scenes at 0-25s, 25-50s, 50-75s."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dest), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open mp4v stream.")

    try:
        frames_per_scene = int(25 * fps)
        # Scene 1 (0-25s): blue-ish slide background
        scene1 = np.full((height, width, 3), (180, 60, 30), dtype=np.uint8)
        for _ in range(frames_per_scene):
            writer.write(scene1)

        # Scene 2 (25-50s): dark IDE/terminal background with bright green/white text bars
        scene2 = np.full((height, width, 3), (20, 30, 20), dtype=np.uint8)
        cv2.rectangle(scene2, (10, 15), (140, 28), (60, 220, 80), -1)
        cv2.rectangle(scene2, (10, 40), (120, 52), (220, 220, 220), -1)
        for _ in range(frames_per_scene):
            writer.write(scene2)

        # Scene 3 (50-75s): warm orange/red summary slide
        scene3 = np.full((height, width, 3), (30, 90, 220), dtype=np.uint8)
        for _ in range(frames_per_scene):
            writer.write(scene3)
    finally:
        writer.release()


class TestAgent1Segmentation(unittest.TestCase):
    def test_detect_visual_boundaries_on_synthetic_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4_path = Path(tmp) / "synthetic_demo.mp4"
            _write_synthetic_multiscene_mp4(mp4_path)

            boundaries, duration_sec, scores = detect_visual_boundaries(
                mp4_path,
                sample_fps=1.0,
                min_segment_sec=15.0,
            )
            self.assertGreaterEqual(duration_sec, 70.0)
            self.assertGreater(len(scores), 10)
            self.assertEqual(len(boundaries), 2)
            self.assertAlmostEqual(boundaries[0], 25.0, delta=3.0)
            self.assertAlmostEqual(boundaries[1], 50.0, delta=3.0)

    def test_visual_speech_fusion_and_focus_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4_path = tmp_path / "fused_demo.mp4"
            _write_synthetic_multiscene_mp4(mp4_path)

            transcript = [
                {
                    "start_sec": 0.0,
                    "end_sec": 24.0,
                    "text": "Welcome! In this course we introduce the slide theory and prerequisites.",
                },
                {
                    "start_sec": 25.0,
                    "end_sec": 49.0,
                    "text": "Now let's open the terminal and run a live demo of Docker commands.",
                },
                {
                    "start_sec": 50.0,
                    "end_sec": 75.0,
                    "text": "In summary, here are the key takeaways and recap.",
                },
            ]

            result = segment_video_coarse(
                video_path=mp4_path,
                user_query="Find practical Docker terminal demos",
                focus="practical_demos",
                video_id="fused_test",
                min_segment_sec=15.0,
                transcript_chunks=transcript,
                results_dir=tmp_path,
            )

            self.assertEqual(result["video_id"], "fused_test")
            self.assertEqual(result["focus"], "practical_demos")
            self.assertEqual(result["transcript_source"], "provided")
            self.assertEqual(result["total_windows_detected"], 3)

            shortlisted = result["shortlisted_windows"]
            self.assertEqual(len(shortlisted), 1)
            self.assertEqual(shortlisted[0]["brief_tag"], "practical_demo")
            self.assertAlmostEqual(shortlisted[0]["start_sec"], 25.0, delta=3.0)
            self.assertAlmostEqual(shortlisted[0]["end_sec"], 50.0, delta=3.0)
            self.assertGreaterEqual(shortlisted[0]["confidence"], 0.30)

            expected_keys = {
                "window_id",
                "start_sec",
                "end_sec",
                "confidence",
                "brief_tag",
                "keep_for_fine_pass",
                "visual_cue_score",
                "speech_cue_score",
                "transcript_excerpt",
            }
            for win in result["all_windows"]:
                self.assertSetEqual(set(win.keys()), expected_keys)

            out_file = tmp_path / "agent1_segments_fused_test.json"
            self.assertTrue(out_file.exists())
            persisted = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(persisted["shortlisted_windows"][0]["brief_tag"], "practical_demo")

    def test_speech_transition_splits_long_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            transcript = [
                {
                    "start_sec": 0.0,
                    "end_sec": 110.0,
                    "text": "Conceptually, here is the architecture diagram and definition.",
                },
                {
                    "start_sec": 110.0,
                    "end_sec": 240.0,
                    "text": "Now let's test this in the terminal and inspect the console output.",
                },
            ]
            result = segment_video_coarse(
                video_path="",
                user_query="Find terminal testing demo",
                focus="practical_demos",
                video_id="split_test",
                duration_sec=240.0,
                min_segment_sec=20.0,
                max_window_sec=180.0,
                transcript_chunks=transcript,
                results_dir=tmp,
            )
            self.assertGreaterEqual(result["total_windows_detected"], 2)
            tags = [w["brief_tag"] for w in result["shortlisted_windows"]]
            self.assertIn("practical_demo", tags)

    def test_offline_fallback_without_mp4_keeps_nonempty_shortlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gt = [
                {"start_sec": 0.0, "end_sec": 180.0, "summary": "Architecture overview."},
                {"start_sec": 180.0, "end_sec": 420.0, "summary": "Live coding walkthrough."},
            ]
            result = segment_video_coarse(
                video_path="data/videos/missing_file.mp4",
                user_query="Summarize coding steps",
                focus="practical_demos",
                video_id="offline_stub",
                duration_sec=420.0,
                ground_truth_events=gt,
                results_dir=tmp,
            )
            self.assertGreaterEqual(len(result["shortlisted_windows"]), 1)
            self.assertIn("offline_metadata_stub", result["method"])

    def test_fcc_short_1_keeps_coding_fix_and_filters_theory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gt = [
                {
                    "start_sec": 0.0,
                    "end_sec": 185.0,
                    "summary": "Historical overview of floating-point rounding bugs in early payment systems.",
                },
                {
                    "start_sec": 185.0,
                    "end_sec": 340.0,
                    "summary": "IEEE 754 binary representation walkthrough and why 0.1 + 0.2 != 0.3.",
                },
                {
                    "start_sec": 340.0,
                    "end_sec": 480.0,
                    "summary": "Fixing financial calculations using integer cents and Python Decimal.",
                },
            ]
            result = segment_video_coarse(
                video_path="",
                user_query="Segment this FreeCodeCamp tutorial into chronological events and summarize each section clearly.",
                focus="practical_demos",
                video_id="fcc_short_1_reg",
                duration_sec=480.0,
                ground_truth_events=gt,
                results_dir=tmp,
            )
            shortlisted = result["shortlisted_windows"]
            self.assertEqual(len(shortlisted), 1)
            self.assertEqual(shortlisted[0]["window_id"], "win_03")
            self.assertEqual(shortlisted[0]["brief_tag"], "code_walkthrough")
            self.assertGreaterEqual(shortlisted[0]["confidence"], 0.60)
            self.assertEqual(result["all_windows"][0]["brief_tag"], "slide_lecture")
            self.assertEqual(result["all_windows"][1]["brief_tag"], "slide_lecture")

    def test_real_mp4_without_asr_uses_visual_only_not_fake_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4_path = tmp_path / "real_visual_only.mp4"
            _write_synthetic_multiscene_mp4(mp4_path)

            result = segment_video_coarse(
                video_path=mp4_path,
                user_query="Find practical coding demos",
                focus="practical_demos",
                video_id="real_no_asr",
                min_segment_sec=15.0,
                results_dir=tmp_path,
            )
            self.assertEqual(result["method"], "cv2_boundary_only")
            self.assertEqual(result["transcript_source"], "none")
            self.assertEqual(len(result["visual_boundaries_sec"]), 2)
            self.assertGreaterEqual(len(result["shortlisted_windows"]), 1)
            for win in result["all_windows"]:
                self.assertEqual(win["transcript_excerpt"], "")

    def test_decode_audio_with_pyav_handles_audio_and_video_only(self) -> None:
        import av

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video_only = tmp_path / "video_only.mp4"
            _write_synthetic_multiscene_mp4(video_only)

            audio, warn = _decode_audio_with_pyav(video_only)
            self.assertIsNone(audio)
            self.assertIsNotNone(warn)
            self.assertIn("no audio stream", warn)

            # Create a tiny valid MP4 with an AAC audio stream and verify decoding
            with_audio = tmp_path / "with_audio.mp4"
            with av.open(str(with_audio), mode="w") as container:
                stream = container.add_stream("aac", rate=16000)
                stream.layout = "mono"
                for _ in range(10):
                    samples = np.zeros((1, 1024), dtype=np.float32)
                    frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
                    frame.sample_rate = 16000
                    for pkt in stream.encode(frame):
                        container.mux(pkt)
                for pkt in stream.encode(None):
                    container.mux(pkt)

            decoded, warn2 = _decode_audio_with_pyav(with_audio)
            self.assertIsNone(warn2)
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.dtype, np.float32)
            self.assertGreater(decoded.size, 0)


if __name__ == "__main__":
    unittest.main()
