"""Unit tests for Agent 3 (Synthesis & Verification) and end-to-end 3-agent pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from agents.synthesis_agent import run_3agent_pipeline, synthesize_and_verify
from models.model_manager import missing_identifiers, parse_json_salvage


def _write_sharp_cut_mp4(dest: Path, cut_sec: float = 15.0, total_sec: float = 30.0, fps: float = 4.0) -> None:
    """Create an MP4 with a sharp visual cut at `cut_sec` for boundary refinement tests."""
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open mp4v stream.")
    try:
        scene_a = np.full((90, 160, 3), (20, 20, 20), dtype=np.uint8)
        scene_b = np.full((90, 160, 3), (220, 220, 220), dtype=np.uint8)
        cut_frame = int(cut_sec * fps)
        total_frames = int(total_sec * fps)
        for idx in range(total_frames):
            writer.write(scene_a if idx < cut_frame else scene_b)
    finally:
        writer.release()


class TestAgent3Synthesis(unittest.TestCase):
    def test_deduplication_outro_filtering_and_chronological_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a1 = {
                "video_id": "docker_test",
                "duration_sec": 126.0,
                "shortlisted_windows": [
                    {"window_id": "win_02", "start_sec": 58.0, "end_sec": 93.0},
                    {"window_id": "win_03", "start_sec": 93.0, "end_sec": 115.0},
                ],
            }
            a2 = {
                "video_id": "docker_test",
                "user_query": "Find Dockerfile and docker CLI commands",
                "focus": "practical_demos",
                "inference_time_sec": 2.5,
                "frames_inspected": 24,
                "events": [
                    {
                        "event_id": "ev_03",
                        "source_window_id": "win_03",
                        "event_title": "Run container with docker run",
                        "start_sec": 98.7,
                        "end_sec": 109.4,
                        "actions": ["Run container using docker run"],
                        "key_objects_or_code": ["docker run"],
                        "step_type": "command_execution",
                        "confidence": 0.65,
                    },
                    {
                        "event_id": "ev_01",
                        "source_window_id": "win_02",
                        "event_title": "Command Execution: Dockerfile, docker build, CMD",
                        "start_sec": 87.3,
                        "end_sec": 97.1,
                        "actions": ["Set CMD", "Run docker build"],
                        "key_objects_or_code": ["Dockerfile", "docker build"],
                        "step_type": "command_execution",
                        "confidence": 0.72,
                    },
                    {
                        "event_id": "ev_02",
                        "source_window_id": "win_03",
                        "event_title": "Command Execution: Dockerfile, docker build, CMD",
                        "start_sec": 89.1,
                        "end_sec": 98.7,
                        "actions": ["Run docker build", "Build image layers"],
                        "key_objects_or_code": ["Dockerfile", "docker build"],
                        "step_type": "command_execution",
                        "confidence": 0.50,
                    },
                    {
                        "event_id": "ev_04",
                        "source_window_id": "win_03",
                        "event_title": "This has been Docker in 100 seconds",
                        "start_sec": 109.4,
                        "end_sec": 119.1,
                        "actions": ["Like and subscribe. Thanks for watching."],
                        "key_objects_or_code": [],
                        "step_type": "demonstration",
                        "confidence": 0.45,
                    },
                ],
            }

            a3 = synthesize_and_verify(
                agent2_result=a2,
                agent1_result=a1,
                video_id="docker_test",
                detail_level="step_by_step",
                output_format="markdown",
                force_cpu_mode=True,
                results_dir=tmp,
            )

            rep = a3["grounding_report"]
            self.assertEqual(rep["non_matching_filtered"], 1)
            self.assertEqual(rep["duplicates_merged"], 1)
            self.assertEqual(rep["verified_events_count"], 2)
            self.assertTrue(rep["chronological_order_valid"])
            self.assertTrue(rep["all_timestamps_grounded"])

            ve = a3["verified_events"]
            self.assertEqual(ve[0]["source_window_ids"], ["win_02", "win_03"])
            self.assertLessEqual(ve[0]["end_sec"], ve[1]["start_sec"])
            self.assertEqual(len(a3["events"]), 2)
            self.assertSetEqual(set(a3["events"][0].keys()), {"start_sec", "end_sec", "summary"})
            self.assertTrue((Path(tmp) / "agent3_summary_docker_test.json").exists())

    def test_boundary_refinement_snaps_to_visual_cut(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "sharp_cut.mp4"
            _write_sharp_cut_mp4(mp4, cut_sec=15.0, total_sec=30.0, fps=4.0)

            a1 = {
                "video_id": "cut_vid",
                "duration_sec": 30.0,
                "shortlisted_windows": [
                    {"window_id": "win_01", "start_sec": 10.0, "end_sec": 28.0}
                ],
            }
            a2 = {
                "video_id": "cut_vid",
                "user_query": "Find practical demo",
                "focus": "practical_demos",
                "frames_inspected": 10,
                "events": [
                    {
                        "event_id": "ev_01",
                        "source_window_id": "win_01",
                        "event_title": "Launch terminal demo",
                        "start_sec": 13.2,
                        "end_sec": 26.0,
                        "actions": ["Open terminal and run command"],
                        "key_objects_or_code": ["Terminal"],
                        "step_type": "command_execution",
                        "confidence": 0.8,
                    }
                ],
            }

            a3 = synthesize_and_verify(
                agent2_result=a2,
                agent1_result=a1,
                video_path=mp4,
                video_id="cut_vid",
                refine_boundaries=True,
                force_cpu_mode=True,
                results_dir=tmp,
            )
            self.assertGreater(a3["boundary_frames_inspected"], 0)
            self.assertEqual(a3["grounding_report"]["boundaries_refined"], 1)
            refined_start = a3["verified_events"][0]["start_sec"]
            self.assertAlmostEqual(refined_start, 15.0, delta=0.75)

    def test_detail_level_concise_vs_step_by_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a2 = {
                "video_id": "fmt_vid",
                "user_query": "Summarize steps",
                "focus": "practical_demos",
                "events": [
                    {
                        "event_id": "ev_01",
                        "source_window_id": "win_01",
                        "event_title": "Build Docker image",
                        "start_sec": 10.0,
                        "end_sec": 25.0,
                        "actions": ["Create Dockerfile", "Run docker build"],
                        "key_objects_or_code": ["Dockerfile", "docker build"],
                        "step_type": "command_execution",
                        "confidence": 0.85,
                    }
                ],
            }
            concise = synthesize_and_verify(
                agent2_result=a2,
                video_id="fmt_vid",
                detail_level="concise",
                force_cpu_mode=True,
                results_dir=tmp,
                save_output=False,
            )
            detailed = synthesize_and_verify(
                agent2_result=a2,
                video_id="fmt_vid",
                detail_level="step_by_step",
                force_cpu_mode=True,
                results_dir=tmp,
                save_output=False,
            )
            self.assertIn("## step_01: Build Docker image", concise["markdown_summary"])
            self.assertIn("**Actions:**", detailed["markdown_summary"])
            self.assertNotIn("**Actions:**", concise["markdown_summary"])

    def test_run_3agent_pipeline_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4 = tmp_path / "full_pipe.mp4"
            _write_sharp_cut_mp4(mp4, cut_sec=20.0, total_sec=45.0, fps=2.0)

            transcript = [
                {"start_sec": 0.0, "end_sec": 19.0, "text": "Welcome! Overview and theory diagram."},
                {"start_sec": 20.0, "end_sec": 35.0, "text": "Create a Dockerfile from Ubuntu and run docker build in terminal."},
                {"start_sec": 35.0, "end_sec": 45.0, "text": "Thanks for watching, like and subscribe!"},
            ]

            out = run_3agent_pipeline(
                video_path=mp4,
                user_query="Find Dockerfile and docker build demo",
                focus="practical_demos",
                detail_level="step_by_step",
                video_id="pipe_e2e",
                min_segment_sec=12.0,
                force_cpu_mode=True,
                transcript_chunks=transcript,
                results_dir=tmp_path,
            )
            self.assertIn("agent1", out)
            self.assertIn("agent2", out)
            self.assertIn("agent3", out)
            self.assertTrue((tmp_path / "agent1_segments_pipe_e2e.json").exists())
            self.assertTrue((tmp_path / "agent2_events_pipe_e2e.json").exists())
            self.assertTrue((tmp_path / "agent3_summary_pipe_e2e.json").exists())
            persisted = json.loads((tmp_path / "agent3_summary_pipe_e2e.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["model_or_system"], "3-Agent-Pipeline")
            self.assertGreaterEqual(len(persisted["events"]), 1)

    def test_truncated_json_salvage_and_missing_identifiers(self) -> None:
        truncated = (
            '```json\n{"events": [{"event_title": "Step 1", "start_sec": 10, "end_sec": 20}, '
            '{"event_title": "Step 2", "start_sec": 20, "end_sec": 30'
        )
        salvaged = parse_json_salvage(truncated)
        self.assertIsInstance(salvaged, list)
        self.assertGreaterEqual(len(salvaged), 1)
        self.assertEqual(salvaged[0]["event_title"], "Step 1")

        unheard = missing_identifiers(
            "Deployed Kubernetes Pod v2.1 using Docker Compose",
            "We deployed with Docker Compose in the terminal.",
        )
        self.assertIn("Kubernetes", unheard)
        self.assertIn("v2.1", unheard)
        self.assertNotIn("Docker", unheard)


if __name__ == "__main__":
    unittest.main()
