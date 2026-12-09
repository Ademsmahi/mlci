"""Unit tests for Phase 1 video manager and Qwen2.5-VL baseline modules."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from models.qwen_baseline import (
    _parse_model_json_output,
    evaluate_monolithic_video,
)
from utils.video_manager import (
    delete_video,
    fetch_youtube_metadata,
    format_timestamp,
    load_registry,
    mux_video_and_audio,
    register_local_video,
    save_uploaded_video,
)


class TestPhase1Workbench(unittest.TestCase):
    def test_seeded_registry_has_12_videos_across_tiers(self) -> None:
        videos = load_registry("data/videos_registry.json")
        self.assertGreaterEqual(len(videos), 12)
        tiers = {v["duration_tier"] for v in videos}
        self.assertEqual(tiers, {"Short", "Medium", "Long"})

    def test_register_upload_and_delete_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            reg_path = tmp_path / "registry.json"
            vid_dir = tmp_path / "videos"

            fake_upload = io.BytesIO(b"fake-mp4-bytes")
            fake_upload.name = "sample_tutorial.mp4"
            saved_mp4 = save_uploaded_video(fake_upload, videos_dir=vid_dir)
            self.assertTrue(saved_mp4.exists())

            entry = register_local_video(
                title="Sample Tutorial",
                duration_tier="Short",
                video_path=saved_mp4,
                duration_sec=360.0,
                ground_truth_events=[
                    {"start_sec": 0, "end_sec": 180, "summary": "Intro"}
                ],
                registry_path=reg_path,
            )
            self.assertEqual(entry["video_id"], "sample_tutorial")
            self.assertEqual(len(load_registry(reg_path)), 1)

            deleted = delete_video(
                entry["video_id"],
                delete_local_file=True,
                registry_path=reg_path,
                videos_dir=vid_dir,
            )
            self.assertTrue(deleted)
            self.assertFalse(saved_mp4.exists())
            self.assertEqual(len(load_registry(reg_path)), 0)

    def test_mock_baseline_contract_and_persistence(self) -> None:
        cached = evaluate_monolithic_video(
            video_path="data/videos/fcc_short_1.mp4",
            user_query="Summarize payment bugs",
            max_frames=64,
            video_id="fcc_short_1",
            force_mock=True,
            results_dir="results",
        )
        self.assertEqual(cached["video_id"], "fcc_short_1")
        self.assertEqual(cached["model_or_system"], "Qwen2.5-VL-7B-Monolithic")
        self.assertIn("inference_time_sec", cached)
        self.assertIn("peak_vram_gb", cached)
        self.assertGreaterEqual(len(cached["events"]), 1)
        for ev in cached["events"]:
            self.assertSetEqual(set(ev.keys()), {"start_sec", "end_sec", "summary"})

        with tempfile.TemporaryDirectory() as tmp:
            generated = evaluate_monolithic_video(
                video_path="data/videos/custom.mp4",
                user_query="Explain async event loops",
                max_frames=64,
                video_id="custom_async",
                force_mock=True,
                results_dir=tmp,
                duration_sec=600.0,
            )
            out_file = Path(tmp) / "baseline_custom_async.json"
            self.assertTrue(out_file.exists())
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["video_id"], generated["video_id"])
            self.assertEqual(len(loaded["events"]), 4)

    def test_parse_model_json_output_handles_fences(self) -> None:
        raw = '```json\n{"events": [{"start_sec": 0, "end_sec": 30, "summary": "Setup"}]}\n```'
        events = _parse_model_json_output(raw)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["summary"], "Setup")

    def test_youtube_metadata_graceful_fallback(self) -> None:
        res = fetch_youtube_metadata("")
        self.assertFalse(res["ok"])
        self.assertIn("error", res)

    def test_format_timestamp(self) -> None:
        self.assertEqual(format_timestamp(190.0), "03:10")
        self.assertEqual(format_timestamp(3665.0), "01:01:05")

    def test_mux_video_and_audio_creates_combined_mp4(self) -> None:
        import av
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            v_only = tmp_path / "v.mp4"
            a_only = tmp_path / "a.m4a"
            out_mp4 = tmp_path / "merged.mp4"

            writer = cv2.VideoWriter(
                str(v_only), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (64, 64)
            )
            for _ in range(4):
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()

            with av.open(str(a_only), mode="w") as ac:
                stream = ac.add_stream("aac", rate=16000)
                stream.layout = "mono"
                for _ in range(4):
                    samples = np.zeros((1, 1024), dtype=np.float32)
                    frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
                    frame.sample_rate = 16000
                    for pkt in stream.encode(frame):
                        ac.mux(pkt)
                for pkt in stream.encode(None):
                    ac.mux(pkt)

            merged = mux_video_and_audio(v_only, a_only, out_mp4)
            self.assertTrue(merged.exists())
            with av.open(str(merged), mode="r") as chk:
                types = {s.type for s in chk.streams}
            self.assertEqual(types, {"video", "audio"})


if __name__ == "__main__":
    unittest.main()

