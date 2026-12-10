"""Video library registry, local .mp4 registration, and YouTube metadata ingestion."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_TIERS = ("Short", "Medium", "Long")
DEFAULT_REGISTRY_PATH = Path("data/videos_registry.json")
DEFAULT_VIDEOS_DIR = Path("data/videos")


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS for display."""
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def infer_tier_from_duration(duration_sec: float | None) -> str:
    """Map video duration in seconds to Short (5-10m), Medium (15-25m), or Long (35-60m)."""
    if duration_sec is None or duration_sec <= 0:
        return "Short"
    if duration_sec < 750:
        return "Short"
    if duration_sec < 1800:
        return "Medium"
    return "Long"


def slugify_video_id(title: str, existing_ids: set[str]) -> str:
    """Generate a unique, filesystem-safe video_id from a title."""
    base = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:32] or "video"
    candidate = base
    idx = 1
    while candidate in existing_ids:
        candidate = f"{base}_{idx}"
        idx += 1
    return candidate


def normalize_events(raw_events: Any) -> list[dict[str, Any]]:
    """Validate and normalize ground-truth or predicted event lists."""
    if raw_events is None:
        return []
    if isinstance(raw_events, dict):
        raw_events = raw_events.get("events", [])
    if not isinstance(raw_events, list):
        raise ValueError("Ground-truth JSON must be a list of events or an object with an 'events' key.")

    normalized: list[dict[str, Any]] = []
    for item in raw_events:
        if not isinstance(item, dict):
            continue
        start = float(item.get("start_sec", 0.0))
        end = float(item.get("end_sec", start))
        summary = str(item.get("summary", "")).strip()
        if end < start:
            end = start
        if summary:
            normalized.append(
                {
                    "start_sec": round(start, 2),
                    "end_sec": round(end, 2),
                    "summary": summary,
                }
            )
    return normalized


def load_registry(registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> list[dict[str, Any]]:
    """Load all registered videos from the persistent JSON registry."""
    path = Path(registry_path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if isinstance(payload, dict):
        videos = payload.get("videos", [])
        return videos if isinstance(videos, list) else []
    if isinstance(payload, list):
        return payload
    return []


def save_registry(
    videos: list[dict[str, Any]],
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> None:
    """Persist the video list to the JSON registry."""
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1.0",
        "videos": videos,
    }
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def save_uploaded_video(
    uploaded_file: Any,
    videos_dir: str | Path = DEFAULT_VIDEOS_DIR,
    target_stem: str | None = None,
) -> Path:
    """Save an uploaded Streamlit file-like object to data/videos/ and return its path."""
    dest_dir = Path(videos_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    original_name = getattr(uploaded_file, "name", "uploaded_video.mp4")
    suffix = Path(original_name).suffix or ".mp4"
    stem = target_stem or Path(original_name).stem
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_") or "video"
    dest_path = dest_dir / f"{safe_stem}{suffix}"

    counter = 1
    while dest_path.exists():
        dest_path = dest_dir / f"{safe_stem}_{counter}{suffix}"
        counter += 1

    data = uploaded_file.getbuffer() if hasattr(uploaded_file, "getbuffer") else uploaded_file.read()
    with dest_path.open("wb") as fh:
        fh.write(data)
    return dest_path


def register_local_video(
    title: str,
    duration_tier: str,
    video_path: str | Path,
    duration_sec: float | None = None,
    ground_truth_events: Any = None,
    source_type: str = "local",
    youtube_url: str = "",
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Add a new local video entry to the registry and persist it."""
    if duration_tier not in VALID_TIERS:
        raise ValueError(f"duration_tier must be one of {VALID_TIERS}, got {duration_tier!r}")

    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Video title cannot be empty.")

    videos = load_registry(registry_path)
    existing_ids = {str(v.get("video_id", "")) for v in videos}
    video_id = slugify_video_id(clean_title, existing_ids)
    events = normalize_events(ground_truth_events)

    entry = {
        "video_id": video_id,
        "title": clean_title,
        "duration_tier": duration_tier,
        "duration_sec": float(duration_sec) if duration_sec else None,
        "video_path": str(Path(video_path).as_posix()) if video_path else "",
        "source_type": source_type,
        "youtube_url": youtube_url.strip(),
        "ground_truth_events": events,
        "added_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    videos.append(entry)
    save_registry(videos, registry_path)
    return entry


def fetch_youtube_metadata(url: str) -> dict[str, Any]:
    """Fetch YouTube video metadata and chapters via yt-dlp without downloading the video."""
    clean_url = url.strip()
    if not clean_url:
        return {"ok": False, "error": "Please enter a valid YouTube URL."}

    try:
        import yt_dlp
    except ImportError:
        return {
            "ok": False,
            "error": "yt-dlp is not installed. Run `pip install yt-dlp` or add the video via Local File / Path instead.",
        }

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": False,
        "socket_timeout": 15,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(clean_url, download=False)
    except Exception as exc:
        return {
            "ok": False,
            "error": (
                f"Could not fetch YouTube metadata ({type(exc).__name__}: {exc}). "
                "YouTube may have rate-limited or blocked the request; you can still register a local .mp4 file."
            ),
        }

    if not isinstance(info, dict):
        return {"ok": False, "error": "yt-dlp returned no metadata for this URL."}

    title = str(info.get("title") or "Untitled YouTube Video").strip()
    duration_sec = info.get("duration")
    duration_val = float(duration_sec) if duration_sec is not None else None
    chapters_raw = info.get("chapters") or []
    gt_events: list[dict[str, Any]] = []
    for ch in chapters_raw:
        if not isinstance(ch, dict):
            continue
        start = float(ch.get("start_time", 0.0))
        end = float(ch.get("end_time", start))
        summary = str(ch.get("title", "")).strip()
        if summary:
            gt_events.append(
                {
                    "start_sec": round(start, 2),
                    "end_sec": round(max(end, start), 2),
                    "summary": summary,
                }
            )

    return {
        "ok": True,
        "title": title,
        "duration_sec": duration_val,
        "duration_tier": infer_tier_from_duration(duration_val),
        "ground_truth_events": gt_events,
        "uploader": str(info.get("uploader") or ""),
        "webpage_url": str(info.get("webpage_url") or clean_url),
    }


def delete_video(
    video_id: str,
    delete_local_file: bool = False,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    videos_dir: str | Path = DEFAULT_VIDEOS_DIR,
) -> bool:
    """Delete a video from the registry (and optionally its uploaded file in data/videos/)."""
    videos = load_registry(registry_path)
    target = next((v for v in videos if v.get("video_id") == video_id), None)
    if target is None:
        return False

    remaining = [v for v in videos if v.get("video_id") != video_id]
    save_registry(remaining, registry_path)

    if delete_local_file and target.get("video_path"):
        file_path = Path(target["video_path"])
        try:
            resolved_videos_dir = Path(videos_dir).resolve()
            if file_path.exists() and file_path.resolve().parent == resolved_videos_dir:
                file_path.unlink()
        except OSError:
            pass

    return True


def update_video(
    video_id: str,
    title: str | None = None,
    duration_tier: str | None = None,
    duration_sec: float | None = None,
    video_path: str | Path | None = None,
    youtube_url: str | None = None,
    ground_truth_events: Any = None,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Update an existing video entry in the registry and persist it."""
    videos = load_registry(registry_path)
    target = next((v for v in videos if v.get("video_id") == video_id), None)
    if target is None:
        raise KeyError(f"Video '{video_id}' not found in registry.")

    if title is not None:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Video title cannot be empty.")
        target["title"] = clean_title

    if duration_tier is not None:
        if duration_tier not in VALID_TIERS:
            raise ValueError(f"duration_tier must be one of {VALID_TIERS}, got {duration_tier!r}")
        target["duration_tier"] = duration_tier

    if duration_sec is not None:
        target["duration_sec"] = float(duration_sec) if duration_sec > 0 else None

    if video_path is not None:
        vp_str = str(video_path).strip()
        target["video_path"] = str(Path(vp_str).as_posix()) if vp_str else ""

    if youtube_url is not None:
        target["youtube_url"] = youtube_url.strip()

    if ground_truth_events is not None:
        target["ground_truth_events"] = normalize_events(ground_truth_events)

    save_registry(videos, registry_path)
    return target


def mux_video_and_audio(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Remux separate video and audio streams into a single .mp4 using PyAV (no ffmpeg CLI needed)."""
    import av

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        av.open(str(video_path), mode="r") as vi,
        av.open(str(audio_path), mode="r") as ai,
        av.open(str(out_path), mode="w") as out,
    ):
        if not vi.streams.video:
            raise ValueError(f"No video stream found in {video_path}")
        if not ai.streams.audio:
            raise ValueError(f"No audio stream found in {audio_path}")

        v_in = vi.streams.video[0]
        a_in = ai.streams.audio[0]
        v_out = out.add_stream_from_template(v_in, opaque=True)
        a_out = out.add_stream_from_template(a_in, opaque=True)

        for packet in vi.demux(v_in):
            if packet.dts is None:
                continue
            packet.stream = v_out
            out.mux(packet)

        for packet in ai.demux(a_in):
            if packet.dts is None:
                continue
            packet.stream = a_out
            out.mux(packet)

    return out_path


def download_youtube_video(
    url: str,
    output_path: str | Path,
    max_height: int = 480,
) -> Path:
    """
    Download a YouTube video with both video and audio into `output_path` without requiring ffmpeg.

    Downloads the best <=`max_height` MP4 video stream and M4A audio stream separately via yt-dlp,
    then remuxes them cleanly with PyAV.
    """
    import yt_dlp

    clean_url = url.strip()
    if not clean_url:
        raise ValueError("YouTube URL cannot be empty.")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tmpl = str(tmp_dir / "media.f%(format_id)s.%(ext)s")

        ydl_opts: dict[str, Any] = {
            "quiet": False,
            "no_warnings": False,
            "noplaylist": True,
            "format": f"bv*[height<={int(max_height)}][ext=mp4],ba[ext=m4a]",
            "outtmpl": tmpl,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([clean_url])

        files = sorted(p for p in tmp_dir.iterdir() if p.is_file())
        if not files:
            raise RuntimeError("yt-dlp did not download any media files.")

        import av

        if len(files) == 1:
            shutil.move(str(files[0]), str(dest))
            return dest

        video_file: Path | None = None
        audio_file: Path | None = None
        for fpath in files:
            with av.open(str(fpath), mode="r") as chk:
                has_v = bool(chk.streams.video)
                has_a = bool(chk.streams.audio)
            if has_v and has_a:
                shutil.move(str(fpath), str(dest))
                return dest
            if has_v and video_file is None:
                video_file = fpath
            elif has_a and audio_file is None:
                audio_file = fpath

        if video_file is None or audio_file is None:
            raise RuntimeError(
                f"Expected video and audio streams from yt-dlp, found: {[f.name for f in files]}"
            )
        return mux_video_and_audio(video_file, audio_file, dest)


def _cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a YouTube video (video+audio) into a local .mp4 without ffmpeg."
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument(
        "-o",
        "--output",
        default="data/videos/downloaded_video.mp4",
        help="Destination .mp4 path",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=480,
        help="Maximum video resolution height (default: 480)",
    )
    args = parser.parse_args()
    out = download_youtube_video(args.url, args.output, max_height=args.max_height)
    print(f"Saved video+audio MP4 to: {out}")


if __name__ == "__main__":
    _cli_main()

