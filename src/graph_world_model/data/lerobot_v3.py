"""Direct episode access for LeRobot v3 parquet/video shards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def locate_episode_segment(dataset_root: Path, episode: int) -> dict:
    """Locate an episode's contiguous row range inside a LeRobot v3 shard."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    dataset_root = Path(dataset_root)
    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    for parquet_path in sorted((dataset_root / "data").glob("chunk-*/*.parquet")):
        table = pq.read_table(
            parquet_path, columns=["episode_index", "frame_index", "timestamp"]
        )
        indices = pc.indices_nonzero(pc.equal(table["episode_index"], episode)).to_pylist()
        if not indices:
            continue
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(f"episode {episode} is not contiguous in {parquet_path}")
        frame_indices = table["frame_index"].take(indices).to_pylist()
        if frame_indices != list(range(len(frame_indices))):
            raise ValueError(f"episode {episode} has non-contiguous frame indices")
        relative = parquet_path.relative_to(dataset_root / "data")
        return {
            "dataset_root": dataset_root,
            "chunk": relative.parent.name,
            "file": parquet_path.stem,
            "start_frame": indices[0],
            "frame_count": len(indices),
            "fps": float(info["fps"]),
            "parquet_path": parquet_path,
        }
    raise KeyError(f"episode {episode} was not found under {dataset_root}")


def episode_metadata(dataset_root: Path, episode: int) -> dict:
    """Return the authoritative per-modality shard mapping for an episode."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    for path in sorted(
        (Path(dataset_root) / "meta" / "episodes").glob("chunk-*/*.parquet")
    ):
        table = pq.read_table(path)
        indices = pc.indices_nonzero(pc.equal(table["episode_index"], episode)).to_pylist()
        if indices:
            if len(indices) != 1:
                raise ValueError(f"episode {episode} has duplicate metadata rows")
            return table.slice(indices[0], 1).to_pylist()[0]
    raise KeyError(f"episode {episode} has no metadata row under {dataset_root}")


def locate_video_segment(dataset_root: Path, camera: str, episode: int) -> dict:
    """Resolve a camera-specific video shard and timestamp range."""
    dataset_root = Path(dataset_root)
    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    row = episode_metadata(dataset_root, episode)
    prefix = f"videos/observation.images.{camera}"
    fps = float(info["fps"])
    start_time = float(row[f"{prefix}/from_timestamp"])
    return {
        "video_path": (
            dataset_root / "videos" / f"observation.images.{camera}"
            / f"chunk-{int(row[f'{prefix}/chunk_index']):03d}"
            / f"file-{int(row[f'{prefix}/file_index']):03d}.mp4"
        ),
        "start_frame": round(start_time * fps),
        "frame_count": int(row["length"]),
        "fps": fps,
    }


def read_video_episode(dataset_root: Path, camera: str, episode: int):
    """Decode one camera stream without extracting temporary episode MP4s."""
    import cv2

    segment = locate_video_segment(dataset_root, camera, episode)
    video_path = segment["video_path"]
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open {video_path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, segment["start_frame"])
    frames = []
    for _ in range(segment["frame_count"]):
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(
                f"video ended before episode {episode} was fully decoded: {video_path}"
            )
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames, segment["fps"]


def read_staged_video_episode(staging_root: Path, camera: str):
    """Decode an exact manifest range, with staged MP4 as portable fallback."""
    import cv2

    manifest = json.loads(
        (Path(staging_root) / "staging_manifest.json").read_text()
    )
    segment = manifest["cameras"][camera]
    source = Path(segment["video_path"])
    if source.exists():
        video_path = source
        start_frame = int(segment["start_frame"])
    else:
        video_path = Path(segment["output_path"])
        start_frame = 0
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open {video_path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(int(segment["frame_count"])):
        ok, bgr = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"staged segment ended early: {video_path}")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames, float(segment["fps"])


def read_episode_control(dataset_root: Path, episode: int) -> tuple[np.ndarray, np.ndarray]:
    """Read real-compatible controller actions and proprio from the same rows."""
    import pyarrow.parquet as pq

    segment = locate_episode_segment(dataset_root, episode)
    table = pq.read_table(
        segment["parquet_path"], columns=["episode_index", "action", "observation.state"]
    ).slice(segment["start_frame"], segment["frame_count"])
    episode_ids = table["episode_index"].to_pylist()
    if any(identifier != episode for identifier in episode_ids):
        raise ValueError("control rows do not match the requested episode")
    return (
        np.asarray(table["action"].to_pylist(), dtype=np.float32),
        np.asarray(table["observation.state"].to_pylist(), dtype=np.float32),
    )
