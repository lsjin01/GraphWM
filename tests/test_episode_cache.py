import numpy as np

from graph_world_model.perception.episode_cache import deduplicate_detections, track_box


def test_deduplicate_exact_detector_repetitions():
    item = {"camera": "cam", "label": "cup", "bbox": [0.1, 0.2, 0.3, 0.4]}
    assert len(deduplicate_detections([item, item])) == 1


def test_bidirectional_tracking_covers_all_frames():
    frames = []
    for x in (10, 12, 14, 16, 18):
        frame = np.zeros((48, 64), dtype=np.uint8)
        frame[20:30, x : x + 10] = np.indices((10, 10)).sum(axis=0) % 2 * 255
        frames.append(frame)
    states = track_box(frames, 2, [14 / 64, 20 / 48, 24 / 64, 30 / 48])
    assert len(states) == 5
    assert all(state is not None for state in states)
    assert states[2]["confidence"] == 1.0
