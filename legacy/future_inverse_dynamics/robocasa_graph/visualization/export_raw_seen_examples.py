"""Export unannotated RoboCasa episodes for direct visual inspection."""

from pathlib import Path
from fractions import Fraction

import av
import pandas as pd


WORKSPACE = Path("/data1/miplab/sjLee")
ATOMIC = WORKSPACE / "robocasa365/target-atomic"
OUTPUT = WORKSPACE / (
    "future_inverse_dynamics/robocasa_graph/artifacts/visualizations/"
    "seen_split_comparison"
)


def export_atomic_episode(episode: int = 1520) -> Path:
    metadata = pd.read_parquet(
        ATOMIC / "meta/episodes/chunk-000/file-000.parquet"
    ).set_index("episode_index").loc[episode]
    key = "videos/observation.images.robot0_agentview_right"
    source = ATOMIC / (
        f"videos/observation.images.robot0_agentview_right/"
        f"chunk-{int(metadata[key + '/chunk_index']):03d}/"
        f"file-{int(metadata[key + '/file_index']):03d}.mp4"
    )
    start = float(metadata[key + "/from_timestamp"])
    end = float(metadata[key + "/to_timestamp"])
    destination = OUTPUT / f"atomic_seen_CoffeeSetupMug_ep{episode:06d}_raw.mp4"
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with av.open(str(source)) as input_container, av.open(str(destination), "w") as output_container:
        input_stream = input_container.streams.video[0]
        output_stream = output_container.add_stream("libx264", rate=20)
        output_stream.width = input_stream.width
        output_stream.height = input_stream.height
        output_stream.pix_fmt = "yuv420p"
        output_stream.time_base = Fraction(1, 20)
        output_stream.options = {"crf": "18", "preset": "medium"}
        output_index = 0
        for frame in input_container.decode(input_stream):
            timestamp = float(frame.pts * input_stream.time_base)
            if timestamp < start:
                continue
            if timestamp >= end:
                break
            frame.pts = output_index
            frame.time_base = Fraction(1, 20)
            output_index += 1
            for packet in output_stream.encode(frame):
                output_container.mux(packet)
        for packet in output_stream.encode():
            output_container.mux(packet)
    return destination


if __name__ == "__main__":
    print(export_atomic_episode())
