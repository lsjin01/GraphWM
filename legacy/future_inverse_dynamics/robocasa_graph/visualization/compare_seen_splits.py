"""Visualize a matched atomic-seen / composite-seen RoboCasa example.

The comparison deliberately uses CoffeeSetupMug and PrepareCoffee so that the
atomic behavior is literally embedded in the composite behavior.  Run with:

    python -m robocasa_graph.visualization.compare_seen_splits
"""

from __future__ import annotations

import json
from pathlib import Path

import av
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


WORKSPACE = Path("/data1/miplab/sjLee")
PROJECT = WORKSPACE / "future_inverse_dynamics"
ATOMIC = WORKSPACE / "robocasa365/target-atomic"
COMPOSITE = WORKSPACE / (
    "robocasa365/raw_datasets/v1.0/target/composite/PrepareCoffee/"
    "20250812/lerobot"
)
OUTPUT = PROJECT / "robocasa_graph/artifacts/visualizations/seen_split_comparison"


def _frames_between(path: Path, start_s: float, end_s: float, fractions: list[float]):
    wanted = [start_s + f * (end_s - start_s) for f in fractions]
    result = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            timestamp = float(frame.pts * stream.time_base)
            while len(result) < len(wanted) and timestamp >= wanted[len(result)]:
                result.append(frame.to_ndarray(format="rgb24"))
            if len(result) == len(wanted):
                break
    if len(result) != len(wanted):
        raise RuntimeError(f"Could not decode requested frames from {path}")
    return result


def load_atomic(episode: int = 1520):
    meta_file = ATOMIC / "meta/episodes/chunk-000/file-000.parquet"
    row = pd.read_parquet(meta_file).set_index("episode_index").loc[episode]
    key = "videos/observation.images.robot0_agentview_right"
    video = ATOMIC / (
        f"videos/observation.images.robot0_agentview_right/"
        f"chunk-{int(row[key + '/chunk_index']):03d}/"
        f"file-{int(row[key + '/file_index']):03d}.mp4"
    )
    start, end = float(row[key + "/from_timestamp"]), float(row[key + "/to_timestamp"])
    return row, _frames_between(video, start, end, [0.03, 0.52, 0.97])


def load_composite(episode: int = 0):
    video = COMPOSITE / (
        "videos/chunk-000/observation.images.robot0_agentview_right/"
        f"episode_{episode:06d}.mp4"
    )
    graph_file = PROJECT / f"robocasa_graph/artifacts/metrics/ep{episode:06d}_graphs.json"
    graph = json.loads(graph_file.read_text())
    duration = len(graph["base_traj"]) / 20.0
    return graph, _frames_between(video, 0.0, duration, [0.03, 0.29, 0.66, 0.96])


def _strip(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _graph(ax, nodes, edges, colors, title):
    ax.set_xlim(-0.1, len(nodes) - 0.9)
    ax.set_ylim(-0.55, 0.7)
    _strip(ax)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    for source, target in edges:
        ax.add_patch(FancyArrowPatch((source + 0.28, 0), (target - 0.28, 0),
                                     arrowstyle="-|>", mutation_scale=14,
                                     linewidth=1.7, color="#64748b"))
    for i, (label, sublabel) in enumerate(nodes):
        box = FancyBboxPatch((i - 0.28, -0.22), 0.56, 0.44,
                             boxstyle="round,pad=0.04,rounding_size=0.06",
                             facecolor=colors[i], edgecolor="#334155", linewidth=1.2)
        ax.add_patch(box)
        ax.text(i, 0.045, label, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(i, -0.095, sublabel, ha="center", va="center", fontsize=7.5)


def _timeline(fig, frames, labels, title, subtitle, graph_nodes, graph_edges, colors,
              scene_before, scene_after, out_path):
    n = len(frames)
    fig.clf()
    grid = fig.add_gridspec(3, n, height_ratios=[0.78, 0.35, 0.42], hspace=0.34, wspace=0.04)
    fig.suptitle(title, x=0.04, y=0.985, ha="left", fontsize=20, fontweight="bold")
    fig.text(0.04, 0.935, subtitle, fontsize=10.5, color="#475569")
    for i, (frame, label) in enumerate(zip(frames, labels)):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(frame)
        ax.set_title(label, fontsize=10, pad=6)
        _strip(ax)
    graph_ax = fig.add_subplot(grid[1, :])
    _graph(graph_ax, graph_nodes, graph_edges, colors, "Task graph")
    scene_ax = fig.add_subplot(grid[2, :])
    _strip(scene_ax)
    scene_ax.set_title("Scene-graph state change", loc="left", fontsize=12, fontweight="bold")
    scene_ax.text(0.02, 0.38, scene_before, transform=scene_ax.transAxes, fontsize=10,
                  bbox=dict(boxstyle="round,pad=.55", facecolor="#f1f5f9", edgecolor="#94a3b8"))
    scene_ax.annotate("state transition", xy=(0.56, 0.47), xytext=(0.42, 0.47),
                      xycoords="axes fraction", textcoords="axes fraction",
                      arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#475569"),
                      ha="center", va="bottom", fontsize=9, color="#475569")
    scene_ax.text(0.64, 0.38, scene_after, transform=scene_ax.transAxes, fontsize=10,
                  bbox=dict(boxstyle="round,pad=.55", facecolor="#ecfdf5", edgecolor="#34d399"))
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_row, atomic_frames = load_atomic()
    composite_graph, composite_frames = load_composite()

    fig = plt.figure(figsize=(13.5, 8.0))
    atomic_out = OUTPUT / "atomic_seen_coffee_setup_mug.png"
    _timeline(
        fig, atomic_frames, ["Start", "Pick mug", "Place under dispenser"],
        "ATOMIC SEEN — CoffeeSetupMug",
        f"Episode 1520 · {int(atomic_row['length'])} frames · one reusable manipulation skill",
        [("PICK", "mug"), ("PLACE", "under dispenser")], [(0, 1)],
        ["#fde68a", "#86efac"],
        "mug ON counter\nrobot NEAR mug", "mug UNDER dispenser\nrobot RELEASED mug", atomic_out,
    )

    composite_out = OUTPUT / "composite_seen_prepare_coffee.png"
    _timeline(
        fig, composite_frames, ["Start", "Mug grasped", "Mug positioned", "Machine started"],
        "COMPOSITE SEEN — PrepareCoffee",
        f"Episode 0 · {len(composite_graph['base_traj'])} frames · ordered composition of atomic skills",
        [("PICK", "CoffeeSetupMug"), ("PLACE", "CoffeeSetupMug"),
         ("EXECUTE", "StartCoffeeMachine")], [(0, 1), (1, 2)],
        ["#fde68a", "#86efac", "#93c5fd"],
        "mug IN cabinet\nmachine OFF", "mug UNDER dispenser\nmachine ON", composite_out,
    )

    # A compact direct comparison for presentations and experiment notes.
    fig.clf()
    fig.set_size_inches(13.5, 9.0)
    gs = fig.add_gridspec(2, 4, hspace=0.58, wspace=0.04, top=0.87, bottom=0.04)
    rows = [
        (atomic_frames, ["Start", "Pick", "Place"], "Atomic seen: CoffeeSetupMug", "1 skill · 202 frames"),
        (composite_frames, ["Start", "Pick", "Place", "Start machine"], "Composite seen: PrepareCoffee",
         f"2 atomic skills · 3 ordered stages · {len(composite_graph['base_traj'])} frames"),
    ]
    for r, (frames, labels, title, note) in enumerate(rows):
        for c in range(4):
            ax = fig.add_subplot(gs[r, c])
            if c < len(frames):
                ax.imshow(frames[c]); ax.set_title(labels[c], fontsize=9)
            _strip(ax)
        fig.text(0.02, 0.965 - r * 0.49, title, fontsize=15, fontweight="bold")
        fig.text(0.02, 0.93 - r * 0.49, note, fontsize=10, color="#475569")
    compare_out = OUTPUT / "atomic_vs_composite_seen.png"
    fig.savefig(compare_out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(atomic_out)
    print(composite_out)
    print(compare_out)


if __name__ == "__main__":
    main()
