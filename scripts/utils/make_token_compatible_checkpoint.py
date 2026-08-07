#!/usr/bin/env python3
"""Drop sequence-length-specific tensors while retaining all backbone weights."""

import argparse
from pathlib import Path

import dill
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = torch.load(args.source, map_location="cpu", pickle_module=dill)
    removed = []
    for state_name in ("model", "ema_model"):
        state = payload["state_dicts"].get(state_name)
        if state is None:
            continue
        for key in ("model.cond_pos_emb", "model.memory_mask"):
            if key in state:
                removed.append(f"{state_name}.{key}")
                del state[key]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output, pickle_module=dill)
    print(f"saved {args.output}; omitted {removed}")


if __name__ == "__main__":
    main()
