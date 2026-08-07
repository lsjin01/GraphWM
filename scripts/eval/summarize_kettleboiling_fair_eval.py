#!/usr/bin/env python3
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = {}
for model in ("baseline", "graph_token_current", "graph_token_future"):
    rewards = {}
    for path in sorted((root / model).glob("shard_*/KettleBoiling/eval_log.json")):
        data = json.loads(path.read_text())
        rewards.update({key.rsplit("_", 1)[-1]: float(value) for key, value in data.items()
                        if key.startswith("test/sim_max_reward_")})
    successes = sum(value > 0 for value in rewards.values())
    summary[model] = {"completed": len(rewards), "successes": successes,
                      "success_rate": successes / len(rewards) if rewards else None,
                      "seeds": rewards}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
print(json.dumps({k: {x: v[x] for x in ("completed", "successes", "success_rate")}
                  for k, v in summary.items()}, indent=2))
