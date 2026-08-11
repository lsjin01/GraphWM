"""Closed-loop evaluation CLI for RoboCasa365.

Example:
  python -m rc365_eval.evaluate --policy random --tasks PrepareCoffee \
      --n-trials 3 --out results/random
  python -m rc365_eval.evaluate --policy graphseer --tasks unseen \
      --n-trials 30 --videos 3 --out results/graphseer_unseen

Task shortcuts: "seen" / "unseen" / "all" expand per configs/target_composite.yaml.
Each trial uses seed = base_seed + trial index (reproducible); per-task and
aggregate success rates are written to <out>/results.json incrementally.
"""
import argparse
import json
import os
import traceback

from .env_runner import make_env, run_episode, task_horizon
from . import policies

UNSEEN = ["ArrangeTea", "LoadDishwasher", "SearingMeat",
          "MakeIceLemonade", "GatherTableware", "WaffleReheat"]


def expand_tasks(spec):
    from robocasa.utils.dataset_registry import COMPOSITE_TASK_DATASETS
    all_tasks = [t for t, m in COMPOSITE_TASK_DATASETS.items() if "target" in m]
    if spec == ["all"]:
        return all_tasks
    if spec == ["unseen"]:
        return UNSEEN
    if spec == ["seen"]:
        return [t for t in all_tasks if t not in UNSEEN]
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help=f"one of {list(policies.REGISTRY)}")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--videos", type=int, default=2,
                    help="record first N trials per task")
    ap.add_argument("--horizon", type=int, default=None,
                    help="override per-task horizon")
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy-args", type=json.loads, default={},
                    help='JSON dict forwarded to the policy constructor')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tasks = expand_tasks(args.tasks)
    policy = policies.REGISTRY[args.policy](**args.policy_args)
    results = dict(policy=args.policy, n_trials=args.n_trials,
                   base_seed=args.base_seed, tasks={})
    res_path = os.path.join(args.out, "results.json")

    for task in tasks:
        horizon = args.horizon or task_horizon(task)
        print(f"=== {task} (horizon {horizon})", flush=True)
        env = None
        trials = []
        for k in range(args.n_trials):
            seed = args.base_seed + k
            try:
                if env is None:
                    env = make_env(task, seed=seed)
                else:
                    # robosuite reseeds on reset via env's rng; re-make per trial
                    # is safest for layout/style resampling determinism
                    env.close()
                    env = make_env(task, seed=seed)
                vp = (os.path.join(args.out, "videos", f"{task}_trial{k}.mp4")
                      if k < args.videos else None)
                r = run_episode(env, policy, task, seed, horizon, video_path=vp)
            except Exception as e:
                traceback.print_exc()
                r = dict(success=False, steps=0, seconds=0, error=repr(e))
            r["seed"] = seed
            trials.append(r)
            print(f"  trial {k:02d} seed {seed}: "
                  f"{'SUCCESS' if r['success'] else 'fail'} "
                  f"({r['steps']} steps, {r['seconds']}s)", flush=True)
            results["tasks"][task] = dict(
                success_rate=sum(t_["success"] for t_ in trials) / len(trials),
                trials=trials)
            json.dump(results, open(res_path, "w"), indent=1)
        if env is not None:
            env.close()
            env = None

    rates = [v["success_rate"] for v in results["tasks"].values()]
    results["aggregate_success_rate"] = sum(rates) / max(len(rates), 1)
    json.dump(results, open(res_path, "w"), indent=1)
    print(json.dumps({t: v["success_rate"] for t, v in results["tasks"].items()},
                     indent=1))
    print("aggregate:", results["aggregate_success_rate"])


if __name__ == "__main__":
    main()
