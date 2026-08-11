"""Central paths and experiment constants.

Paths can be overridden without editing source code.  Generated artifacts stay
outside the importable modules so training, evaluation, and visualization use
the same locations.
"""
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("ROBOCASA365_DATA_ROOT", "/data1/miplab/sjLee/robocasa365"))
ROBOSUITE_MODELS_ROOT = Path(os.environ.get(
    "ROBOSUITE_MODELS_ROOT",
    "/data1/miplab/sjLee/envs/robocasa365_sim/lib/python3.11/site-packages/robosuite_models",
))
RESEARCH_ROOT = Path(__file__).resolve().parents[1]
ROBOSUITE_ROOT = RESEARCH_ROOT / "third_party/robosuite/robosuite"
ROBOCASA_ROOT = RESEARCH_ROOT / "third_party/robocasa/robocasa"
DINOV2_REPO = Path(os.environ.get(
    "DINOV2_REPO",
    Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main",
))
ROBOSUITE_MODELS_ROOT = Path(os.environ.get(
    "ROBOSUITE_MODELS_ROOT",
    "/data1/miplab/sjLee/envs/robocasa365_sim/lib/python3.11/site-packages/robosuite_models",
))
RESEARCH_ROOT = Path(__file__).resolve().parents[1]
ROBOSUITE_ROOT = RESEARCH_ROOT / "third_party/robosuite/robosuite"
ROBOCASA_ROOT = RESEARCH_ROOT / "third_party/robocasa/robocasa"
DINOV2_REPO = Path(os.environ.get(
    "DINOV2_REPO",
    Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main",
))
CHECKPOINT_DIR = Path(os.environ.get("ROBOCASA_GRAPH_CHECKPOINT_DIR", PROJECT_ROOT / "artifacts/checkpoints"))
METRICS_DIR = Path(os.environ.get("ROBOCASA_GRAPH_METRICS_DIR", PROJECT_ROOT / "artifacts/metrics"))
VISUALIZATION_DIR = Path(os.environ.get("ROBOCASA_GRAPH_VIZ_DIR", PROJECT_ROOT / "artifacts/visualizations"))
FEATURE_DIR = DATA_ROOT / "features_v2"
LABEL_DIR = DATA_ROOT / "gt_labels_v2"
STEP_LABEL_DIR = DATA_ROOT / "step_labels"
ACTION_DIR = DATA_ROOT / "actions_v2"

OFFICIAL_COMPOSITE_SEEN_TASKS = (
    "DeliverStraw", "GetToastedBread", "KettleBoiling", "LoadDishwasher",
    "PackIdenticalLunches", "PreSoakPan", "PrepareCoffee", "RinseSinkBasin",
    "ScrubCuttingBoard", "SearingMeat", "SetUpCuttingStation",
    "StackBowlsCabinet", "SteamInMicrowave", "StirVegetables",
    "StoreLeftoversInBowl", "WashLettuce",
)
OFFICIAL_COMPOSITE_UNSEEN_TASKS = (
    "ArrangeBreadBasket", "ArrangeTea", "BreadSelection",
    "CategorizeCondiments", "CuttingToolSelection", "GarnishPancake",
    "GatherTableware", "HeatKebabSandwich", "MakeIceLemonade", "PanTransfer",
    "PortionHotDogs", "RecycleBottlesByType", "SeparateFreezerRack",
    "WaffleReheat", "WashFruitColander", "WeighIngredients",
)
# Historical six-task holdout used by the early GraphMem/GraphSeer experiments.
# It is retained only to reproduce old checkpoints; it is not the benchmark split.
LEGACY_OFFICIAL_COMPOSITE_SEEN_TASKS = (
    "DeliverStraw", "GetToastedBread", "KettleBoiling", "LoadDishwasher",
    "PackIdenticalLunches", "PreSoakPan", "PrepareCoffee", "RinseSinkBasin",
    "ScrubCuttingBoard", "SearingMeat", "SetUpCuttingStation",
    "StackBowlsCabinet", "SteamInMicrowave", "StirVegetables",
    "StoreLeftoversInBowl", "WashLettuce",
)
OFFICIAL_COMPOSITE_UNSEEN_TASKS = (
    "ArrangeBreadBasket", "ArrangeTea", "BreadSelection",
    "CategorizeCondiments", "CuttingToolSelection", "GarnishPancake",
    "GatherTableware", "HeatKebabSandwich", "MakeIceLemonade", "PanTransfer",
    "PortionHotDogs", "RecycleBottlesByType", "SeparateFreezerRack",
    "WaffleReheat", "WashFruitColander", "WeighIngredients",
)

# Historical six-task holdout used by the early GraphMem/GraphSeer experiments.
# It is retained only to reproduce old checkpoints; it is not the benchmark split.
LEGACY_UNSEEN_TASKS = (
    "ArrangeTea", "LoadDishwasher", "SearingMeat", "MakeIceLemonade",
    "GatherTableware", "WaffleReheat",
)
