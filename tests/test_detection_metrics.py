from graph_world_model.perception.detection_metrics import (
    evaluate_grounded_detections,
)


def test_detection_metrics_match_by_frame_label_and_iou():
    predictions = [{
        "episode": 1,
        "camera": "left",
        "frame": 10,
        "detections": [
            {"label": "cup", "score": .9, "bbox_px": [0, 0, 10, 10]},
            {"label": "cup", "score": .8, "bbox_px": [1, 1, 11, 11]},
            {"label": "button", "score": .7, "bbox_px": [20, 20, 25, 25]},
        ],
    }]
    annotations = [{
        "episode": 1,
        "camera": "left",
        "frame": 10,
        "objects": [
            {"label": "cup", "bbox_px": [0, 0, 10, 10]},
            {"label": "cabinet", "bbox_px": [30, 30, 50, 50]},
        ],
    }]
    result = evaluate_grounded_detections(predictions, annotations)
    assert result["micro"] == {
        "tp": 1, "fp": 2, "fn": 1,
        "precision": .3333, "recall": .5, "f1": .4,
    }


def test_graph_metrics_exclude_semantically_ineligible_orphan_parts():
    predictions = [{
        "episode": 1,
        "camera": "left",
        "frame": 10,
        "detections": [{
            "label": "dispenser",
            "score": .9,
            "bbox_px": [0, 0, 10, 10],
            "task_grounding_eligible": False,
        }],
    }]
    annotations = [{
        "episode": 1,
        "camera": "left",
        "frame": 10,
        "objects": [],
    }]
    graph_result = evaluate_grounded_detections(
        predictions, annotations, eligible_only=True
    )
    raw_result = evaluate_grounded_detections(
        predictions, annotations, eligible_only=False
    )
    assert graph_result["micro"]["fp"] == 0
    assert raw_result["micro"]["fp"] == 1


def test_metrics_only_score_declared_annotation_labels():
    predictions = [{
        "episode": 1, "camera": "left", "frame": 10,
        "detections": [
            {"label": "cup", "score": .9, "bbox_px": [0, 0, 10, 10]},
            {"label": "robot arm", "score": .9, "bbox_px": [20, 20, 40, 40]},
        ],
    }]
    annotations = [{
        "episode": 1, "camera": "left", "frame": 10,
        "objects": [{"label": "cup", "bbox_px": [0, 0, 10, 10]}],
    }]
    result = evaluate_grounded_detections(
        predictions, annotations, target_labels=["cup"]
    )
    assert result["micro"]["tp"] == 1
    assert result["micro"]["fp"] == 0
