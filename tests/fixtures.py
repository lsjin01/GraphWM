"""Small versioned fixtures that do not depend on datasets or legacy projects."""


def preparecoffee_teacher() -> dict:
    return {
        "episode": 0,
        "scene": {
            "fixtures": {
                "cabinet": {"cls": "HingeCabinet"},
                "coffee_machine": {"cls": "CoffeeMachine"},
            },
            "objects": {"mug": {"cat": "mug"}},
        },
        "events": [
            {"t": 0, "relations": [["in", "mug", "cabinet"]]},
            {"t": 200, "relations": [["held_by", "mug", "robot"]]},
            {"t": 280, "relations": [["under_dispenser", "mug", "coffee_machine"]]},
        ],
        "task_graph": {
            "activity": "make_beverage",
            "composite": "prepare_coffee",
            "lang": "Place the mug under the dispenser and press start.",
            "subtasks": [
                {
                    "idx": 0,
                    "atomic": "retrieve_mug",
                    "stage": "grasp",
                    "instruction": "grasp the mug in the cabinet",
                    "start": 0,
                    "end": 199,
                    "args": ["mug", "cabinet"],
                    "pre": [],
                    "post": ["held_by(mug,robot)"],
                },
                {
                    "idx": 1,
                    "atomic": "place_mug",
                    "stage": "place",
                    "instruction": "place the mug under the coffee machine dispenser",
                    "start": 200,
                    "end": 399,
                    "args": ["mug", "coffee_machine"],
                    "pre": ["held_by(mug,robot)"],
                    "post": ["under_dispenser(mug,coffee_machine)"],
                },
            ],
        },
    }
