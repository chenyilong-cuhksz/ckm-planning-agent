from __future__ import annotations

import scene_agent


def test_scene_agent_suggests_low_risk_material_fixes() -> None:
    report = scene_agent.check_scene_import(
        {
            "description": "Outdoor road scene with a glass wall.",
            "geometry": {
                "bounds_m": {"x": [0.0, 60.0], "y": [0.0, 40.0], "z": [0.0, 12.0]},
            },
            "objects": [
                {
                    "component_id": "component_001",
                    "semantic_label": "road surface",
                    "material_type": "concrete",
                    "thickness_m": 0.2,
                    "size_m": [60.0, 40.0, 0.1],
                },
                {
                    "component_id": "component_002",
                    "semantic_label": "glass wall",
                    "material_type": "concrete",
                    "thickness_m": 0.2,
                    "size_m": [20.0, 0.2, 8.0],
                },
            ],
        }
    )

    patches = {action["component_id"]: action["fields"] for action in report["actions"]}
    assert report["status"] in {"warnings", "clean"}
    assert patches["component_001"]["material_type"] == "medium_dry_ground"
    assert patches["component_002"]["material_type"] == "glass"


def test_scene_agent_flags_no_effect_edit_for_review() -> None:
    objects = [
        {
            "component_id": "component_001",
            "semantic_label": "wall",
            "material_type": "concrete",
            "thickness_m": 0.2,
            "size_m": [10.0, 0.2, 3.0],
        }
    ]

    report = scene_agent.check_scene_import(
        {
            "description": "Indoor room with concrete walls.",
            "edit_instruction": "delete the table",
            "previous_objects": objects,
            "objects": objects,
        }
    )

    assert report["status"] == "needs_review"
    assert any(issue["id"] == "scene_edit_no_effect" for issue in report["issues"])
