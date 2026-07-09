from __future__ import annotations

import importlib
import io
import json

import numpy as np
import pytest

import deployment_workflow
import bs_deployment
import candidate_modules
import ckm_sionna
import app as ckm_web
import irs_deployment
import llm_api
import run_summary
import scene_importer


def test_no_bundled_default_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CKM_DEFAULT_LLM_API_KEY", raising=False)
    module = importlib.reload(llm_api)
    assert module.DEFAULT_API_KEY == ""
    assert module.get_llm_status()["default_key_available"] is False


def test_http_model_endpoint_requires_loopback_for_plain_http() -> None:
    with pytest.raises(llm_api.LlmApiError):
        llm_api._normalize_base_url("http://example.com/v1")
    assert llm_api._normalize_base_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1"


def test_model_endpoint_rejects_embedded_credentials() -> None:
    with pytest.raises(llm_api.LlmApiError):
        llm_api._normalize_base_url("https://user:pass@example.com/v1")


def test_osm_import_uses_reusable_bbox_filename(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_create_scene_import(filename, stream, **kwargs):
        captured["filename"] = filename
        captured["data"] = stream.read()
        captured["kwargs"] = kwargs
        return {"geometry": {"source_info": {}}, "proposal": {}}

    monkeypatch.setattr(ckm_web, "_download_osm_extract", lambda bounds: b"<osm/>")
    monkeypatch.setattr(ckm_web, "create_scene_import", fake_create_scene_import)

    response = ckm_web.app.test_client().post(
        "/api/osm/import",
        json={"south": 22.69372, "west": 114.19524, "north": 22.69555, "east": 114.19812},
    )

    assert response.status_code == 201
    assert captured["filename"] == "osm_22.69372_114.19524_22.69555_114.19812.osm"
    assert captured["data"] == b"<osm/>"
    assert captured["kwargs"]["unit"] == "m"
    assert captured["kwargs"]["up_axis"] == "z"


def test_osm_filename_encodes_negative_coordinates_for_reuse() -> None:
    assert ckm_web._osm_filename_for_bounds(-22.5, -43.25, -22.0, -43.0) == "osm_m22.50000_m43.25000_m22.00000_m43.00000.osm"


def test_generic_osm_upload_can_reuse_bbox_named_scene_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    osm = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <bounds minlat="22.69372" minlon="114.19524" maxlat="22.69555" maxlon="114.19812"/>
  <node id="1" lat="22.6940" lon="114.1960"/>
  <node id="2" lat="22.6940" lon="114.1962"/>
  <node id="3" lat="22.6942" lon="114.1962"/>
  <node id="4" lat="22.6942" lon="114.1960"/>
  <way id="100">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building" v="yes"/>
    <tag k="height" v="12"/>
  </way>
</osm>"""
    required_source = "osm_22.69372_114.19524_22.69555_114.19812.osm"
    config = {
        "source_filename": required_source,
        "objects": [
            {
                "component_id": "component_000",
                "semantic_label": "building",
                "material_type": "concrete",
                "thickness_m": 0.2,
            }
        ],
    }
    summary = run_summary.build_scene_summary("custom_reuse", required_source, config)
    description = (
        "CKM_REUSE_CONFIG_BEGIN\n"
        + json.dumps(summary["config"])
        + "\nCKM_REUSE_CONFIG_END"
    )
    import_root = tmp_path / "scene_imports"
    monkeypatch.setattr(scene_importer, "IMPORT_ROOT", import_root)

    result = scene_importer.create_scene_import(
        "openstreetmap_extract.osm",
        io.BytesIO(osm),
        description=description,
    )

    assert result["geometry"]["source_filename"] == required_source
    assert (import_root / result["import_id"] / required_source).is_file()
    assert result["proposal"]["objects"][0]["material_type"] == "concrete"


def test_scene_edit_reuse_migrates_legacy_osm_source_name(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import_id = "abcdef123456abcdef123456abcdef12"
    import_root = tmp_path / "scene_imports"
    import_dir = import_root / import_id
    import_dir.mkdir(parents=True)
    required_source = "osm_22.69372_114.19524_22.69555_114.19812.osm"
    component = {
        "component_id": "component_000",
        "mesh_file": "meshes/component_000.ply",
        "bounds_m": {"x": [0.0, 10.0], "y": [0.0, 10.0], "z": [0.0, 12.0]},
    }
    existing_object = {
        "component_id": "component_000",
        "semantic_label": "building",
        "material_type": "brick",
        "thickness_m": 0.1,
    }
    reused_object = {
        "component_id": "component_000",
        "semantic_label": "building",
        "material_type": "concrete",
        "thickness_m": 0.2,
    }
    record = {
        "import_id": import_id,
        "status": "analyzed",
        "geometry": {
            "source_filename": "openstreetmap_extract.osm",
            "source_format": "osm",
            "bounds_m": {"x": [0.0, 10.0], "y": [0.0, 10.0], "z": [0.0, 12.0]},
            "components": [component],
            "source_info": {"geographic_bounds": [114.195237, 22.693722, 114.198123, 22.695548]},
        },
        "proposal": {"summary": "legacy osm import", "objects": [existing_object]},
        "preview_file": "preview.png",
    }
    config = {"source_filename": required_source, "objects": [reused_object]}
    summary = run_summary.build_scene_summary("custom_reuse", required_source, config)
    instruction = "CKM_REUSE_CONFIG_BEGIN\n" + json.dumps(summary["config"]) + "\nCKM_REUSE_CONFIG_END"
    (import_dir / "import.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(scene_importer, "IMPORT_ROOT", import_root)

    result = scene_importer.plan_scene_import_edits(
        import_id,
        {"instruction": instruction, "objects": [existing_object]},
    )
    updated_record = json.loads((import_dir / "import.json").read_text(encoding="utf-8"))

    assert result["geometry"]["source_filename"] == required_source
    assert updated_record["geometry"]["source_filename"] == required_source
    assert result["objects"][0]["material_type"] == "concrete"


def test_workflow_rejects_incompatible_module_stage() -> None:
    with pytest.raises(deployment_workflow.DeploymentWorkflowError):
        deployment_workflow._validate_module("ckm.sionna_x2x", "uav", "ckm")


def test_task_aliases_normalize_to_public_task_types() -> None:
    assert deployment_workflow.normalize_task_type("bs_deployment") == "bs"
    assert deployment_workflow.normalize_task_type("uav_corridor") == "uav"


def test_catalog_exposes_explicit_receiver_target() -> None:
    assert any(
        module["id"] == "target.explicit_receivers"
        and module["stage"] == "target"
        and {"bs", "irs"}.issubset(set(module["task_types"]))
        for module in deployment_workflow.MODULES
    )


def test_explicit_receiver_target_reaches_solver_payload() -> None:
    workflow = {
        "task_type": "irs",
        "scene": "box",
        "modules": {
            "target": {
                "id": "target.explicit_receivers",
                "config": {
                    "target_mode": "explicit_receivers",
                    "receiver_points": [[1.0, 2.0, 1.5]],
                    "target_region": {"receiver_height_m": 1.5, "threshold_dbm": -90.0},
                },
            },
            "candidate": {"id": "candidate.wall_grid", "config": {}},
            "ckm": {"id": "ckm.sionna_cascade", "config": {}},
            "optimizer": {"id": "optimizer.exhaustive_single_irs", "config": {}},
        },
    }
    payload = deployment_workflow.workflow_to_solver_payload(workflow)
    assert payload["target_mode"] == "explicit_receivers"
    assert payload["target_receivers"] == [[1.0, 2.0, 1.5]]


def test_requirement_hint_sets_worst_power_objective() -> None:
    assert (
        deployment_workflow._infer_requirement_objective(
            "\u6700\u5927\u5316\u76ee\u6807\u533a\u57df\u7684\u6700\u4f4e\u63a5\u6536\u529f\u7387"
        )
        == "maximize_worst_power"
    )


def test_requirement_hint_sets_mean_power_objective() -> None:
    assert deployment_workflow._infer_requirement_objective("Optimize average received power in the target region.") == "maximize_mean_power"


def test_requirement_hint_keeps_nearest_explicit_objective() -> None:
    assert (
        deployment_workflow._infer_requirement_objective("Maximize coverage while keeping worst received power above -90 dBm.")
        == "maximize_coverage"
    )


def test_requirement_constraint_alone_does_not_change_objective() -> None:
    assert (
        deployment_workflow._infer_requirement_objective(
            "\u76ee\u6807\u533a\u57df\u6700\u4f4e\u63a5\u6536\u529f\u7387\u5927\u4e8e -90 dBm"
        )
        is None
    )


def test_radio_map_cell_count_tolerates_floating_point_edges() -> None:
    assert ckm_sionna._cell_count(0.25, 0.25) == 1
    assert ckm_sionna._cell_count(0.25000000000001, 0.25) == 1
    assert ckm_sionna._cell_count(3.25000000000001, 0.25) == 13


def test_explicit_receiver_axis_bounds_snap_to_grid() -> None:
    lower, upper = bs_deployment._receiver_axis_bounds(1.0, 1.0, [-5.0, 5.0], 0.25)
    assert upper - lower == pytest.approx(0.25)

    lower, upper = bs_deployment._receiver_axis_bounds(1.0, 4.0, [-5.0, 5.0], 0.25)
    assert (upper - lower) / 0.25 == pytest.approx(round((upper - lower) / 0.25))


def test_candidate_validity_treats_local_shells_as_solid_buildings(monkeypatch: pytest.MonkeyPatch) -> None:
    scene = {
        "id": "outdoor",
        "bounds": {"x": [0.0, 100.0], "y": [0.0, 100.0], "z": [0.0, 20.0]},
    }
    footprints = (
        {"kind": "bbox", "category": "shell", "label": "building_a", "x": [10.0, 30.0], "y": [40.0, 65.0]},
        {"kind": "bbox", "category": "shell", "label": "building_b", "x": [60.0, 90.0], "y": [10.0, 35.0]},
    )
    monkeypatch.setattr(ckm_sionna, "_structure_slice_items", lambda scene_id, height: (tuple(), "test", None))
    monkeypatch.setattr(ckm_sionna, "_structure_footprints", lambda scene_id, height: (footprints, "test", None))

    points = np.asarray([[20.0, 50.0], [75.0, 20.0], [45.0, 50.0]], dtype=float)
    valid, report = candidate_modules.candidate_validity(points, scene, height=5.0, clearance=0.0)

    assert valid.tolist() == [False, False, True]
    assert report["inside_structure_points"] == 2
    assert report["solid_structure_groups"] == 2
    assert report["enclosure_shell_groups"] == 0

    params = {
        "center_x": 50.0,
        "center_y": 50.0,
        "center_z": 5.0,
        "size_x": 100.0,
        "size_y": 100.0,
        "cell_size_x": 10.0,
        "cell_size_y": 10.0,
        "cells_x": 11,
        "cells_y": 11,
    }
    dead = ckm_sionna._dead_zone_mask(params, scene)
    x_axis = np.linspace(0.0, 100.0, 11)
    y_axis = np.linspace(0.0, 100.0, 11)
    row_building = int(np.argmin(np.abs(y_axis - 55.0)))
    col_building = int(np.argmin(np.abs(x_axis - 15.0)))
    row_outdoor = int(np.argmin(np.abs(y_axis - 55.0)))
    col_outdoor = int(np.argmin(np.abs(x_axis - 45.0)))
    assert bool(dead[row_building, col_building]) is True
    assert bool(dead[row_outdoor, col_outdoor]) is False


def test_custom_cuboid_manifest_footprints_are_available_for_2d_maps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ckm_sionna,
        "load_generated_manifest",
        lambda scene_id: {
            "source_objects": [
                {
                    "component_id": "custom_wall",
                    "primitive": "cuboid",
                    "semantic_label": "custom wall",
                    "material_type": "concrete",
                    "center_m": [5.0, 6.0, 1.5],
                    "size_m": [2.0, 4.0, 3.0],
                    "geometry_role": "wall",
                },
                {
                    "component_id": "custom_ground",
                    "primitive": "cuboid",
                    "semantic_label": "ground",
                    "material_type": "medium_dry_ground",
                    "center_m": [0.0, 0.0, -0.1],
                    "size_m": [20.0, 20.0, 0.2],
                    "geometry_role": "floor",
                },
            ]
        },
    )

    items = ckm_sionna._manifest_editable_footprints("custom_test", 1.5)

    assert len(items) == 1
    assert items[0]["component"] == "custom_wall"
    assert items[0]["kind"] == "bbox"
    assert items[0]["x"] == [4.0, 6.0]
    assert items[0]["y"] == [4.0, 8.0]


def test_custom_cuboid_footprints_merge_with_sionna_items(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ckm_sionna,
        "load_generated_manifest",
        lambda scene_id: {
            "source_objects": [
                {
                    "component_id": "custom_block",
                    "primitive": "cuboid",
                    "semantic_label": "custom block",
                    "material_type": "brick",
                    "center_m": [10.0, 10.0, 1.0],
                    "size_m": [2.0, 2.0, 2.0],
                    "geometry_role": "object",
                }
            ]
        },
    )
    existing = [{"kind": "bbox", "x": [0.0, 1.0], "y": [0.0, 1.0], "label": "existing", "category": "structure", "component": 0}]

    merged = ckm_sionna._merge_manifest_editable_footprints("custom_test", 1.0, existing)

    assert {item["label"] for item in merged} == {"existing", "custom block"}


def test_scene_reuse_fingerprint_ignores_compatibility_bounds_margin() -> None:
    config = {
        "source_filename": "road.stl",
        "bounds_margin_percent": 0,
        "objects": [
            {
                "component_id": "component_000",
                "semantic_label": "building",
                "material_type": "concrete",
                "thickness_m": 0.3,
            }
        ],
    }
    changed_margin = {**config, "bounds_margin_percent": 100}

    assert run_summary.scene_config_fingerprint(config) == run_summary.scene_config_fingerprint(changed_margin)
    assert (
        run_summary.build_scene_summary("custom_abc123abc123", "road.stl", config)["fingerprint"]
        == run_summary.build_scene_summary("custom_abc123abc123", "road.stl", changed_margin)["fingerprint"]
    )

    summary = run_summary.build_scene_summary("custom_abc123abc123", "road.stl", changed_margin)
    assert "boundary margin" not in summary["summary"].lower()
    assert summary["config"]["payload"]["bounds_margin_percent"] == 100


def test_scene_reuse_summary_preserves_source_mesh_geometry() -> None:
    config = {
        "source_filename": "road.stl",
        "objects": [
            {
                "component_id": "component_000",
                "semantic_label": "building",
                "material_type": "concrete",
                "thickness_m": 0.2,
                "primitive": "source_mesh",
                "center_m": [1.0, 2.0, 3.0],
                "size_m": [4.0, 5.0, 6.0],
            }
        ],
    }
    changed_height = {
        **config,
        "objects": [{**config["objects"][0], "size_m": [4.0, 5.0, 8.0]}],
    }

    summary = run_summary.build_scene_summary("custom_mesh", "road.stl", config)

    assert summary["config"]["payload"]["objects"][0]["center_m"] == [1.0, 2.0, 3.0]
    assert summary["config"]["payload"]["objects"][0]["size_m"] == [4.0, 5.0, 6.0]
    assert summary["fingerprint"] != run_summary.build_scene_summary("custom_mesh", "road.stl", changed_height)["fingerprint"]


def test_scene_reuse_reference_backfills_geometry_from_local_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    scene_id = "custom_savedscene"
    fingerprint = "CKM-0123456789abcdef"
    reuse_root = tmp_path / "reuse_configs"
    generated_root = tmp_path / "generated_scenes"
    scene_dir = generated_root / scene_id
    reuse_root.mkdir()
    scene_dir.mkdir(parents=True)
    envelope = {
        "schema": run_summary.REUSE_SCHEMA,
        "kind": "scene",
        "scene_id": scene_id,
        "fingerprint": fingerprint,
        "source_filename": "road.stl",
        "payload": {
            "source_filename": "road.stl",
            "objects": [
                {
                    "component_id": "component_000",
                    "semantic_label": "building",
                    "material_type": "concrete",
                    "thickness_m": 0.2,
                }
            ],
        },
    }
    manifest = {
        "source_filename": "road.stl",
        "source_objects": [
            {
                "component_id": "component_000",
                "semantic_label": "building",
                "material_type": "concrete",
                "thickness_m": 0.2,
                "primitive": "source_mesh",
                "center_m": [1.0, 2.0, 3.0],
                "size_m": [4.0, 5.0, 9.0],
            }
        ],
    }
    (reuse_root / f"scene_{fingerprint}.json").write_text(json.dumps(envelope), encoding="utf-8")
    (scene_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(run_summary, "REUSE_ROOT", reuse_root)
    monkeypatch.setattr(run_summary, "GENERATED_ROOT", generated_root)
    prompt = (
        "CKM_REUSE_REF_BEGIN\n"
        + json.dumps({"schema": run_summary.REUSE_REF_SCHEMA, "kind": "scene", "fingerprint": fingerprint, "scene_id": scene_id})
        + "\nCKM_REUSE_REF_END"
    )

    loaded = run_summary.parse_reuse_config(prompt)

    assert loaded["payload"]["objects"][0]["center_m"] == [1.0, 2.0, 3.0]
    assert loaded["payload"]["objects"][0]["size_m"] == [4.0, 5.0, 9.0]


def test_scene_build_keeps_bounds_margin_as_compatibility_field_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import_id = "abcdef123456abcdef123456abcdef12"
    import_root = tmp_path / "scene_imports"
    generated_root = tmp_path / "generated_scenes"
    import_dir = import_root / import_id
    import_dir.mkdir(parents=True)
    scene_object = {
        "component_id": "custom_block",
        "semantic_label": "building",
        "material_type": "concrete",
        "thickness_m": 0.3,
        "center_m": [5.0, 5.0, 2.0],
        "size_m": [10.0, 10.0, 4.0],
    }
    record = {
        "import_id": import_id,
        "status": "analyzed",
        "geometry": {
            "source_filename": "road.stl",
            "components": [],
            "bounds_m": {"x": [0.0, 10.0], "y": [0.0, 10.0], "z": [0.0, 4.0]},
        },
        "proposal": {"summary": "test scene", "objects": [scene_object]},
        "preview_file": "preview.png",
    }
    (import_dir / "import.json").write_text(json.dumps(record), encoding="utf-8")
    (import_dir / "preview.png").write_bytes(b"preview")
    edited_bounds = {"x": [0.0, 10.0], "y": [0.0, 10.0], "z": [0.0, 4.0]}

    monkeypatch.setattr(scene_importer, "IMPORT_ROOT", import_root)
    monkeypatch.setattr(scene_importer, "GENERATED_ROOT", generated_root)
    monkeypatch.setattr(scene_importer, "_materialize_editable_objects", lambda *args: ([scene_object], edited_bounds))
    monkeypatch.setattr(scene_importer, "_prepare_sionna_objects", lambda *args: ([scene_object], {"merged": 0}))
    monkeypatch.setattr(scene_importer, "_write_scene_xml", lambda path, objects: path.write_text("<scene/>", encoding="utf-8"))
    monkeypatch.setattr(scene_importer, "_validate_sionna_scene", lambda path: {"object_count": 1})

    result = scene_importer.build_scene_import(import_id, {"objects": [scene_object], "bounds_margin_percent": 100})

    assert result["manifest"]["bounds"] == edited_bounds
    assert result["manifest"]["bounds_margin_percent"] == 100


def test_osm_import_uses_height_and_level_tags() -> None:
    osm = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <bounds minlat="0.0" minlon="0.0" maxlat="0.002" maxlon="0.002"/>
  <node id="1" lat="0.0000" lon="0.0000"/>
  <node id="2" lat="0.0000" lon="0.0005"/>
  <node id="3" lat="0.0005" lon="0.0005"/>
  <node id="4" lat="0.0005" lon="0.0000"/>
  <node id="5" lat="0.0010" lon="0.0010"/>
  <node id="6" lat="0.0010" lon="0.0015"/>
  <node id="7" lat="0.0015" lon="0.0015"/>
  <node id="8" lat="0.0015" lon="0.0010"/>
  <way id="100">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building" v="office"/>
    <tag k="height" v="18 m"/>
  </way>
  <way id="101">
    <nd ref="5"/><nd ref="6"/><nd ref="7"/><nd ref="8"/><nd ref="5"/>
    <tag k="building" v="apartments"/>
    <tag k="building:levels" v="4"/>
  </way>
</osm>"""

    vertices, _, source_info = scene_importer._read_osm(osm)

    assert float(np.max(vertices[:, 2])) == pytest.approx(18.0)
    assert source_info["height_sources"]["height"] == 1
    assert source_info["height_sources"]["building:levels"] == 1
    assert any(item["height_m"] == pytest.approx(12.8) for item in source_info["buildings"])


def test_osm_import_estimates_missing_height_above_one_story() -> None:
    osm = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <bounds minlat="0.0" minlon="0.0" maxlat="0.001" maxlon="0.001"/>
  <node id="1" lat="0.0000" lon="0.0000"/>
  <node id="2" lat="0.0000" lon="0.0005"/>
  <node id="3" lat="0.0005" lon="0.0005"/>
  <node id="4" lat="0.0005" lon="0.0000"/>
  <way id="100">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building" v="residential"/>
  </way>
</osm>"""

    vertices, _, source_info = scene_importer._read_osm(osm)

    assert float(np.max(vertices[:, 2])) == pytest.approx(9.6)
    assert source_info["height_sources"]["estimated_by_building_type"] == 1
    assert source_info["buildings"][0]["height_source"] == "estimated_by_building_type"


def test_osm_import_uses_building_relation_height_tags() -> None:
    osm = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <bounds minlat="0.0" minlon="0.0" maxlat="0.001" maxlon="0.001"/>
  <node id="1" lat="0.0000" lon="0.0000"/>
  <node id="2" lat="0.0000" lon="0.0005"/>
  <node id="3" lat="0.0005" lon="0.0005"/>
  <node id="4" lat="0.0005" lon="0.0000"/>
  <way id="100">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
  </way>
  <relation id="200">
    <member type="way" ref="100" role="outer"/>
    <tag k="type" v="multipolygon"/>
    <tag k="building" v="commercial"/>
    <tag k="height" v="22"/>
  </relation>
</osm>"""

    vertices, _, source_info = scene_importer._read_osm(osm)

    assert float(np.max(vertices[:, 2])) == pytest.approx(22.0)
    assert source_info["height_sources"]["height"] == 1
    assert source_info["relation_tagged_way_count"] == 1


def test_candidate_validity_keeps_large_scene_shell_as_enclosure(monkeypatch: pytest.MonkeyPatch) -> None:
    scene = {
        "id": "indoor",
        "bounds": {"x": [0.0, 100.0], "y": [0.0, 100.0], "z": [0.0, 20.0]},
    }
    footprints = (
        {"kind": "bbox", "category": "shell", "label": "room_shell", "x": [0.0, 100.0], "y": [0.0, 100.0]},
    )
    monkeypatch.setattr(ckm_sionna, "_structure_slice_items", lambda scene_id, height: (tuple(), "test", None))
    monkeypatch.setattr(ckm_sionna, "_structure_footprints", lambda scene_id, height: (footprints, "test", None))

    points = np.asarray([[50.0, 50.0], [101.0, 50.0]], dtype=float)
    valid, report = candidate_modules.candidate_validity(points, scene, height=5.0, clearance=0.0)

    assert valid.tolist() == [True, False]
    assert report["outside_shell_points"] == 1
    assert report["solid_structure_groups"] == 0
    assert report["enclosure_shell_groups"] == 1


def test_wall_segment_merge_keeps_opposite_box_sides() -> None:
    segments = [
        {"label": "box", "segment": [-5.0, -5.0, 5.0, -5.0], "category": "shell", "material": "metal", "component_extent": [-5.0, 5.0, -5.0, 5.0]},
        {"label": "box", "segment": [-5.0, 5.0, 5.0, 5.0], "category": "shell", "material": "metal", "component_extent": [-5.0, 5.0, -5.0, 5.0]},
        {"label": "box", "segment": [-5.0, -5.0, -5.0, 5.0], "category": "shell", "material": "metal", "component_extent": [-5.0, 5.0, -5.0, 5.0]},
        {"label": "box", "segment": [5.0, -5.0, 5.0, 5.0], "category": "shell", "material": "metal", "component_extent": [-5.0, 5.0, -5.0, 5.0]},
    ]

    walls = candidate_modules._walls_from_slice_segments(segments)

    assert len(walls) == 4
    assert {wall["side"] for wall in walls} == {"left", "right", "top", "bottom"}


def test_imported_dead_zone_relaxes_unreliable_enclosure(monkeypatch: pytest.MonkeyPatch) -> None:
    scene = {
        "id": "imported_room",
        "source": "imported",
        "source_filename": "room.ply",
        "bounds": {"x": [0.0, 10.0], "y": [0.0, 10.0], "z": [0.0, 3.0]},
    }
    triangle = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]
    footprints = (
        {"kind": "polygon", "category": "shell", "label": "fragmented_room_shell", "points": triangle},
        {"kind": "polygon", "category": "structure", "label": "bad_furniture_hull", "points": triangle},
    )
    monkeypatch.setattr(ckm_sionna, "_structure_slice_items", lambda scene_id, height: (tuple(), "test", None))
    monkeypatch.setattr(ckm_sionna, "_structure_footprints", lambda scene_id, height: (footprints, "test", None))
    params = {
        "center_x": 5.0,
        "center_y": 5.0,
        "center_z": 1.5,
        "size_x": 10.0,
        "size_y": 10.0,
        "cell_size_x": 2.5,
        "cell_size_y": 2.5,
        "cells_x": 5,
        "cells_y": 5,
    }

    dead = ckm_sionna._dead_zone_mask(params, scene)

    assert np.any(~dead)
    assert bool(dead[1, 1]) is True


def test_planar_reflector_is_not_filtered_as_floor() -> None:
    bbox = {"x": [-0.5, 0.5], "y": [-0.5, 0.5], "z": [0.0, 0.0]}

    assert ckm_sionna._is_planar_reflector_like("merged-shapes", "", bbox, "simple_reflector") is True
    assert ckm_sionna._is_floor_like("merged-shapes", "", bbox, 1.0, "simple_reflector") is False


def test_degenerate_builtin_bounds_keep_packaged_defaults() -> None:
    defaults = ckm_sionna.SCENE_OPTIONS["simple_reflector"]
    bounds = {"x": [-0.5, 0.5], "y": [-0.5, 0.5], "z": [0.0, 0.0]}

    assert ckm_sionna._should_use_static_scene_defaults("simple_reflector", defaults, bounds, None) is True


def test_irs_joint_focus_score_prioritizes_objective_before_diversity() -> None:
    high_coverage = {
        "coverage_ratio": 1.0,
        "coverage_gain": 0.05,
        "newly_covered_cells": 1,
        "p10_rx_power_dbm": -88.0,
    }
    lower_coverage = {
        "coverage_ratio": 0.99,
        "coverage_gain": 0.04,
        "newly_covered_cells": 0,
        "p10_rx_power_dbm": -86.0,
    }
    duplicate_focuses = [[20.0, 50.0, 1.5], [20.0, 50.0, 1.5]]
    diverse_focuses = [[20.0, 50.0, 1.5], [30.0, 75.0, 1.5]]

    assert (
        irs_deployment._joint_focus_assignment_score(high_coverage, "maximize_coverage", duplicate_focuses)
        > irs_deployment._joint_focus_assignment_score(lower_coverage, "maximize_coverage", diverse_focuses)
    )


def test_irs_joint_focus_score_uses_diversity_as_tie_breaker() -> None:
    metrics = {
        "coverage_ratio": 1.0,
        "coverage_gain": 0.05,
        "newly_covered_cells": 1,
        "p10_rx_power_dbm": -88.0,
    }
    duplicate_focuses = [[20.0, 50.0, 1.5], [20.0, 50.0, 1.5]]
    diverse_focuses = [[20.0, 50.0, 1.5], [30.0, 75.0, 1.5]]

    assert (
        irs_deployment._joint_focus_assignment_score(metrics, "maximize_coverage", diverse_focuses)
        > irs_deployment._joint_focus_assignment_score(metrics, "maximize_coverage", duplicate_focuses)
    )


def test_irs_worst_power_focus_options_include_weak_target_edges() -> None:
    x_axis = np.asarray([0.0, 1.0, 2.0])
    y_axis = np.asarray([0.0, 1.0, 2.0])
    xx, yy = np.meshgrid(x_axis, y_axis)
    baseline = np.full((3, 3), -91.0)
    baseline[2, 0] = -100.0
    baseline[0, 2] = -99.0
    baseline[2, 2] = -98.0
    target_mask = np.ones((3, 3), dtype=bool)
    second_hop = np.zeros((3, 3), dtype=float)
    direct_visible = np.ones((3, 3), dtype=bool)

    worst_options = irs_deployment._candidate_focus_options(
        xx,
        yy,
        baseline,
        target_mask,
        -90.0,
        second_hop,
        direct_visible,
        compute_budget="fast",
        objective="maximize_worst_power",
    )
    coverage_options = irs_deployment._candidate_focus_options(
        xx,
        yy,
        baseline,
        target_mask,
        -90.0,
        second_hop,
        direct_visible,
        compute_budget="fast",
        objective="maximize_coverage",
    )

    assert any(strategy == "weak_right_edge" and x == pytest.approx(2.0) and y == pytest.approx(0.0) for x, y, strategy in worst_options)
    assert not any(strategy.startswith("weak_") for _, _, strategy in coverage_options)


def test_irs_regional_phase_discrete_quantizes_continuous_design() -> None:
    elements = np.asarray(
        [
            [0.0, -0.05, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.05, 1.0],
        ],
        dtype=float,
    )
    tx = [-2.0, 0.0, 1.0]
    focus = [4.0, 0.0, 1.0]
    targets = [[4.0, -1.0, 1.0], [4.0, 1.0, 1.0]]
    weights = [0.75, 0.25]
    continuous_plan = {"irs": {"phase_mode": "continuous", "phase_levels": 4}}
    discrete_plan = {"irs": {"phase_mode": "discrete", "phase_levels": 4}}

    continuous = irs_deployment._irs_phase_shifts(
        continuous_plan,
        elements,
        tx,
        focus,
        0.1,
        phase_targets=targets,
        phase_weights=weights,
    )
    discrete = irs_deployment._irs_phase_shifts(
        discrete_plan,
        elements,
        tx,
        focus,
        0.1,
        phase_targets=targets,
        phase_weights=weights,
    )
    step = 2.0 * np.pi / 4

    assert np.allclose(discrete, np.mod(np.round(continuous / step) * step, 2.0 * np.pi))


def test_irs_worst_power_phase_options_include_regional_weak_blend() -> None:
    x_axis = np.asarray([0.0, 1.0, 2.0, 3.0])
    y_axis = np.asarray([0.0, 1.0, 2.0])
    xx, yy = np.meshgrid(x_axis, y_axis)
    baseline = np.full((3, 4), -88.0)
    baseline[0, 3] = -101.0
    baseline[2, 3] = -99.0
    baseline[1, 0] = -98.0
    target_mask = np.ones((3, 4), dtype=bool)
    second_hop = np.zeros((3, 4), dtype=float)
    direct_visible = np.ones((3, 4), dtype=bool)

    options = irs_deployment._candidate_phase_options(
        xx,
        yy,
        baseline,
        target_mask,
        -90.0,
        second_hop,
        direct_visible,
        compute_budget="quality",
        objective="maximize_worst_power",
        receiver_z=1.5,
    )

    regional = [option for option in options if option["phase_design"].startswith("regional")]
    assert regional
    assert any(option["phase_control_point_count"] > 1 for option in regional)
    assert any(
        any(point[0] == pytest.approx(3.0) for point in option["phase_targets"])
        for option in regional
    )
