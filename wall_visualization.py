from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import candidate_modules
import ckm_sionna as ckm


def render_wall_index(payload: dict[str, Any]) -> dict[str, Any]:
    scene_id = str(payload.get("scene", ""))
    if not ckm.scene_exists(scene_id):
        raise ckm.RenderError("Unknown scene", scene_id)

    scene_payload = ckm.get_scene_payload(scene_id)
    plane_height = ckm._num(
        payload.get("plane_height", scene_payload["defaults"]["map_center"][2]),
        "plane_height",
    )
    ckm._validate_plane_height(plane_height, scene_payload["bounds"])

    params = ckm._structure_params(scene_payload, plane_height)
    walls = candidate_modules.describe_walls(scene_payload, plane_height)
    selected_filters = candidate_modules._normalize_label_filters(
        payload.get("selected_walls", payload.get("allowed_labels", []))
    )
    structure_filters = candidate_modules._normalize_label_filters(
        payload.get("selected_structures", payload.get("allowed_structures", []))
    )
    selected_codes = {
        wall["wall_code"]
        for wall in walls
        if selected_filters and candidate_modules._wall_matches_label_filter(wall, selected_filters)
    }
    selected_structure_codes = {
        wall["wall_code"]
        for wall in walls
        if structure_filters and str(wall.get("label", "")).strip().lower() in structure_filters
    }
    highlight_codes = selected_codes if selected_filters else selected_structure_codes
    image = _plot_wall_index_map(scene_payload, plane_height, params, walls, highlight_codes)
    structure_source, structure_warning = ckm._structure_source(scene_id, plane_height)

    return {
        "mode": f"{structure_source}-wall-index",
        "warning": structure_warning or scene_payload["warning"],
        "image": image,
        "plane_height": plane_height,
        "scene": scene_payload,
        "wall_count": len(walls),
        "selected_wall_codes": sorted(selected_codes),
        "selected_structure_wall_codes": sorted(selected_structure_codes),
        "walls": [_wall_summary(wall) for wall in walls],
    }


def _plot_wall_index_map(
    scene_payload: dict[str, Any],
    plane_height: float,
    params: dict[str, Any],
    walls: list[dict[str, Any]],
    selected_codes: set[str],
) -> str:
    fig, axis = plt.subplots(figsize=(9.2, 6.8), dpi=150)
    ckm._draw_structure_base(axis, params, scene_payload, plane_height)
    axis.set_title(f"Wall index map (z={plane_height:.2f} m)", fontsize=12, pad=10)
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.grid(color="#94a3b8", alpha=0.22, linewidth=0.7)

    for wall in walls:
        selected = wall["wall_code"] in selected_codes
        color = "#f59e0b" if selected else "#2563eb"
        for segment in wall.get("sample_segments") or [wall["segment"]]:
            x0, y0, x1, y1 = [float(value) for value in segment]
            axis.plot(
                [x0, x1],
                [y0, y1],
                color=color,
                linewidth=3.1 if selected else 1.9,
                alpha=0.95 if selected else 0.82,
                solid_capstyle="round",
                zorder=7 if selected else 6,
            )
        center = np.asarray(wall["center"], dtype=float)
        axis.text(
            float(center[0]),
            float(center[1]),
            wall["wall_code"],
            ha="center",
            va="center",
            fontsize=7.2,
            color="#111827",
            fontweight="bold" if selected else "normal",
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "#fff7ed" if selected else "#ffffff",
                "edgecolor": color,
                "linewidth": 0.8,
                "alpha": 0.88,
            },
            zorder=8,
        )

    fig.tight_layout()
    return ckm._fig_to_data_uri(fig)


def _wall_summary(wall: dict[str, Any]) -> dict[str, Any]:
    return {
        "wall_code": wall["wall_code"],
        "wall_id": wall["wall_id"],
        "display_name": wall["display_name"],
        "label": wall["label"],
        "category": wall["category"],
        "material": wall["material"],
        "side": wall["side"],
        "side_label": wall.get("side_label", wall["side"]),
        "center": wall["center"],
        "segment": wall["segment"],
        "sample_segments": wall.get("sample_segments", [wall["segment"]]),
        "sample_segment_count": len(wall.get("sample_segments") or [wall["segment"]]),
        "extent": wall["extent"],
        "length": wall["length"],
    }
