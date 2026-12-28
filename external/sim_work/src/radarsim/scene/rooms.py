"""Parametric target-room generators: bedroom, living room, and hospital single room."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from typing import Any

from radarsim.config import (
    InitialActorConfig,
    MaterialDatabase,
    OpeningConfig,
    RadarMountConfig,
    RoomConfig,
    SceneConfig,
    SceneObjectConfig,
)
from radarsim.rng import make_generator
from radarsim.scene.geometry import OrientedBox, boresight_from_yaw_tilt
from radarsim.scene.model import Scene, build_scene
from radarsim.scene.validation import check_floor_reachability_bfs, validate_scene_geometry

ROOM_ARCHETYPES: tuple[str, ...] = ("bedroom", "living_room", "hospital_single_room")


def _compute_layout_hash(cfg: SceneConfig) -> str:
    payload = {
        "scene_id": cfg.scene_id,
        "room": [cfg.room.width_x_m, cfg.room.depth_y_m, cfg.room.height_z_m],
        "radar": [list(cfg.radar.position_m), cfg.radar.yaw_rad, cfg.radar.tilt_down_deg, cfg.radar.wall],
        "objects": [
            [o.id, o.kind, list(o.position_m), list(o.dimensions_m), o.yaw_rad, o.material_id]
            for o in cfg.objects
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _make_radar_mount(
    room: RoomConfig,
    rng,
    base_radar: RadarMountConfig,
) -> RadarMountConfig:
    wall_choice = str(rng.choice(["y_min", "x_min", "x_max", "y_max"]))
    # Preserve RNG draw order so room/furniture/motion seeds stay identical to BEFORE
    _ = rng.uniform(10.0, 26.0)
    _ = rng.uniform(2.00, min(2.45, room.height_z_m - 0.20))
    tilt_deg = 0.0
    z_m = 1.53

    if wall_choice == "y_min":
        rx = round(float(rng.uniform(0.35 * room.width_x_m, 0.65 * room.width_x_m)), 3)
        ry = 0.08
        base_yaw = 0.0
    elif wall_choice == "y_max":
        rx = round(float(rng.uniform(0.35 * room.width_x_m, 0.65 * room.width_x_m)), 3)
        ry = round(room.depth_y_m - 0.08, 3)
        base_yaw = math.pi
    elif wall_choice == "x_min":
        rx = 0.08
        ry = round(float(rng.uniform(0.35 * room.depth_y_m, 0.65 * room.depth_y_m)), 3)
        base_yaw = 0.5 * math.pi  # boresight points +X into room
    else:
        rx = round(room.width_x_m - 0.08, 3)
        ry = round(float(rng.uniform(0.35 * room.depth_y_m, 0.65 * room.depth_y_m)), 3)
        base_yaw = -0.5 * math.pi  # boresight points -X into room

    yaw_rad = round(base_yaw + float(rng.uniform(-0.28, 0.28)), 4)
    return RadarMountConfig(
        id=base_radar.id,
        profile_id=base_radar.profile_id,
        mount_type="wall",
        position_m=(rx, ry, z_m),
        boresight_unit_vector_world=boresight_from_yaw_tilt(yaw_rad, tilt_deg),
        yaw_rad=yaw_rad,
        tilt_down_deg=tilt_deg,
        wall=wall_choice,
        notes=f"Randomized wall mount on {wall_choice}",
    )


def _sample_object(
    rng,
    obj_id: str,
    kind: str,
    dims: tuple[float, float, float],
    room: RoomConfig,
    material_id: str,
    component_materials: dict[str, str],
    allowed_yaws: tuple[float, ...],
    placed_boxes: list[OrientedBox],
    avoid_boxes: list[OrientedBox] = (),
    wall_margin: float = 0.06,
) -> SceneObjectConfig:
    dx, dy, dz = dims
    best_cfg: SceneObjectConfig | None = None
    best_box: OrientedBox | None = None
    for _ in range(32):
        yaw = float(allowed_yaws[int(rng.integers(0, len(allowed_yaws)))])
        eff_hx = 0.5 * (abs(dx * math.cos(yaw)) + abs(dy * math.sin(yaw)))
        eff_hy = 0.5 * (abs(dx * math.sin(yaw)) + abs(dy * math.cos(yaw)))
        cx_lo = wall_margin + eff_hx
        cx_hi = room.width_x_m - wall_margin - eff_hx
        cy_lo = wall_margin + eff_hy
        cy_hi = room.depth_y_m - wall_margin - eff_hy
        cx = float(rng.uniform(cx_lo, cx_hi)) if cx_lo <= cx_hi else 0.5 * room.width_x_m
        cy = float(rng.uniform(cy_lo, cy_hi)) if cy_lo <= cy_hi else 0.5 * room.depth_y_m
        pos = (round(cx - 0.5 * dx, 3), round(cy - 0.5 * dy, 3), 0.0)
        cand_box = OrientedBox.from_corner_and_dimensions(pos, dims, yaw_rad=yaw)
        cand_cfg = SceneObjectConfig(
            id=obj_id,
            kind=kind,
            position_m=pos,
            dimensions_m=dims,
            yaw_rad=yaw,
            material_id=material_id,
            component_materials=component_materials,
            collision_shape="oriented_box",
        )
        best_cfg, best_box = cand_cfg, cand_box
        if not cand_box.is_within_room(room.width_x_m, room.depth_y_m, room.height_z_m, wall_margin_m=wall_margin):
            continue
        if any(cand_box.intersects_box(pb, clearance_m=0.14) for pb in placed_boxes):
            continue
        if any(cand_box.intersects_box(ab, clearance_m=0.05) for ab in avoid_boxes):
            continue
        placed_boxes.append(cand_box)
        return cand_cfg

    assert best_cfg is not None and best_box is not None
    placed_boxes.append(best_box)
    return best_cfg


def generate_room_scene(
    room_type: str,
    seed: int,
    base_scene_config: SceneConfig,
    material_db: MaterialDatabase,
    *,
    max_attempts: int = 40,
) -> tuple[Scene, dict[str, Any]]:
    """Build and validate a seeded room (`bedroom`, `living_room`, or `hospital_single_room`)."""
    # Explicit opt-in only. Keep the default room mix and its RNG streams fixed.
    conference = room_type in ("conference", "conference_lane")
    if room_type not in ROOM_ARCHETYPES and not conference:
        raise ValueError(f"Unsupported room_type {room_type!r}; expected one of {ROOM_ARCHETYPES}")

    yaws = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
    last_reasons: tuple[str, ...] = ()

    for attempt in range(max_attempts):
        rng = make_generator(int(seed) + 7919 * attempt, f"room_gen_{room_type}")

        if conference:
            w, d, h, door_w = 4.0, 8.0, base_scene_config.room.height_z_m, 0.90
        elif room_type == "bedroom":
            w = round(float(rng.uniform(3.8, 5.2)), 2)
            d = round(float(rng.uniform(4.4, 5.8)), 2)
            h = round(float(rng.uniform(2.55, 3.00)), 2)
            door_w = 0.90
        elif room_type == "living_room":
            w = round(float(rng.uniform(4.4, 6.4)), 2)
            d = round(float(rng.uniform(4.6, 6.0)), 2)
            h = round(float(rng.uniform(2.60, 3.20)), 2)
            door_w = 0.95
        else:  # hospital_single_room
            w = round(float(rng.uniform(4.0, 5.5)), 2)
            d = round(float(rng.uniform(4.6, 5.9)), 2)
            h = round(float(rng.uniform(2.70, 3.10)), 2)
            door_w = 1.05

        room = replace(base_scene_config.room, width_x_m=w, depth_y_m=d, height_z_m=h)
        door_x = round(float(rng.uniform(0.8, max(0.9, w - 0.8))), 3)
        win_x = round(float(rng.uniform(1.0, max(1.1, w - 1.0))), 3)

        door_openings: list[OpeningConfig] = []
        for op in base_scene_config.openings:
            if op.kind == "door":
                door_openings.append(replace(op, center_m=(door_x, 0.0, op.center_m[2]), width_m=door_w))
            elif op.kind == "window":
                door_openings.append(replace(op, center_m=(win_x, d, op.center_m[2])))

        radar = _make_radar_mount(room, rng, base_scene_config.radar)
        if conference:
            radar = replace(radar, wall="y_min", position_m=(2.0, 0.08, 1.53),
                            yaw_rad=0.0, tilt_down_deg=0.0,
                            boresight_unit_vector_world=(0.0, 1.0, 0.0),
                            notes="Level tripod proxy. Exact placement unknown.")
        actor = InitialActorConfig(
            actor_id="person_01",
            avatar_asset_id="adult_male_default",
            start_position_m=(door_x, -0.75, 0.0),
            entry_target_m=(door_x, 0.55, 0.0),
        )

        board_mat = str(rng.choice(["wood", "chipboard", "mdf"]))
        placed_boxes: list[OrientedBox] = []
        dz_w = door_w + 1.00
        dz_d = door_w + 0.75
        door_zone = OrientedBox.from_corner_and_dimensions(
            (max(0.0, min(w - dz_w, door_x - 0.5 * dz_w)), 0.0, 0.0),
            (dz_w, dz_d, 2.20),
            0.0,
        )
        avoid = [door_zone]
        if room_type == "conference_lane":
            # Same longitudinal band for every activity. Keep a central aisle.
            y = round(float(rng.uniform(3.10, 3.70)) + .08, 3)
            objs = (
                SceneObjectConfig(id="bed_01", kind="bed", position_m=(2.50, y-.975, 0.),
                    dimensions_m=(1.40, 1.95, .58), yaw_rad=0., material_id=board_mat,
                    component_materials={"frame": board_mat, "mattress": "fabric"},
                    collision_shape="oriented_box"),
                SceneObjectConfig(id="chair_01", kind="chair", position_m=(.45, y-.25, 0.),
                    dimensions_m=(.50, .50, .90), yaw_rad=0., material_id=board_mat,
                    component_materials={"frame": board_mat, "seat": "fabric"},
                    collision_shape="oriented_box"),
            )
        elif room_type == "conference":
            objs = (
                _sample_object(rng, "bed_01", "bed", (1.40, 1.95, 0.58), room, board_mat, {"frame": board_mat, "mattress": "fabric"}, yaws, placed_boxes, avoid),
                _sample_object(rng, "chair_01", "chair", (0.50, 0.50, 0.90), room, board_mat, {"frame": board_mat, "seat": "fabric"}, yaws, placed_boxes, avoid),
            )
        elif room_type == "bedroom":
            objs = (
                _sample_object(rng, "bed_01", "bed", (1.40, 1.95, 0.58), room, board_mat, {"frame": board_mat, "mattress": "fabric"}, yaws, placed_boxes, avoid),
                _sample_object(rng, "wardrobe_01", "wardrobe", (0.65, 1.15, 2.05), room, board_mat, {}, yaws, placed_boxes, avoid),
                _sample_object(rng, "table_01", "table", (0.85, 0.55, 0.72), room, board_mat, {}, yaws, placed_boxes, avoid),
                _sample_object(rng, "chair_01", "chair", (0.50, 0.50, 0.90), room, board_mat, {"frame": board_mat, "seat": "fabric"}, yaws, placed_boxes, avoid),
            )
        elif room_type == "living_room":
            table_mat = str(rng.choice(["wood", "glass", "mdf"]))
            objs = (
                _sample_object(rng, "sofa_01", "sofa", (1.85, 0.88, 0.86), room, "fabric", {"frame": board_mat, "upholstery": "fabric"}, yaws, placed_boxes, avoid),
                _sample_object(rng, "table_01", "table", (1.10, 0.65, 0.46), room, table_mat, {"top": table_mat, "legs": "metal"}, yaws, placed_boxes, avoid),
                _sample_object(rng, "chair_01", "chair", (0.54, 0.54, 0.90), room, "fabric", {"frame": board_mat, "seat": "fabric"}, yaws, placed_boxes, avoid),
                _sample_object(rng, "wardrobe_01", "wardrobe", (1.40, 0.48, 0.78), room, board_mat, {}, yaws, placed_boxes, avoid),
            )
        else:  # hospital_single_room
            objs = (
                _sample_object(rng, "bed_01", "bed", (1.05, 2.05, 0.64), room, "metal", {"frame": "metal", "headboard": "mdf", "mattress": "fabric"}, yaws, placed_boxes, avoid),
                _sample_object(rng, "table_01", "table", (0.80, 0.46, 0.78), room, "mdf", {"top": "mdf", "legs": "metal"}, yaws, placed_boxes, avoid),
                _sample_object(rng, "chair_01", "chair", (0.55, 0.55, 0.92), room, "metal", {"frame": "metal", "seat": "fabric"}, yaws, placed_boxes, avoid),
                _sample_object(rng, "wardrobe_01", "wardrobe", (0.60, 0.95, 1.85), room, "mdf", {"carcass": "mdf", "doors": "metal"}, yaws, placed_boxes, avoid),
            )

        cfg = SceneConfig(
            schema_version=base_scene_config.schema_version,
            scene_id=f"{room_type}_s{seed}",
            units=base_scene_config.units,
            coordinate_frame=base_scene_config.coordinate_frame,
            room=room,
            openings=tuple(door_openings),
            objects=objs,
            radar=radar,
            initial_actor=actor,
        )
        scene = build_scene(cfg, material_db)
        report = validate_scene_geometry(scene, min_object_clearance_m=0.12, wall_margin_m=0.05)
        if report.valid:
            reach_ok, reach_frac, reach_reasons = check_floor_reachability_bfs(scene)
            if not reach_ok:
                last_reasons = reach_reasons
                continue
            meta = {
                "room_type": room_type,
                "room_layout_hash": _compute_layout_hash(cfg),
                "dimensions_m": [w, d, h],
                "radar_mount": {
                    "wall": radar.wall,
                    "position_m": list(radar.position_m),
                    "yaw_rad": radar.yaw_rad,
                    "tilt_down_deg": radar.tilt_down_deg,
                },
                "furniture_count": len(objs),
                "bfs_reachable_fraction": round(reach_frac, 4),
            }
            return scene, meta
        last_reasons = report.reasons

    raise RuntimeError(
        f"Failed to generate valid {room_type} scene after {max_attempts} attempts: {last_reasons}"
    )
