"""Targeted 10+ activity scenario generator supporting empty rooms, hard negatives, falls, two people, and small moving objects."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Sequence

import numpy as np

from radarsim.config import MotionConfig
from radarsim.motion.avatar import AVATAR_ASSET_ID
from radarsim.motion.kinematics import (
    MotionSequenceValidationError,
    check_body_capsule_collisions_structured,
    derive_furniture_contact_allowances,
    standing_pose,
    validate_motion_sequence_collisions,
)
from radarsim.motion.navigation import AStarNavigator, FurnitureInteractionSpot
from radarsim.motion.scenario import (
    MotionGenerationError,
    _MotionBuilder,
    _find_safe_fall_spot,
    _yaw_from_delta,
)
from radarsim.motion.types import FALL_STYLES, MotionFrame, MotionSequence
from radarsim.rf.clutter import WeakMoverClutter
from radarsim.rf.types import PointTarget
from radarsim.rng import make_generator
from radarsim.scene import Scene

SCENARIO_TYPES: tuple[str, ...] = (
    "empty_room",
    "standing",
    "walking",
    "sitting_slow",
    "sitting_fast",
    "lying_down",
    "bending",
    "kneeling",
    "falls",
    "two_people",
    "small_moving_object",
)


@dataclass(frozen=True)
class ScenarioEpisode:
    """Reproducible multi-actor / empty / small-mover scenario trajectory with per-frame labels."""

    scenario_type: str
    seed: int
    config_hash: str
    radar_fps_hz: float
    timestamps_s: list[float]
    per_frame_activity: list[str]
    actor_sequences: tuple[MotionSequence, ...]
    small_mover: WeakMoverClutter | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def motion_frames_at_step(self, step_idx: int) -> list[MotionFrame]:
        t_s = self.timestamps_s[step_idx]
        return [seq.frame_at_time(t_s) for seq in self.actor_sequences]

    def extra_targets_at_step(self, step_idx: int) -> list[PointTarget]:
        if self.small_mover is None:
            return []
        return self.small_mover.targets_at_time(self.timestamps_s[step_idx])


def _sample_free_xy(
    free_pts: list[tuple[float, float]],
    rng: np.random.Generator,
    *,
    min_dist_from: tuple[float, float] | None = None,
    min_dist_m: float = 0.8,
) -> tuple[float, float]:
    order = rng.permutation(len(free_pts))
    for idx in order:
        cand = free_pts[int(idx)]
        if min_dist_from is not None:
            if math.hypot(cand[0] - min_dist_from[0], cand[1] - min_dist_from[1]) < min_dist_m:
                continue
        return cand
    return free_pts[int(order[0])]


def _build_single_actor_sequence(
    scene: Scene,
    motion_config: MotionConfig,
    scenario_type: str,
    seed: int,
    *,
    actor_id: str,
    target_duration_s: float,
    avoid_xy: tuple[float, float] | None = None,
    max_retries: int = 16,
) -> tuple[MotionSequence, dict[str, Any]]:
    navigator = AStarNavigator(scene)
    free_pts = navigator.free_cells_xy(min_wall_margin_m=0.45)
    if not free_pts:
        free_pts = navigator.free_cells_xy()
    if not free_pts:
        raise MotionGenerationError(attempts=1, failure_reasons=["Scene has zero free walkable points."])

    def _spot_is_clear(sp: FurnitureInteractionSpot) -> bool:
        ax, ay = sp.approach_xy_m
        return navigator.clear_of_leaf(ax, ay, 0.45) and scene.is_point_free_2d(ax, ay, radius_m=0.22)

    sit_spots: list[FurnitureInteractionSpot] = []
    lie_spots: list[FurnitureInteractionSpot] = []
    for obj in scene.objects:
        if obj.kind in ("chair", "sofa", "bed"):
            sp = navigator.find_furniture_interaction(obj, mode="sit")
            if sp is not None and _spot_is_clear(sp):
                sit_spots.append(sp)
        if obj.kind in ("bed", "sofa"):
            lp = navigator.find_furniture_interaction(obj, mode="lie")
            if lp is not None and _spot_is_clear(lp):
                lie_spots.append(lp)

    lying = scenario_type == "lying_down"
    lane = scene.scene_id.startswith("conference_lane_s")
    if lane and scenario_type in ("sitting_fast", "sitting_slow"):
        chairs = {obj.object_id for obj in scene.objects if obj.kind == "chair"}
        sit_spots = [spot for spot in sit_spots if spot.object_id in chairs]
        if not sit_spots:
            raise MotionGenerationError(attempts=0, failure_reasons=["no clear chair approach"])
    recovery_spots = list(lie_spots)
    if lying:
        # A clear approach center does not guarantee space for the foot sweep.
        # Consider each other side, then move along the edge by one body clearance.
        for shift in (0.0, navigator.total_clearance_m, -navigator.total_clearance_m):
            for obj in scene.objects:
                if obj.kind not in ("bed", "sofa"):
                    continue
                for side in range(4):
                    alt = navigator.find_furniture_interaction(
                        obj, mode="lie", approach_side=side, along_edge_m=shift,
                    )
                    if alt is not None and _spot_is_clear(alt) and alt not in recovery_spots:
                        recovery_spots.append(alt)
    if lying and not recovery_spots:
        raise MotionGenerationError(attempts=0, failure_reasons=["lying_down: no clear bed or sofa approach"])
    # Retain the original candidate order. Only exhausted lying requests get
    # an edge-start recovery. An approach or a clipped sit is not a lie.
    attempts = max_retries + (len(recovery_spots) if lying else 0)
    last_err = "unknown"
    for attempt in range(attempts):
        recover = attempt >= max_retries
        if lying and not recover and not lie_spots:
            continue
        a_seed = int(seed) + 7919 * attempt
        rng = make_generator(a_seed, f"sc_{scenario_type}_{actor_id}")
        height_m = round(float(rng.uniform(*motion_config.actor.height_m_range)), 4)
        body_scale = round(float(rng.uniform(*motion_config.actor.body_scale_range)), 4)
        speed_mps = round(float(rng.uniform(*motion_config.motion.walking_speed_mps_range)), 4)
        if scenario_type in ("bending", "kneeling", "falls"):
            # Pick a spacious open-floor cell with extra clearance before stooping/falling
            open_pts = [
                p for p in free_pts if scene.is_point_free_2d(p[0], p[1], radius_m=0.65)
            ] or free_pts
            start_xy = _sample_free_xy(open_pts, rng, min_dist_from=avoid_xy, min_dist_m=1.1)
        else:
            start_xy = _sample_free_xy(free_pts, rng, min_dist_from=avoid_xy, min_dist_m=1.1)
        yaw = round(float(rng.uniform(-math.pi, math.pi)), 4)
        if recover:
            spot = recovery_spots[attempt - max_retries]
            start_xy = spot.approach_xy_m
            yaw = spot.approach_yaw_rad
        init_pose = standing_pose(start_xy[0], start_xy[1], yaw, height_m)

        builder = _MotionBuilder(
            scene=scene,
            sample_rate_hz=motion_config.actor.motion_sample_rate_hz,
            actor_id=actor_id,
            avatar_asset_id=AVATAR_ASSET_ID,
            scenario_mode=scenario_type,
            height_m=height_m,
            body_scale=body_scale,
            initial_pose=init_pose,
        )
        builder.append_frame(init_pose, action_label="stand" if scenario_type == "standing" else scenario_type)

        def _walk_to(dst: tuple[float, float], label: str = "walk") -> bool:
            cur = (builder.pose.root_x_m, builder.pose.root_y_m)
            path = navigator.plan_path(cur, dst)
            if path is None or len(path) < 2:
                return False
            builder.emit_walk_along_path(path, speed_mps, action_label=label)
            return True

        def _face_open() -> None:
            cx, cy = builder.pose.root_x_m, builder.pose.root_y_m
            cur_y = builder.pose.root_yaw_rad
            for k in range(8):
                cand_y = cur_y + k * math.pi / 4.0
                ahead = (cx - 0.9 * math.sin(cand_y), cy + 0.9 * math.cos(cand_y))
                if navigator.is_segment_clear((cx, cy), ahead, clearance_m=0.45):
                    if k > 0:
                        builder.emit_turn(math.atan2(math.sin(cand_y), math.cos(cand_y)), 1.8)
                    return

        if scenario_type == "standing":
            builder.emit_pause(max(0.5, target_duration_s))
            # Relabel pause frames as standing
            builder.frames = [
                MotionFrame(**{**f.__dict__, "action_label": "standing"}) for f in builder.frames
            ]

        elif scenario_type == "walking":
            for _ in range(4):
                if len(builder.frames) / builder.sample_rate_hz >= target_duration_s:
                    break
                cur = (builder.pose.root_x_m, builder.pose.root_y_m)
                dst = _sample_free_xy(free_pts, rng, min_dist_from=cur, min_dist_m=0.9)
                if not _walk_to(dst, "walking"):
                    builder.emit_pause(0.4)

        elif scenario_type in ("sitting_slow", "sitting_fast"):
            quick = scenario_type == "sitting_fast"
            if sit_spots:
                spot = sit_spots[int(rng.integers(0, len(sit_spots)))]
                reached = _walk_to(spot.approach_xy_m, "walking")
                if lane and not reached and math.dist(start_xy, spot.approach_xy_m) > .25:
                    last_err = "unreachable chair"
                    continue
                builder.emit_sit_and_stand(
                    spot,
                    max(0.8, target_duration_s - 2.0),
                    sit_label=scenario_type,
                    is_hard_negative=quick,
                    quick=quick,
                )
            else:
                builder.emit_pause(max(0.5, target_duration_s))

        elif scenario_type == "lying_down":
            if recover:
                # The approach normal points outwards. Seat just inside that
                # same edge rather than using an unrelated chair approach.
                dx, dy = -math.sin(yaw), math.cos(yaw)
                inset = navigator.total_clearance_m + 0.14 + 0.10
                edge = (start_xy[0] - dx * inset, start_xy[1] - dy * inset)
                builder.emit_lie_or_sleep(
                    spot, max(1.0, target_duration_s - 2.0), action_label="lying_down",
                    edge_seat_xy=edge, lift_before_pivot=True,
                )
            else:
                spot = lie_spots[int(rng.integers(0, len(lie_spots)))]
                edge = (
                    next((s.seat_or_lie_xy_m for s in sit_spots if s.object_id == spot.object_id), None)
                    if attempt % 2 == 0
                    else None
                )
                if _walk_to(spot.approach_xy_m, "walking") or (
                    math.hypot(builder.pose.root_x_m - spot.approach_xy_m[0], builder.pose.root_y_m - spot.approach_xy_m[1]) < 0.25
                ):
                    builder.emit_lie_or_sleep(
                        spot,
                        max(1.0, target_duration_s - 2.0),
                        action_label="lying_down",
                        is_hard_negative=True,
                        with_roll=False,
                        edge_seat_xy=edge,
                    )
                else:
                    last_err = "unreachable bed or sofa"
                    continue

        elif scenario_type == "bending":
            _face_open()
            builder.emit_bend_or_pickup(action_label="bending", is_hard_negative=True, hold_s=0.6)
            rem = max(0.2, target_duration_s - len(builder.frames) / builder.sample_rate_hz)
            if rem > 0.2:
                builder.emit_pause(rem)

        elif scenario_type == "kneeling":
            _face_open()
            builder.emit_kneel(action_label="kneeling", is_hard_negative=True, hold_s=0.8)
            rem = max(0.2, target_duration_s - len(builder.frames) / builder.sample_rate_hz)
            if rem > 0.2:
                builder.emit_pause(rem)

        elif scenario_type == "falls":
            f_style = str(FALL_STYLES[int(rng.integers(0, len(FALL_STYLES)))])
            side_sign = 1.0 if float(rng.random()) < 0.5 else -1.0
            safe_xy, safe_yaw = _find_safe_fall_spot(
                navigator,
                scene,
                (builder.pose.root_x_m, builder.pose.root_y_m),
                rng,
                rng,
                height_m=height_m,
                body_scale=body_scale,
                fall_style=f_style,
                side_sign=side_sign,
            )
            reached = _walk_to(safe_xy, "walking")
            if lane and not reached and math.dist(start_xy, safe_xy) > .25:
                last_err = "unreachable aisle"
                continue
            descent_s = float(rng.uniform(*motion_config.motion.fall_duration_s_range))
            builder.emit_fall(
                fall_style=f_style,
                fall_event_id=f"fall_{a_seed}",
                fall_yaw_rad=safe_yaw,
                descent_duration_s=descent_s,
                recover=False,
                side_sign=side_sign,
            )

        elif scenario_type == "two_people":
            # Actor walks cleanly along open floor waypoints
            for _ in range(4):
                if len(builder.frames) / builder.sample_rate_hz >= target_duration_s:
                    break
                cur = (builder.pose.root_x_m, builder.pose.root_y_m)
                dst = _sample_free_xy(free_pts, rng, min_dist_from=cur, min_dist_m=0.9)
                if not _walk_to(dst, "two_people"):
                    builder.emit_pause(0.4)

        # Ensure minimum length
        if len(builder.frames) < 2:
            builder.emit_pause(max(0.5, target_duration_s))

        max_f = max(2, int(round(target_duration_s * builder.sample_rate_hz)) + 1)
        frames = builder.frames[:max_f]
        clip_start = 0

        if lying:
            held = 0
            for f in (builder.frames if recover else frames):
                supported = (
                    f.action_label == "lying_down"
                    and abs(f.joints_m["head"][2] - f.joints_m["pelvis"][2]) < 0.18
                    and any(c.intentional and c.body_part == "pelvis" and c.contact_id == spot.object_id
                            for c in f.contacts)
                )
                held = held + 1 if supported else 0
                if held >= builder.sample_rate_hz and f.frame_id < max_f - 1:
                    break
                if recover and held >= builder.sample_rate_hz + 1:
                    # Preserve the transition speed for short requests. Validate
                    # the full lead-in and hold even for subsecond exports.
                    frames = builder.frames[:f.frame_id + 1]
                    clip_start = len(frames) - max_f
                    break
            else:
                last_err = "less than one second of supported recline"
                continue
            # Early rejection only. Every survivor still goes through the
            # unchanged complete static and swept collision validator.
            if any(
                not event.intentional
                for f in frames[::10] if f.action_phase == "contact"
                for event in check_body_capsule_collisions_structured(
                    f.body_capsules, scene, furniture_allowances=derive_furniture_contact_allowances(f),
                    action_label=f.action_label, action_phase=f.action_phase, frame_index=f.frame_id,
                )
            ):
                last_err = "collision during lying transition"
                continue

        seq = MotionSequence(
            seed=a_seed,
            scenario_mode=scenario_type,
            sample_rate_hz=motion_config.actor.motion_sample_rate_hz,
            actor_id=actor_id,
            avatar_asset_id=AVATAR_ASSET_ID,
            height_m=height_m,
            body_scale=body_scale,
            frames=frames,
            events=builder.events,
            seed_map={"scenario": a_seed},
            fall_events=builder.fall_events,
        )
        try:
            cols = validate_motion_sequence_collisions(seq, scene)
        except MotionSequenceValidationError as exc:
            last_err = str(exc)
            continue
        if cols:
            last_err = f"{cols[0].collision_type} at frame {cols[0].frame_index}"
            continue

        if clip_start:
            frames = [replace(f, frame_id=j, sim_time_s=round(j / builder.sample_rate_hz, 6))
                      for j, f in enumerate(frames[clip_start:])]
            event = replace(seq.events[-1], start_frame=0, start_time_s=0.0,
                            end_frame=len(frames) - 1, end_time_s=frames[-1].sim_time_s)
            seq = replace(seq, frames=frames, events=[event])
            start_xy = frames[0].root_position_m[:2]
            yaw = frames[0].root_yaw_rad

        meta = {
            "actor_id": actor_id,
            "height_m": height_m,
            "body_scale": body_scale,
            "walk_speed_mps": speed_mps,
            "initial_heading_rad": yaw,
            "start_xy_m": [round(start_xy[0], 3), round(start_xy[1], 3)],
        }
        return seq, meta

    raise MotionGenerationError(attempts=attempts, failure_reasons=[f"Scenario {scenario_type} failed: {last_err}"])


def generate_scenario_episode(
    scene: Scene,
    motion_config: MotionConfig,
    scenario_type: str,
    seed: int,
    *,
    config_hash: str = "unhashed",
    radar_fps_hz: float = 20.0,
    target_duration_s: float = 4.0,
) -> ScenarioEpisode:
    """Generate a reproducible episode for any of the 10+ required scenario classes."""
    if scenario_type not in SCENARIO_TYPES:
        raise ValueError(f"Unknown scenario_type {scenario_type!r}; expected {SCENARIO_TYPES}")

    dt_radar = 1.0 / radar_fps_hz
    n_radar = max(2, int(round(target_duration_s * radar_fps_hz)))
    timestamps = [round(i * dt_radar, 6) for i in range(n_radar)]

    if scenario_type == "empty_room":
        return ScenarioEpisode(
            scenario_type="empty_room",
            seed=int(seed),
            config_hash=config_hash,
            radar_fps_hz=radar_fps_hz,
            timestamps_s=timestamps,
            per_frame_activity=["empty_room"] * n_radar,
            actor_sequences=(),
            small_mover=None,
            metadata={"actors": []},
        )

    if scenario_type == "small_moving_object":
        rng = make_generator(int(seed), "small_moving_object")
        nav = AStarNavigator(scene)
        free_pts = nav.free_cells_xy(min_wall_margin_m=0.45) or nav.free_cells_xy()
        sx, sy = free_pts[int(rng.integers(0, len(free_pts)))] if free_pts else (0.5 * scene.width_x_m, 0.5 * scene.depth_y_m)
        spd = round(float(rng.uniform(0.20, 0.45)), 3)
        hdg = round(float(rng.uniform(-math.pi, math.pi)), 4)
        mover = WeakMoverClutter(
            start_xy=(sx, sy),
            bounds_xy=(0.4, max(0.6, scene.width_x_m - 0.4), 0.4, max(0.6, scene.depth_y_m - 0.4)),
            velocity_xy=(spd * math.cos(hdg), spd * math.sin(hdg)),
            z_m=0.14,
            rcs_m2=0.008,
            target_id="small_moving_object_01",
        )
        return ScenarioEpisode(
            scenario_type="small_moving_object",
            seed=int(seed),
            config_hash=config_hash,
            radar_fps_hz=radar_fps_hz,
            timestamps_s=timestamps,
            per_frame_activity=["small_moving_object"] * n_radar,
            actor_sequences=(),
            small_mover=mover,
            metadata={"actors": [], "small_mover_speed_mps": spd, "small_mover_heading_rad": hdg},
        )

    if scenario_type == "two_people":
        seq1, meta1 = _build_single_actor_sequence(
            scene, motion_config, "two_people", int(seed), actor_id="person_01", target_duration_s=target_duration_s
        )
        start1 = (meta1["start_xy_m"][0], meta1["start_xy_m"][1])
        seq2, meta2 = _build_single_actor_sequence(
            scene,
            motion_config,
            "two_people",
            int(seed) + 997,
            actor_id="person_02",
            target_duration_s=target_duration_s,
            avoid_xy=start1,
        )
        eff_dur = min(seq1.duration_s, seq2.duration_s)
        n_r = max(2, int(math.floor(eff_dur * radar_fps_hz)) + 1)
        ts = [round(i * dt_radar, 6) for i in range(n_r)]
        return ScenarioEpisode(
            scenario_type="two_people",
            seed=int(seed),
            config_hash=config_hash,
            radar_fps_hz=radar_fps_hz,
            timestamps_s=ts,
            per_frame_activity=["two_people"] * n_r,
            actor_sequences=(seq1, seq2),
            small_mover=None,
            metadata={"actors": [meta1, meta2]},
        )

    # Single human scenario
    seq, meta = _build_single_actor_sequence(
        scene,
        motion_config,
        scenario_type,
        int(seed),
        actor_id=motion_config.actor.actor_id,
        target_duration_s=target_duration_s,
    )
    n_r = max(2, min(n_radar, int(math.floor(seq.duration_s * radar_fps_hz)) + 1))
    ts = [round(i * dt_radar, 6) for i in range(n_r)]
    labels = [seq.frame_at_time(t).action_label for t in ts]
    return ScenarioEpisode(
        scenario_type=scenario_type,
        seed=int(seed),
        config_hash=config_hash,
        radar_fps_hz=radar_fps_hz,
        timestamps_s=ts,
        per_frame_activity=labels,
        actor_sequences=(seq,),
        small_mover=None,
        metadata={"actors": [meta]},
    )
