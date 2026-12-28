"""17-joint human forward kinematics, 14-segment capsule proxies, and full-body collision checks.

All quantities use SI units (metres, radians, seconds) and the world coordinate
convention from ``INTERFACES.md`` (+X right, +Y forward into room, +Z up).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Collection, Mapping, Sequence

import numpy as np

from radarsim.motion.types import (
    BodyCapsule,
    ContactEvent,
    JOINT_NAMES,
    JOINT_PARENTS,
    MotionFrame,
    MotionSequence,
    Vec3,
)
from radarsim.scene import OrientedBox, Scene


@dataclass(frozen=True)
class PoseState:
    """Smoothly interpolatable parametric human pose."""

    root_x_m: float
    root_y_m: float
    root_yaw_rad: float
    pelvis_z_m: float
    pelvis_pitch_rad: float = 0.0
    pelvis_roll_rad: float = 0.0
    torso_pitch_rad: float = 0.0
    torso_roll_rad: float = 0.0
    head_pitch_rad: float = 0.0
    head_yaw_rad: float = 0.0
    left_hip_pitch_rad: float = 0.0
    left_knee_pitch_rad: float = 0.0
    right_hip_pitch_rad: float = 0.0
    right_knee_pitch_rad: float = 0.0
    left_shoulder_pitch_rad: float = 0.0
    left_shoulder_abduction_rad: float = 0.08
    left_elbow_pitch_rad: float = 0.12
    right_shoulder_pitch_rad: float = 0.0
    right_shoulder_abduction_rad: float = 0.08
    right_elbow_pitch_rad: float = 0.12
    leg_follow_pelvis: float = 0.0


@dataclass(frozen=True)
class FurnitureContactAllowance:
    """Narrow permission for intentional contact with one furniture object."""

    object_id: str
    action_labels: frozenset[str] = frozenset()
    action_phases: frozenset[str] | None = None
    capsule_ids: frozenset[str] | None = None
    surface_z_range_m: tuple[float, float] | None = None
    xy_center_m: Vec3 | None = None
    xy_radius_m: float = 0.12


@dataclass(frozen=True)
class CollisionEvent:
    """Structured static or swept collision/penetration diagnostic."""

    collision_type: str
    frame_index: int | None
    capsule_id: str
    obstacle_id: str
    world_point_m: Vec3
    interpolation_alpha: float | None = None
    penetration_m: float = 0.0
    intentional: bool = False
    action_label: str | None = None
    action_phase: str | None = None
    static_or_swept: str = "static"

    def to_dict(self) -> dict:
        return {
            "collision_type": self.collision_type,
            "static_or_swept": self.static_or_swept,
            "frame_index": self.frame_index,
            "capsule_id": self.capsule_id,
            "obstacle_id": self.obstacle_id,
            "world_point_m": list(self.world_point_m),
            "interpolation_alpha": self.interpolation_alpha,
            "penetration_m": round(float(self.penetration_m), 6),
            "intentional": self.intentional,
            "action_label": self.action_label,
            "action_phase": self.action_phase,
        }


class MotionSequenceValidationError(ValueError):
    """Raised when a sequence transition cannot be validated safely."""


def standing_pose(
    x_m: float,
    y_m: float,
    yaw_rad: float,
    height_m: float,
) -> PoseState:
    return PoseState(
        root_x_m=float(x_m),
        root_y_m=float(y_m),
        root_yaw_rad=float(yaw_rad),
        pelvis_z_m=0.530 * float(height_m),
    )


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def lerp_angle(a: float, b: float, alpha: float) -> float:
    diff = _wrap_angle(b - a)
    return _wrap_angle(a + alpha * diff)


def smoothstep(u: float) -> float:
    t = max(0.0, min(1.0, u))
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def interpolate_pose(a: PoseState, b: PoseState, alpha: float) -> PoseState:
    t = max(0.0, min(1.0, float(alpha)))
    inv = 1.0 - t
    return PoseState(
        root_x_m=inv * a.root_x_m + t * b.root_x_m,
        root_y_m=inv * a.root_y_m + t * b.root_y_m,
        root_yaw_rad=lerp_angle(a.root_yaw_rad, b.root_yaw_rad, t),
        pelvis_z_m=inv * a.pelvis_z_m + t * b.pelvis_z_m,
        pelvis_pitch_rad=inv * a.pelvis_pitch_rad + t * b.pelvis_pitch_rad,
        pelvis_roll_rad=inv * a.pelvis_roll_rad + t * b.pelvis_roll_rad,
        torso_pitch_rad=inv * a.torso_pitch_rad + t * b.torso_pitch_rad,
        torso_roll_rad=inv * a.torso_roll_rad + t * b.torso_roll_rad,
        head_pitch_rad=inv * a.head_pitch_rad + t * b.head_pitch_rad,
        head_yaw_rad=inv * a.head_yaw_rad + t * b.head_yaw_rad,
        left_hip_pitch_rad=inv * a.left_hip_pitch_rad + t * b.left_hip_pitch_rad,
        left_knee_pitch_rad=inv * a.left_knee_pitch_rad + t * b.left_knee_pitch_rad,
        right_hip_pitch_rad=inv * a.right_hip_pitch_rad + t * b.right_hip_pitch_rad,
        right_knee_pitch_rad=inv * a.right_knee_pitch_rad + t * b.right_knee_pitch_rad,
        left_shoulder_pitch_rad=inv * a.left_shoulder_pitch_rad + t * b.left_shoulder_pitch_rad,
        left_shoulder_abduction_rad=inv * a.left_shoulder_abduction_rad + t * b.left_shoulder_abduction_rad,
        left_elbow_pitch_rad=inv * a.left_elbow_pitch_rad + t * b.left_elbow_pitch_rad,
        right_shoulder_pitch_rad=inv * a.right_shoulder_pitch_rad + t * b.right_shoulder_pitch_rad,
        right_shoulder_abduction_rad=inv * a.right_shoulder_abduction_rad + t * b.right_shoulder_abduction_rad,
        right_elbow_pitch_rad=inv * a.right_elbow_pitch_rad + t * b.right_elbow_pitch_rad,
        leg_follow_pelvis=inv * a.leg_follow_pelvis + t * b.leg_follow_pelvis,
    )


def _rot_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def evaluate_joints(
    pose: PoseState,
    *,
    height_m: float,
    body_scale: float,
    floor_z_m: float = 0.0,
) -> dict[str, Vec3]:
    """Compute world-frame 3D coordinates [m] for all 17 ``INTERFACES.md`` joints.

    Coordinate convention: at ``yaw = 0``, actor faces ``+Y``, actor's right is
    ``+X``, and up is ``+Z``. Positive pitch tilts upper body forward toward ``+Y``.
    """
    h = float(height_m)
    s = (h / 1.78) * float(body_scale)

    # Segment lengths proportional to height
    l_spine = 0.105 * h
    l_chest = 0.140 * h
    l_neck = 0.070 * h
    l_head = 0.080 * h
    hip_half_w = 0.095 * s
    sh_half_w = 0.195 * s
    l_uarm = 0.178 * h
    l_farm = 0.155 * h
    l_thigh = 0.235 * h
    l_shin = 0.230 * h

    # Root yaw rotation: local +Y -> (-sin yaw, cos yaw, 0), local +X -> (cos yaw, sin yaw, 0)
    r_yaw = _rot_z(pose.root_yaw_rad)
    # Positive pitch tilts local +Z toward local +Y -> rotation around local +X by -pitch
    r_pelvis_local = _rot_y(pose.pelvis_roll_rad) @ _rot_x(-pose.pelvis_pitch_rad)
    r_pelvis = r_yaw @ r_pelvis_local

    r_torso_local = _rot_y(pose.torso_roll_rad) @ _rot_x(-pose.torso_pitch_rad)
    r_upper = r_pelvis @ r_torso_local
    r_head = r_upper @ _rot_z(pose.head_yaw_rad) @ _rot_x(-pose.head_pitch_rad)

    pelvis = np.array([pose.root_x_m, pose.root_y_m, pose.pelvis_z_m], dtype=np.float64)
    spine = pelvis + r_pelvis @ np.array([0.0, 0.0, l_spine])
    chest = spine + r_upper @ np.array([0.0, 0.0, l_chest])
    neck = chest + r_upper @ np.array([0.0, 0.0, l_neck])
    head = neck + r_head @ np.array([0.0, 0.01 * h, l_head])

    # Shoulders & Arms
    left_sh = chest + r_upper @ np.array([-sh_half_w, 0.0, 0.030 * h])
    right_sh = chest + r_upper @ np.array([sh_half_w, 0.0, 0.030 * h])

    def _arm_chain(
        sh_pos: np.ndarray,
        side_sign: float,  # -1 left, +1 right
        sh_pitch: float,
        sh_abd: float,
        el_pitch: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Pitch > 0 swings hanging arm forward (+Y) -> rotate (0,0,-1) around +X by +sh_pitch
        r_sh = r_upper @ _rot_x(sh_pitch) @ _rot_y(side_sign * sh_abd)
        elbow = sh_pos + r_sh @ np.array([0.0, 0.0, -l_uarm])
        r_el = r_sh @ _rot_x(el_pitch)
        wrist = elbow + r_el @ np.array([0.0, 0.0, -l_farm])
        return elbow, wrist

    left_el, left_wr = _arm_chain(
        left_sh,
        -1.0,
        pose.left_shoulder_pitch_rad,
        pose.left_shoulder_abduction_rad,
        pose.left_elbow_pitch_rad,
    )
    right_el, right_wr = _arm_chain(
        right_sh,
        +1.0,
        pose.right_shoulder_pitch_rad,
        pose.right_shoulder_abduction_rad,
        pose.right_elbow_pitch_rad,
    )

    # Legs (blend pelvis pitch/roll onto leg base frame via leg_follow_pelvis)
    r_leg_base = r_yaw @ _rot_y(pose.leg_follow_pelvis * pose.pelvis_roll_rad) @ _rot_x(
        -pose.leg_follow_pelvis * pose.pelvis_pitch_rad
    )
    left_hip = pelvis + r_pelvis @ np.array([-hip_half_w, 0.0, -0.015 * h])
    right_hip = pelvis + r_pelvis @ np.array([hip_half_w, 0.0, -0.015 * h])

    def _leg_chain(
        hip_pos: np.ndarray,
        hip_pitch: float,
        knee_pitch: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Hip pitch > 0 swings thigh forward (+Y); knee pitch > 0 bends shin backward (-Y)
        r_thigh = r_leg_base @ _rot_x(hip_pitch)
        knee = hip_pos + r_thigh @ np.array([0.0, 0.0, -l_thigh])
        r_shin = r_thigh @ _rot_x(-knee_pitch)
        ankle = knee + r_shin @ np.array([0.0, 0.0, -l_shin])
        return knee, ankle

    left_kn, left_an = _leg_chain(left_hip, pose.left_hip_pitch_rad, pose.left_knee_pitch_rad)
    right_kn, right_an = _leg_chain(right_hip, pose.right_hip_pitch_rad, pose.right_knee_pitch_rad)

    raw_joints: dict[str, np.ndarray] = {
        "pelvis": pelvis,
        "spine": spine,
        "chest": chest,
        "neck": neck,
        "head": head,
        "left_shoulder": left_sh,
        "left_elbow": left_el,
        "left_wrist": left_wr,
        "right_shoulder": right_sh,
        "right_elbow": right_el,
        "right_wrist": right_wr,
        "left_hip": left_hip,
        "left_knee": left_kn,
        "left_ankle": left_an,
        "right_hip": right_hip,
        "right_knee": right_kn,
        "right_ankle": right_an,
    }

    # Contact-aware floor clamping scaled by body_scale so wide ANSUR II torsos
    # never penetrate below floor_z_m during horizontal falls.
    s_clr = max(1.0, float(body_scale))
    joint_clearance = {
        "left_ankle": 0.050 * s_clr,
        "right_ankle": 0.050 * s_clr,
        "left_knee": 0.060 * s_clr,
        "right_knee": 0.060 * s_clr,
        "left_wrist": 0.045 * s_clr,
        "right_wrist": 0.045 * s_clr,
        "left_elbow": 0.050 * s_clr,
        "right_elbow": 0.050 * s_clr,
        "head": 0.095 * s_clr,
        "pelvis": 0.118 * s_clr,
        "spine": 0.125 * s_clr,
        "chest": 0.132 * s_clr,
    }
    lift = 0.0
    for jname, pos in raw_joints.items():
        min_allowed = floor_z_m + joint_clearance.get(jname, 0.055 * s_clr)
        deficit = min_allowed - float(pos[2])
        if deficit > lift:
            lift = deficit

    if lift > 0.0:
        shift = np.array([0.0, 0.0, lift], dtype=np.float64)
        for jname in raw_joints:
            raw_joints[jname] = raw_joints[jname] + shift

    return {
        name: (float(raw_joints[name][0]), float(raw_joints[name][1]), float(raw_joints[name][2]))
        for name in JOINT_NAMES
    }


def build_body_capsules(
    joints_m: Mapping[str, Vec3],
    *,
    body_scale: float = 1.0,
    root_yaw_rad: float = 0.0,
    prev_joints_m: Mapping[str, Vec3] | None = None,
    dt_s: float = 0.01,
) -> list[BodyCapsule]:
    """Construct 14 anatomical collision and RF-scattering capsule proxies from 17 joints."""
    s = float(body_scale)
    fwd_x = -math.sin(root_yaw_rad)
    fwd_y = math.cos(root_yaw_rad)

    def _toe(ankle: Vec3) -> Vec3:
        return (ankle[0] + 0.10 * s * fwd_x, ankle[1] + 0.10 * s * fwd_y, max(0.035, ankle[2] - 0.015))

    specs: list[tuple[str, Vec3, Vec3, float, str, float, str, str]] = [
        ("head", joints_m["neck"], joints_m["head"], 0.095 * s, "fabric", -18.0, "neck", "head"),
        ("neck", joints_m["chest"], joints_m["neck"], 0.058 * s, "human_clothing", -22.0, "chest", "neck"),
        ("upper_torso", joints_m["spine"], joints_m["chest"], 0.145 * s, "human_clothing", -10.5, "spine", "chest"),
        ("lower_torso", joints_m["pelvis"], joints_m["spine"], 0.132 * s, "human_clothing", -12.0, "pelvis", "spine"),
        ("left_upper_arm", joints_m["left_shoulder"], joints_m["left_elbow"], 0.052 * s, "human_clothing", -19.0, "left_shoulder", "left_elbow"),
        ("left_forearm", joints_m["left_elbow"], joints_m["left_wrist"], 0.042 * s, "human_clothing", -20.0, "left_elbow", "left_wrist"),
        ("right_upper_arm", joints_m["right_shoulder"], joints_m["right_elbow"], 0.052 * s, "human_clothing", -19.0, "right_shoulder", "right_elbow"),
        ("right_forearm", joints_m["right_elbow"], joints_m["right_wrist"], 0.042 * s, "human_clothing", -20.0, "right_elbow", "right_wrist"),
        ("left_thigh", joints_m["left_hip"], joints_m["left_knee"], 0.078 * s, "human_clothing", -15.0, "left_hip", "left_knee"),
        ("left_shin", joints_m["left_knee"], joints_m["left_ankle"], 0.056 * s, "human_clothing", -17.0, "left_knee", "left_ankle"),
        ("right_thigh", joints_m["right_hip"], joints_m["right_knee"], 0.078 * s, "human_clothing", -15.0, "right_hip", "right_knee"),
        ("right_shin", joints_m["right_knee"], joints_m["right_ankle"], 0.056 * s, "human_clothing", -17.0, "right_knee", "right_ankle"),
        ("left_foot", joints_m["left_ankle"], _toe(joints_m["left_ankle"]), 0.040 * s, "human_clothing", -21.0, "left_ankle", "left_ankle"),
        ("right_foot", joints_m["right_ankle"], _toe(joints_m["right_ankle"]), 0.040 * s, "human_clothing", -21.0, "right_ankle", "right_ankle"),
    ]

    capsules: list[BodyCapsule] = []
    inv_dt = (1.0 / dt_s) if (prev_joints_m is not None and dt_s > 0.0) else 0.0
    for seg_id, a, b, rad, mat_id, rcs_db, ja, jb in specs:
        if prev_joints_m is not None and inv_dt > 0.0:
            pa = prev_joints_m[ja]
            pb = prev_joints_m[jb]
            if ja == jb:
                # Single-joint-anchored segment (e.g. foot): use translational joint motion
                # so the static toe forward offset does not inject a constant +5 m/s artifact.
                ca_prev = pa
                ca_cur = joints_m[ja]
            else:
                ca_prev = (0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2]))
                ca_cur = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]))
            vel = (
                (ca_cur[0] - ca_prev[0]) * inv_dt,
                (ca_cur[1] - ca_prev[1]) * inv_dt,
                (ca_cur[2] - ca_prev[2]) * inv_dt,
            )
        else:
            vel = (0.0, 0.0, 0.0)
        capsules.append(
            BodyCapsule(
                segment_id=seg_id,
                a_m=a,
                b_m=b,
                radius_m=rad,
                material_id=mat_id,
                rcs_prior_dbsm=rcs_db,
                velocity_mps=vel,
                metadata={"joint_a": ja, "joint_b": jb},
            )
        )
    return capsules


def _point_in_doorway_passage(x: float, y: float, scene: Scene, margin_m: float = 0.02) -> bool:
    for door in scene.doors():
        s0, s1 = door.span_along_wall_m
        if door.wall == "y_min" and (s0 - margin_m <= x <= s1 + margin_m) and y <= 0.35:
            return True
        if door.wall == "y_max" and (s0 - margin_m <= x <= s1 + margin_m) and y >= scene.depth_y_m - 0.35:
            return True
        if door.wall == "x_min" and (s0 - margin_m <= y <= s1 + margin_m) and x <= 0.35:
            return True
        if door.wall == "x_max" and (s0 - margin_m <= y <= s1 + margin_m) and x >= scene.width_x_m - 0.35:
            return True
    return False


def check_body_capsule_collisions(
    capsules: Sequence[BodyCapsule],
    scene: Scene,
    *,
    allowed_furniture_ids: Collection[str] = (),
    allow_doorway_exterior: bool = False,
    penetration_tolerance_m: float = 0.035,
    furniture_allowances: Collection[FurnitureContactAllowance] = (),
    frame_index: int | None = None,
    action_label: str | None = None,
    action_phase: str | None = None,
) -> list[str]:
    """Check EVERY body capsule (not only joint centers) against floor, walls, and furniture.

    This compatibility wrapper preserves the existing list-of-strings result while
    structured callers should use ``check_body_capsule_collisions_structured``.
    """
    events = check_body_capsule_collisions_structured(
        capsules,
        scene,
        allowed_furniture_ids=allowed_furniture_ids,
        allow_doorway_exterior=allow_doorway_exterior,
        penetration_tolerance_m=penetration_tolerance_m,
        furniture_allowances=furniture_allowances,
        frame_index=frame_index,
        action_label=action_label,
        action_phase=action_phase,
    )
    return [
        _collision_event_to_legacy_string(event)
        for event in events
        if not event.intentional
    ]


def adaptive_capsule_samples(
    capsule: BodyCapsule,
    *,
    max_spacing_m: float = 0.025,
) -> list[Vec3]:
    """Sample a capsule segment at adaptive, bounded spatial intervals."""
    if not math.isfinite(max_spacing_m) or max_spacing_m <= 0.0:
        raise ValueError(f"max_spacing_m must be > 0, got {max_spacing_m}")
    if not math.isfinite(capsule.radius_m) or capsule.radius_m < 0.0:
        raise ValueError(f"capsule radius must be finite and >= 0, got {capsule.radius_m}")
    spacing_m = min(
        max_spacing_m,
        max(0.005, 0.5 * capsule.radius_m) if capsule.radius_m > 0.0 else max_spacing_m,
    )
    length_m = math.dist(capsule.a_m, capsule.b_m)
    count = max(2, int(math.ceil(length_m / spacing_m)) + 1)
    samples: list[Vec3] = []
    for k in range(count):
        u = k / (count - 1)
        samples.append(
            (
                (1.0 - u) * capsule.a_m[0] + u * capsule.b_m[0],
                (1.0 - u) * capsule.a_m[1] + u * capsule.b_m[1],
                (1.0 - u) * capsule.a_m[2] + u * capsule.b_m[2],
            )
        )
    return samples


def _furniture_allowance_applies(
    allowance: FurnitureContactAllowance,
    *,
    capsule: BodyCapsule,
    obj_id: str,
    px: float,
    py: float,
    pz: float,
    action_label: str | None,
    action_phase: str | None,
) -> bool:
    if allowance.object_id != obj_id:
        return False
    if allowance.action_labels and (action_label not in allowance.action_labels):
        return False
    if allowance.action_phases is not None and action_phase not in allowance.action_phases:
        return False
    if allowance.capsule_ids is not None and capsule.segment_id not in allowance.capsule_ids:
        return False
    if allowance.surface_z_range_m is not None:
        z0, z1 = allowance.surface_z_range_m
        if not (z0 <= pz <= z1):
            return False
    if allowance.xy_center_m is not None:
        dx = px - allowance.xy_center_m[0]
        dy = py - allowance.xy_center_m[1]
        if math.hypot(dx, dy) > allowance.xy_radius_m:
            return False
    return True


def _door_leaf_segments(scene: Scene) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    segments: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    for door in scene.doors():
        if str(getattr(door, "swing_direction", "")) != "inward":
            continue
        if float(getattr(door, "open_fraction", 0.0)) < 0.05:
            continue
        panel = getattr(door, "panel_surface", None)
        if panel is None:
            continue
        vertices = getattr(panel, "vertices_m", ())
        if len(vertices) < 2:
            continue
        a = (float(vertices[0][0]), float(vertices[0][1]))
        b = (float(vertices[1][0]), float(vertices[1][1]))
        segments.append((a, b, float(getattr(door, "height_m", scene.height_z_m))))
    return segments


def _point_segment_distance_2d(
    px: float,
    py: float,
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    ax, ay = a
    bx, by = b
    abx = bx - ax
    aby = by - ay
    den = abx * abx + aby * aby
    if den <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / den))
    nearest_x = ax + t * abx
    nearest_y = ay + t * aby
    return math.hypot(px - nearest_x, py - nearest_y)


def check_body_capsule_collisions_structured(
    capsules: Sequence[BodyCapsule],
    scene: Scene,
    *,
    allowed_furniture_ids: Collection[str] = (),
    allow_doorway_exterior: bool = False,
    penetration_tolerance_m: float = 0.035,
    furniture_allowances: Collection[FurnitureContactAllowance] = (),
    frame_index: int | None = None,
    action_label: str | None = None,
    action_phase: str | None = None,
) -> list[CollisionEvent]:
    """Return structured static collision diagnostics for every 100 Hz pose."""
    events: list[CollisionEvent] = []
    allowed_set = set(allowed_furniture_ids)
    allowances = tuple(furniture_allowances)
    door_segments = _door_leaf_segments(scene)

    for cap in capsules:
        eff_r = max(0.0, cap.radius_m - penetration_tolerance_m)
        for point_m in adaptive_capsule_samples(cap):
            px, py, pz = point_m

            floor_penetration = cap.radius_m - pz
            if floor_penetration > penetration_tolerance_m:
                events.append(
                    CollisionEvent(
                        collision_type="floor",
                        frame_index=frame_index,
                        capsule_id=cap.segment_id,
                        obstacle_id="floor",
                        world_point_m=point_m,
                        penetration_m=floor_penetration,
                        action_label=action_label,
                        action_phase=action_phase,
                    )
                )
                break

            ceiling_penetration = pz + cap.radius_m - scene.height_z_m
            if ceiling_penetration > penetration_tolerance_m:
                events.append(
                    CollisionEvent(
                        collision_type="ceiling",
                        frame_index=frame_index,
                        capsule_id=cap.segment_id,
                        obstacle_id="ceiling",
                        world_point_m=point_m,
                        penetration_m=ceiling_penetration,
                        action_label=action_label,
                        action_phase=action_phase,
                    )
                )
                break

            in_room = (
                eff_r <= px <= scene.width_x_m - eff_r
                and eff_r <= py <= scene.depth_y_m - eff_r
            )
            if not in_room:
                if not (allow_doorway_exterior and _point_in_doorway_passage(px, py, scene)):
                    penetration = 0.0
                    if px < eff_r:
                        penetration = cap.radius_m - px
                    elif px > scene.width_x_m - eff_r:
                        penetration = px + cap.radius_m - scene.width_x_m
                    elif py < eff_r:
                        penetration = cap.radius_m - py
                    elif py > scene.depth_y_m - eff_r:
                        penetration = py + cap.radius_m - scene.depth_y_m
                    events.append(
                        CollisionEvent(
                            collision_type="wall",
                            frame_index=frame_index,
                            capsule_id=cap.segment_id,
                            obstacle_id="room_boundary",
                            world_point_m=point_m,
                            penetration_m=penetration,
                            action_label=action_label,
                            action_phase=action_phase,
                        )
                    )
                    break

            for door_a, door_b, door_height in door_segments:
                vertical_distance = max(0.0, -pz, pz - door_height)
                distance = math.hypot(
                    _point_segment_distance_2d(px, py, door_a, door_b),
                    vertical_distance,
                )
                if distance < eff_r:
                    events.append(
                        CollisionEvent(
                            collision_type="door",
                            frame_index=frame_index,
                            capsule_id=cap.segment_id,
                            obstacle_id="door_leaf",
                            world_point_m=point_m,
                            penetration_m=max(0.0, cap.radius_m - distance),
                            action_label=action_label,
                            action_phase=action_phase,
                        )
                    )
                    break
            if events and events[-1].capsule_id == cap.segment_id and events[-1].collision_type == "door":
                break

            for obj in scene.objects:
                if obj.object_id in allowed_set:
                    continue
                vertical_distance = max(
                    0.0,
                    obj.box.z_min_m - pz,
                    pz - obj.box.z_max_m,
                )
                distance = math.hypot(
                    obj.box.distance_to_point_2d(px, py),
                    vertical_distance,
                )
                if distance < eff_r:
                    permitted = any(
                        _furniture_allowance_applies(
                            allowance,
                            capsule=cap,
                            obj_id=obj.object_id,
                            px=px,
                            py=py,
                            pz=pz,
                            action_label=action_label,
                            action_phase=action_phase,
                        )
                        for allowance in allowances
                    )
                    events.append(
                        CollisionEvent(
                            collision_type="furniture",
                            frame_index=frame_index,
                            capsule_id=cap.segment_id,
                            obstacle_id=obj.object_id,
                            world_point_m=point_m,
                            penetration_m=max(0.0, cap.radius_m - distance),
                            intentional=permitted,
                            action_label=action_label,
                            action_phase=action_phase,
                        )
                    )
                    if permitted:
                        continue
                    break
            if events:
                recent = events[-1]
                if (
                    recent.frame_index == frame_index
                    and recent.capsule_id == cap.segment_id
                    and recent.collision_type in ("floor", "ceiling", "wall", "door")
                ):
                    break
                if (
                    recent.frame_index == frame_index
                    and recent.capsule_id == cap.segment_id
                    and recent.collision_type == "furniture"
                    and not recent.intentional
                ):
                    break

    return events


def _collision_event_to_legacy_string(event: CollisionEvent) -> str:
    if event.collision_type == "floor":
        return f"Capsule '{event.capsule_id}' penetrates floor (z={event.world_point_m[2]:.3f} m)"
    if event.collision_type == "ceiling":
        return f"Capsule '{event.capsule_id}' penetrates ceiling (z={event.world_point_m[2]:.3f} m)"
    if event.collision_type == "wall":
        px, py, _ = event.world_point_m
        return f"Capsule '{event.capsule_id}' clips room wall at ({px:.2f}, {py:.2f})"
    if event.collision_type == "door":
        px, py, pz = event.world_point_m
        return f"Capsule '{event.capsule_id}' collides with door leaf at ({px:.2f}, {py:.2f}, {pz:.2f})"
    px, py, pz = event.world_point_m
    return (
        f"Capsule '{event.capsule_id}' collides with '{event.obstacle_id}' "
        f"at ({px:.2f}, {py:.2f}, {pz:.2f})"
    )


def derive_furniture_contact_allowances(
    frame: MotionFrame,
) -> tuple[FurnitureContactAllowance, ...]:
    """Derive narrow allowances from the frame's explicit furniture contacts."""
    allowances: list[FurnitureContactAllowance] = []

    for contact in frame.contacts:
        if contact.surface_kind != "furniture" or not contact.intentional:
            continue
        if contact.body_part == "pelvis":
            capsule_ids = frozenset(("lower_torso", "left_thigh", "right_thigh"))
        elif contact.body_part == "left_hip":
            capsule_ids = frozenset(("lower_torso", "left_thigh"))
        elif contact.body_part == "right_hip":
            capsule_ids = frozenset(("lower_torso", "right_thigh"))
        elif contact.body_part == "left_knee":
            capsule_ids = frozenset(("left_thigh", "left_shin"))
        elif contact.body_part == "right_knee":
            capsule_ids = frozenset(("right_thigh", "right_shin"))
        elif contact.body_part in ("left_foot", "right_foot"):
            capsule_ids = frozenset((contact.body_part,))
        elif contact.body_part in ("chest", "torso", "spine"):
            capsule_ids = frozenset(("upper_torso",))
        else:
            continue
        surface_z = contact.contact_point_m[2]
        allowances.append(
            FurnitureContactAllowance(
                object_id=contact.contact_id,
                action_labels=frozenset((frame.action_label,)),
                action_phases=(
                    frozenset((frame.action_phase,))
                    if frame.action_phase is not None
                    else None
                ),
                capsule_ids=capsule_ids,
                surface_z_range_m=(
                    max(0.0, surface_z - 0.18),
                    surface_z + 0.18,
                ),
                xy_center_m=contact.contact_point_m,
                xy_radius_m=0.30,
            )
        )
    return tuple(allowances)


def _vec3_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec3_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vec3_scale(vector: Vec3, scale: float) -> Vec3:
    return (vector[0] * scale, vector[1] * scale, vector[2] * scale)


def _vector_length(vector: Vec3) -> float:
    return math.sqrt(sum(component * component for component in vector))


def _vector_angle(a: Vec3, b: Vec3) -> float:
    length_a = _vector_length(a)
    length_b = _vector_length(b)
    if length_a <= 1e-12 or length_b <= 1e-12:
        return 0.0
    cosine = sum(a[i] * b[i] for i in range(3)) / (length_a * length_b)
    return math.acos(max(-1.0, min(1.0, cosine)))


def _slerp_vector(a: Vec3, b: Vec3, alpha: float) -> Vec3:
    """Interpolate vector direction on a great-circle arc and length linearly."""
    u = max(0.0, min(1.0, float(alpha)))
    length_a = _vector_length(a)
    length_b = _vector_length(b)
    if length_a <= 1e-12 or length_b <= 1e-12:
        return _vec3_add(_vec3_scale(a, 1.0 - u), _vec3_scale(b, u))

    unit_a = _vec3_scale(a, 1.0 / length_a)
    unit_b = _vec3_scale(b, 1.0 / length_b)
    cosine = max(-1.0, min(1.0, sum(unit_a[i] * unit_b[i] for i in range(3))))
    angle = math.acos(cosine)
    if angle < 1e-8:
        direction = _vec3_add(_vec3_scale(unit_a, 1.0 - u), _vec3_scale(unit_b, u))
        direction_length = _vector_length(direction)
        if direction_length <= 1e-12:
            direction = unit_a
        else:
            direction = _vec3_scale(direction, 1.0 / direction_length)
    elif math.pi - angle < 1e-8:
        basis = (1.0, 0.0, 0.0) if abs(unit_a[0]) < 0.8 else (0.0, 1.0, 0.0)
        cross = (
            unit_a[1] * basis[2] - unit_a[2] * basis[1],
            unit_a[2] * basis[0] - unit_a[0] * basis[2],
            unit_a[0] * basis[1] - unit_a[1] * basis[0],
        )
        orthogonal = _vec3_scale(cross, 1.0 / _vector_length(cross))
        direction = _vec3_add(
            _vec3_scale(unit_a, math.cos(math.pi * u)),
            _vec3_scale(orthogonal, math.sin(math.pi * u)),
        )
    else:
        sin_angle = math.sin(angle)
        direction = _vec3_add(
            _vec3_scale(unit_a, math.sin((1.0 - u) * angle) / sin_angle),
            _vec3_scale(unit_b, math.sin(u * angle) / sin_angle),
        )

    length = (1.0 - u) * length_a + u * length_b
    return _vec3_scale(direction, length)


def _interpolate_joint_positions(
    frame_a: MotionFrame,
    frame_b: MotionFrame,
    alpha: float,
) -> dict[str, Vec3]:
    """Interpolate the articulated skeleton using parent-relative angular arcs."""
    u = max(0.0, min(1.0, float(alpha)))
    joints: dict[str, Vec3] = {}
    for joint_name in JOINT_NAMES:
        parent_name = JOINT_PARENTS[joint_name]
        if parent_name is None:
            joints[joint_name] = tuple(
                (1.0 - u) * frame_a.joints_m[joint_name][axis]
                + u * frame_b.joints_m[joint_name][axis]
                for axis in range(3)
            )
            continue

        offset_a = _vec3_sub(
            frame_a.joints_m[joint_name],
            frame_a.joints_m[parent_name],
        )
        offset_b = _vec3_sub(
            frame_b.joints_m[joint_name],
            frame_b.joints_m[parent_name],
        )
        joints[joint_name] = _vec3_add(
            joints[parent_name],
            _slerp_vector(offset_a, offset_b, u),
        )
    return joints


def _joint_path_bounds(
    frame_a: MotionFrame,
    frame_b: MotionFrame,
) -> dict[str, float]:
    """Bound each joint's path length under parent-relative angular interpolation."""
    bounds: dict[str, float] = {}
    for joint_name in JOINT_NAMES:
        parent_name = JOINT_PARENTS[joint_name]
        if parent_name is None:
            bounds[joint_name] = math.dist(
                frame_a.joints_m[joint_name],
                frame_b.joints_m[joint_name],
            )
            continue

        offset_a = _vec3_sub(
            frame_a.joints_m[joint_name],
            frame_a.joints_m[parent_name],
        )
        offset_b = _vec3_sub(
            frame_b.joints_m[joint_name],
            frame_b.joints_m[parent_name],
        )
        length_a = _vector_length(offset_a)
        length_b = _vector_length(offset_b)
        local_path_bound = (
            max(length_a, length_b) * _vector_angle(offset_a, offset_b)
            + abs(length_b - length_a)
        )
        bounds[joint_name] = bounds[parent_name] + local_path_bound
    return bounds


def _capsule_path_bound(
    capsule_a: BodyCapsule,
    capsule_b: BodyCapsule,
    joint_bounds: Mapping[str, float],
) -> float:
    joint_a = capsule_a.metadata.get("joint_a")
    joint_b = capsule_a.metadata.get("joint_b")
    if joint_a in joint_bounds and joint_b in joint_bounds:
        if joint_a != joint_b:
            centerline_bound = max(joint_bounds[joint_a], joint_bounds[joint_b])
        else:
            axis_a = _vec3_sub(capsule_a.b_m, capsule_a.a_m)
            axis_b = _vec3_sub(capsule_b.b_m, capsule_b.a_m)
            centerline_bound = (
                joint_bounds[joint_a]
                + max(_vector_length(axis_a), _vector_length(axis_b))
                * _vector_angle(axis_a, axis_b)
                + abs(_vector_length(axis_b) - _vector_length(axis_a))
            )
    else:
        axis_a = _vec3_sub(capsule_a.b_m, capsule_a.a_m)
        axis_b = _vec3_sub(capsule_b.b_m, capsule_b.a_m)
        centerline_bound = (
            math.dist(capsule_a.center_m, capsule_b.center_m)
            + 0.5 * max(_vector_length(axis_a), _vector_length(axis_b))
            * _vector_angle(axis_a, axis_b)
            + 0.5 * abs(_vector_length(axis_b) - _vector_length(axis_a))
        )
    return centerline_bound + abs(capsule_b.radius_m - capsule_a.radius_m)


def interpolate_body_capsule(
    capsule_a: BodyCapsule,
    capsule_b: BodyCapsule,
    alpha: float,
    *,
    joints_m: Mapping[str, Vec3] | None = None,
) -> BodyCapsule:
    """Interpolate a capsule's centerline without replacing rotational arcs by chords."""
    u = max(0.0, min(1.0, float(alpha)))
    inv = 1.0 - u
    metadata = capsule_a.metadata or {}
    joint_a = metadata.get("joint_a")
    joint_b = metadata.get("joint_b")
    if (
        joints_m is not None
        and joint_a in joints_m
        and joint_b in joints_m
    ):
        a = joints_m[joint_a]
        if joint_a != joint_b:
            b = joints_m[joint_b]
        else:
            offset_a = _vec3_sub(capsule_a.b_m, capsule_a.a_m)
            offset_b = _vec3_sub(capsule_b.b_m, capsule_b.a_m)
            b = _vec3_add(a, _slerp_vector(offset_a, offset_b, u))
    else:
        center = tuple(
            inv * capsule_a.center_m[axis] + u * capsule_b.center_m[axis]
            for axis in range(3)
        )
        axis = _slerp_vector(
            _vec3_sub(capsule_a.b_m, capsule_a.a_m),
            _vec3_sub(capsule_b.b_m, capsule_b.a_m),
            u,
        )
        a = _vec3_sub(center, _vec3_scale(axis, 0.5))
        b = _vec3_add(center, _vec3_scale(axis, 0.5))
    return replace(
        capsule_a,
        a_m=a,
        b_m=b,
        radius_m=inv * capsule_a.radius_m + u * capsule_b.radius_m,
    )


def check_swept_motion_frames(
    frame_a: MotionFrame,
    frame_b: MotionFrame,
    scene: Scene,
    *,
    max_displacement_step_m: float = 0.025,
    max_substeps: int = 20,
    penetration_tolerance_m: float = 0.035,
) -> list[CollisionEvent]:
    """Substep between consecutive 100 Hz frames and validate every interpolated pose."""
    if not math.isfinite(max_displacement_step_m) or max_displacement_step_m <= 0.0:
        raise ValueError(
            f"max_displacement_step_m must be > 0, got {max_displacement_step_m}"
        )
    if max_substeps < 1:
        raise ValueError(f"max_substeps must be >= 1, got {max_substeps}")

    expected_joints = set(JOINT_NAMES)
    missing_a = expected_joints - frame_a.joints_m.keys()
    missing_b = expected_joints - frame_b.joints_m.keys()
    if missing_a or missing_b:
        raise MotionSequenceValidationError(
            "Swept collision frames require all 17 joints; "
            f"missing from frame {frame_a.frame_id}: {sorted(missing_a)}, "
            f"frame {frame_b.frame_id}: {sorted(missing_b)}"
        )
    if frame_b.frame_id != frame_a.frame_id + 1:
        raise MotionSequenceValidationError(
            f"Swept collision frames must be consecutive, got "
            f"{frame_a.frame_id} and {frame_b.frame_id}"
        )

    capsule_map_a = {cap.segment_id: cap for cap in frame_a.body_capsules}
    capsule_map_b = {cap.segment_id: cap for cap in frame_b.body_capsules}
    if len(capsule_map_a) != len(frame_a.body_capsules) or len(capsule_map_b) != len(frame_b.body_capsules):
        raise MotionSequenceValidationError(
            "Swept collision frames cannot contain duplicate capsule identifiers"
        )
    if not capsule_map_a or set(capsule_map_a) != set(capsule_map_b):
        raise MotionSequenceValidationError(
            f"Swept collision frames have inconsistent capsule IDs: "
            f"frame {frame_a.frame_id}={sorted(capsule_map_a)}, "
            f"frame {frame_b.frame_id}={sorted(capsule_map_b)}"
        )

    joint_bounds = _joint_path_bounds(frame_a, frame_b)
    max_displacement = max(joint_bounds.values(), default=0.0)
    capsule_path_bounds: dict[str, float] = {}
    for segment_id, capsule_a in capsule_map_a.items():
        capsule_path_bounds[segment_id] = _capsule_path_bound(
            capsule_a,
            capsule_map_b[segment_id],
            joint_bounds,
        )
        max_displacement = max(max_displacement, capsule_path_bounds[segment_id])

    required_substeps = max(1, int(math.ceil(max_displacement / max_displacement_step_m)))
    if required_substeps > int(max_substeps):
        raise MotionSequenceValidationError(
            f"Swept collision requires {required_substeps} substeps for a "
            f"{max_displacement:.3f} m motion bound, exceeding max_substeps={max_substeps}"
        )
    substeps = required_substeps

    allowance_a = derive_furniture_contact_allowances(frame_a)
    allowance_b = derive_furniture_contact_allowances(frame_b)
    allowances = tuple(dict.fromkeys((*allowance_a, *allowance_b)))
    events: list[CollisionEvent] = []

    samples = [
        ((k + 0.5) / substeps, True)
        for k in range(substeps)
    ]
    samples.append((1.0, False))
    for alpha, conservative_sample in samples:
        source_frame = frame_a if alpha < 0.5 else frame_b
        interpolated_joints = _interpolate_joint_positions(frame_a, frame_b, alpha)
        interpolated: list[BodyCapsule] = []
        for segment_id in sorted(set(capsule_map_a) & set(capsule_map_b)):
            capsule = interpolate_body_capsule(
                capsule_map_a[segment_id],
                capsule_map_b[segment_id],
                alpha,
                joints_m=interpolated_joints,
            )
            if conservative_sample:
                capsule = replace(
                    capsule,
                    radius_m=(
                        capsule.radius_m
                        + capsule_path_bounds[segment_id] / (2.0 * substeps)
                    ),
                )
            interpolated.append(capsule)

        pose_events = check_body_capsule_collisions_structured(
            interpolated,
            scene,
            allow_doorway_exterior=source_frame.action_label == "enter",
            penetration_tolerance_m=penetration_tolerance_m,
            furniture_allowances=allowances,
            frame_index=frame_a.frame_id,
            action_label=source_frame.action_label,
            action_phase=source_frame.action_phase,
        )
        if conservative_sample:
            pose_events = [
                replace(
                    event,
                    penetration_m=max(
                        0.0,
                        event.penetration_m
                        - capsule_path_bounds[event.capsule_id] / (2.0 * substeps),
                    ),
                )
                for event in pose_events
            ]
        events.extend(
            _set_sweep_location(pose_events, interpolation_alpha=alpha)
        )
    return [event for event in events if not event.intentional]


def _set_sweep_location(
    events: Sequence[CollisionEvent],
    *,
    interpolation_alpha: float,
) -> list[CollisionEvent]:
    return [
        replace(
            event,
            interpolation_alpha=interpolation_alpha,
            static_or_swept="swept",
        )
        for event in events
    ]


_FLOOR_CONTACT_CAPSULES: dict[str, frozenset[str]] = {
    "pelvis": frozenset(("lower_torso", "upper_torso", "left_thigh", "right_thigh")),
    "chest": frozenset(("upper_torso", "neck")),
    "head": frozenset(("head",)),
    "left_hip": frozenset(("lower_torso", "left_thigh")),
    "right_hip": frozenset(("lower_torso", "right_thigh")),
    "left_shoulder": frozenset(("upper_torso", "left_upper_arm")),
    "right_shoulder": frozenset(("upper_torso", "right_upper_arm")),
    "left_knee": frozenset(("left_thigh", "left_shin")),
    "right_knee": frozenset(("right_thigh", "right_shin")),
    "left_foot": frozenset(("left_foot",)),
    "right_foot": frozenset(("right_foot",)),
}


def _is_expected_fall_floor_contact(
    event: CollisionEvent,
    frame: MotionFrame,
) -> bool:
    if (
        event.collision_type != "floor"
        or frame.fall_event_id is None
        or frame.fall_style is None
        or frame.action_phase not in ("impact_contact", "settling", "optional_recovery")
    ):
        return False

    capsule = next(
        (cap for cap in frame.body_capsules if cap.segment_id == event.capsule_id),
        None,
    )
    if capsule is None:
        return False

    for contact in frame.contacts:
        if contact.surface_kind != "floor":
            continue
        if event.capsule_id not in _FLOOR_CONTACT_CAPSULES.get(contact.body_part, ()):
            continue
        if math.dist(event.world_point_m[:2], contact.contact_point_m[:2]) <= capsule.radius_m + 0.05:
            return True
    return False


def validate_motion_sequence_collisions(
    sequence: MotionSequence,
    scene: Scene,
    *,
    max_displacement_step_m: float = 0.025,
    max_substeps: int = 20,
    penetration_tolerance_m: float = 0.035,
) -> list[CollisionEvent]:
    """Validate static poses and consecutive-frame sweeps for an entire sequence."""
    events: list[CollisionEvent] = []

    for frame in sequence.frames:
        allowances = derive_furniture_contact_allowances(frame)
        frame_events = check_body_capsule_collisions_structured(
            frame.body_capsules,
            scene,
            allow_doorway_exterior=frame.action_label == "enter",
            penetration_tolerance_m=penetration_tolerance_m,
            furniture_allowances=allowances,
            frame_index=frame.frame_id,
            action_label=frame.action_label,
            action_phase=frame.action_phase,
        )
        events.extend(
            event
            for event in frame_events
            if not event.intentional
            and not _is_expected_fall_floor_contact(event, frame)
        )

    for frame_a, frame_b in zip(sequence.frames, sequence.frames[1:]):
        swept_events = check_swept_motion_frames(
            frame_a,
            frame_b,
            scene,
            max_displacement_step_m=max_displacement_step_m,
            max_substeps=max_substeps,
            penetration_tolerance_m=penetration_tolerance_m,
        )
        for event in swept_events:
            source_frame = (
                frame_b
                if event.interpolation_alpha is not None
                and event.interpolation_alpha >= 0.5
                else frame_a
            )
            if not _is_expected_fall_floor_contact(event, source_frame):
                events.append(event)
    return events


def compute_contacts(
    joints_m: Mapping[str, Vec3],
    *,
    action_label: str,
    action_phase: str | None = None,
    contact_object_id: str | None = None,
    contact_surface_z_m: float = 0.0,
    intentional: bool = True,
    impact_speed_mps: float = 0.0,
) -> list[ContactEvent]:
    """Derive physically consistent floor and furniture contact events from current joints."""
    contacts: list[ContactEvent] = []

    # Floor foot contacts whenever ankles are near floor level
    for side in ("left", "right"):
        an = joints_m[f"{side}_ankle"]
        if an[2] <= 0.115:
            contacts.append(
                ContactEvent(
                    contact_id="floor",
                    surface_kind="floor",
                    body_part=f"{side}_foot",
                    contact_point_m=(an[0], an[1], 0.0),
                    intentional=True,
                    impact_speed_mps=0.0,
                )
            )

    # Knee floor contact (kneeling or fall)
    for side in ("left", "right"):
        kn = joints_m[f"{side}_knee"]
        if kn[2] <= 0.115:
            contacts.append(
                ContactEvent(
                    contact_id="floor",
                    surface_kind="floor",
                    body_part=f"{side}_knee",
                    contact_point_m=(kn[0], kn[1], 0.0),
                    intentional=intentional,
                    impact_speed_mps=impact_speed_mps if not intentional else 0.0,
                )
            )

    # Torso / pelvis / hip / shoulder / head floor contact during fall impact/settling
    if not intentional and action_phase in ("impact_contact", "settling", "optional_recovery"):
        for part, thresh_z in (
            ("pelvis", 0.26),
            ("chest", 0.26),
            ("head", 0.26),
            ("left_hip", 0.18),
            ("right_hip", 0.18),
            ("left_shoulder", 0.16),
            ("right_shoulder", 0.16),
        ):
            pt = joints_m[part]
            if pt[2] <= thresh_z:
                contacts.append(
                    ContactEvent(
                        contact_id="floor",
                        surface_kind="floor",
                        body_part=part,
                        contact_point_m=(pt[0], pt[1], 0.0),
                        intentional=False,
                        impact_speed_mps=impact_speed_mps if action_phase == "impact_contact" else 0.0,
                    )
                )

    # Intentional furniture contact (sitting / lying / sleeping on bed, sofa, or chair)
    if contact_object_id is not None:
        pelvis = joints_m["pelvis"]
        if abs(pelvis[2] - (contact_surface_z_m + 0.11)) <= 0.22:
            contacts.append(
                ContactEvent(
                    contact_id=contact_object_id,
                    surface_kind="furniture",
                    body_part="pelvis",
                    contact_point_m=(pelvis[0], pelvis[1], contact_surface_z_m),
                    intentional=True,
                    impact_speed_mps=0.0,
                )
            )
        chest = joints_m["chest"]
        if abs(chest[2] - (contact_surface_z_m + 0.12)) <= 0.22:
            contacts.append(
                ContactEvent(
                    contact_id=contact_object_id,
                    surface_kind="furniture",
                    body_part="torso",
                    contact_point_m=(chest[0], chest[1], contact_surface_z_m),
                    intentional=True,
                    impact_speed_mps=0.0,
                )
            )

    return contacts
