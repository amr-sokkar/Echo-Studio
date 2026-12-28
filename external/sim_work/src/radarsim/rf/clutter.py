"""Seeded dynamic indoor clutter sources (rotating fan, swaying curtain, weak non-human mover)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from radarsim.rf.types import PointTarget
from radarsim.rng import make_generator
from radarsim.scene import Scene


@dataclass(frozen=True)
class RotatingFanClutter:
    """Multi-blade pedestal/ceiling fan producing micro-Doppler blade flashes."""

    center_m: tuple[float, float, float]
    radius_m: float = 0.30
    fan_rpm: float = 180.0
    n_blades: int = 3
    rcs_per_blade_m2: float = 0.004
    phase0_rad: float = 0.0

    def targets_at_time(self, sim_time_s: float) -> list[PointTarget]:
        omega = 2.0 * math.pi * (self.fan_rpm / 60.0)
        cx, cy, cz = self.center_m
        r = 0.75 * self.radius_m  # effective blade RCS center of pressure
        out: list[PointTarget] = []
        for k in range(self.n_blades):
            ang = self.phase0_rad + omega * sim_time_s + 2.0 * math.pi * (k / max(1, self.n_blades))
            px = cx + r * math.cos(ang)
            py = cy + r * math.sin(ang)
            vx = -r * omega * math.sin(ang)
            vy = r * omega * math.cos(ang)
            out.append(
                PointTarget(
                    target_id=f"clutter_fan_blade_{k}",
                    position_m=(px, py, cz),
                    velocity_mps=(vx, vy, 0.0),
                    rcs_m2=self.rcs_per_blade_m2,
                    provenance="seeded_rotating_fan_clutter",
                )
            )
        return out


@dataclass(frozen=True)
class SwayingCurtainClutter:
    """Draft-induced swaying window curtain strip producing low-velocity micro-Doppler."""

    anchor_m: tuple[float, float, float]
    span_u_m: tuple[float, float, float]
    normal_xy: tuple[float, float]
    sway_amp_m: float = 0.04
    freq_hz: float = 0.45
    n_points: int = 4
    rcs_per_point_m2: float = 0.002
    phase0_rad: float = 0.0

    def targets_at_time(self, sim_time_s: float) -> list[PointTarget]:
        ax, ay, az = self.anchor_m
        ux, uy, uz = self.span_u_m
        nx, ny = self.normal_xy
        omega = 2.0 * math.pi * self.freq_hz
        out: list[PointTarget] = []
        for k in range(self.n_points):
            frac = (k + 0.5) / max(1, self.n_points)
            phase = self.phase0_rad + omega * sim_time_s + 0.8 * k
            disp = self.sway_amp_m * math.sin(phase)
            vel = self.sway_amp_m * omega * math.cos(phase)
            px = ax + frac * ux + disp * nx
            py = ay + frac * uy + disp * ny
            pz = az + frac * uz
            out.append(
                PointTarget(
                    target_id=f"clutter_curtain_{k}",
                    position_m=(px, py, pz),
                    velocity_mps=(vel * nx, vel * ny, 0.0),
                    rcs_m2=self.rcs_per_point_m2,
                    provenance="seeded_swaying_curtain_clutter",
                )
            )
        return out


@dataclass(frozen=True)
class WeakMoverClutter:
    """Small low-RCS moving floor object (e.g., robotic vacuum / pet) reflecting at boundaries."""

    start_xy: tuple[float, float]
    bounds_xy: tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max)
    velocity_xy: tuple[float, float]
    z_m: float = 0.14
    rcs_m2: float = 0.005  # -23 dBsm weak secondary mover
    target_id: str = "clutter_weak_mover"

    @staticmethod
    def _reflect_1d(x0: float, v: float, lo: float, hi: float, t: float) -> tuple[float, float]:
        span = max(0.2, hi - lo)
        raw = (x0 - lo) + v * t
        period = 2.0 * span
        m = raw % period
        if m <= span:
            return lo + m, abs(v) if v != 0.0 else 0.0
        return hi - (m - span), -abs(v) if v != 0.0 else 0.0

    def targets_at_time(self, sim_time_s: float) -> list[PointTarget]:
        x_min, x_max, y_min, y_max = self.bounds_xy
        px, vx = self._reflect_1d(self.start_xy[0], self.velocity_xy[0], x_min, x_max, sim_time_s)
        py, vy = self._reflect_1d(self.start_xy[1], self.velocity_xy[1], y_min, y_max, sim_time_s)
        return [
            PointTarget(
                target_id=self.target_id,
                position_m=(px, py, self.z_m),
                velocity_mps=(vx, vy, 0.0),
                rcs_m2=self.rcs_m2,
                provenance="seeded_weak_non_human_mover",
            )
        ]


@dataclass(frozen=True)
class ClutterField:
    """Deterministic room clutter suite combining fan, window curtain, and weak floor mover."""

    fan: RotatingFanClutter | None
    curtain: SwayingCurtainClutter | None
    weak_mover: WeakMoverClutter | None

    @classmethod
    def from_scene(
        cls,
        scene: Scene,
        seed: int,
        *,
        sampled_params: Mapping[str, float] | None = None,
        enable_fan: bool = True,
        enable_curtain: bool = True,
        enable_weak_mover: bool = True,
    ) -> ClutterField:
        rng = make_generator(int(seed), "clutter_field")
        w, d, h = scene.width_x_m, scene.depth_y_m, scene.height_z_m

        fan_obj: RotatingFanClutter | None = None
        if enable_fan:
            fan_rpm = float(sampled_params["clutter_fan_rpm"]) if sampled_params and "clutter_fan_rpm" in sampled_params else float(rng.uniform(90.0, 300.0))
            fx = float(rng.uniform(0.35 * w, 0.65 * w))
            fy = float(rng.uniform(0.35 * d, 0.65 * d))
            fz = min(h - 0.25, 2.25)
            fan_obj = RotatingFanClutter(
                center_m=(fx, fy, fz),
                radius_m=float(rng.uniform(0.22, 0.35)),
                fan_rpm=fan_rpm,
                n_blades=3,
                phase0_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
            )

        curtain_obj: SwayingCurtainClutter | None = None
        if enable_curtain:
            sway_amp = (
                float(sampled_params["clutter_curtain_sway_amp_m"])
                if sampled_params and "clutter_curtain_sway_amp_m" in sampled_params
                else float(rng.uniform(0.01, 0.08))
            )
            wins = scene.windows()
            if wins:
                win = wins[0]
                cx, cy, cz = win.center_m
                anchor = (cx - 0.4 * win.width_m, max(0.08, min(d - 0.08, cy)), max(0.4, cz - 0.5))
                span_u = (0.8 * win.width_m, 0.0, 0.0) if win.wall in ("y_min", "y_max") else (0.0, 0.8 * win.width_m, 0.0)
                n_xy = (0.0, -1.0) if win.wall == "y_max" else ((0.0, 1.0) if win.wall == "y_min" else (1.0, 0.0))
            else:
                anchor = (0.3 * w, d - 0.08, 1.1)
                span_u = (1.0, 0.0, 0.0)
                n_xy = (0.0, -1.0)
            curtain_obj = SwayingCurtainClutter(
                anchor_m=anchor,
                span_u_m=span_u,
                normal_xy=n_xy,
                sway_amp_m=sway_amp,
                freq_hz=float(rng.uniform(0.30, 0.75)),
                phase0_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
            )

        mover_obj: WeakMoverClutter | None = None
        if enable_weak_mover:
            speed = float(rng.uniform(0.15, 0.40))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            mover_obj = WeakMoverClutter(
                start_xy=(float(rng.uniform(0.6, max(0.7, w - 0.6))), float(rng.uniform(0.6, max(0.7, d - 0.6)))),
                bounds_xy=(0.45, max(0.7, w - 0.45), 0.45, max(0.7, d - 0.45)),
                velocity_xy=(speed * math.cos(ang), speed * math.sin(ang)),
            )

        return cls(fan=fan_obj, curtain=curtain_obj, weak_mover=mover_obj)

    def targets_at_time(self, sim_time_s: float) -> tuple[PointTarget, ...]:
        pts: list[PointTarget] = []
        if self.fan is not None:
            pts.extend(self.fan.targets_at_time(sim_time_s))
        if self.curtain is not None:
            pts.extend(self.curtain.targets_at_time(sim_time_s))
        if self.weak_mover is not None:
            pts.extend(self.weak_mover.targets_at_time(sim_time_s))
        return tuple(pts)
