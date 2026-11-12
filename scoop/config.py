"""Frozen settings; source groups and hashes are listed in docs/configuration.md."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

HOME = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 1.7, 0.7])


@dataclass(frozen=True)
class PlannerConfig:
    """Registered planner margins; changing them invalidates regression evidence."""

    edge_step_rad: float = 0.02
    extension_rad: float = 0.15
    joint_speed_rad_s: float = 0.35
    region_margin_m: float = 0.005
    height_margin_m: float = 0.005
    planning_tilt_deg: float = 14.0
    grasp_depth_m: float = 0.005
    endpoint_m: float = 0.005
    goal_tolerance_m: float = 0.02
    tracking_rms_m: float = 0.01
    table_surface_z_m: float = 0.01156769
    minimum_segment_s: float = 0.02
    speed_reserve: float = 0.9
    shortcut_attempts: int = 80
    budget_s: float = 575.0
    goal_bias: float = 0.1
    clearance_hz: int = 100
    geometric_epsilon: float = 1e-10
    language_speed_scale: float = 0.5
    language_height_m: float = 0.1
    language_tilt_deg: float = 15.0
    language_ambiguity_gap: float = 0.1
    gelato_rule_weight: int = 3
    placement_gap_m: float = 0.01
    pregrasp_lift_m: float = 0.1
    next_to_gap_m: float = 0.05
    grasp_from_top_m: float = 0.045
    pad_floor_margin_m: float = 0.005
    pad_floor_epsilon_m: float = 1e-06
    bottom_height_margin_m: float = 0.02
    ik_joint_reserve_rad: float = 0.05000001
    reach_joint_margin_rad: float = 0.05
    ik_position_tolerance_m: float = 0.005
    ik_orientation_tolerance_rad: float = 0.03
    grasp_orientation_tolerance_rad: float = 0.05
    layout_gap_m: float = 0.02
    settlement_translation_m: float = 0.005
    settlement_tilt_deg: float = 3.0
    settlement_penetration_m: float = 0.001


CONFIG = PlannerConfig()
HAND_RADIUS_M = 0.12478348941227854
GELATO_LOCALITY = 0.2
GELATO_WAYPOINTS = 40
GELATO_DIMENSIONS = 5


@dataclass(frozen=True)
class BaselineConfig:
    """Frozen baseline controls from the sources listed in docs/configuration.md."""

    hand_margin_m: float = 0.05
    point_goal_tolerance_m: float = 0.01
    taper_distance_m: float = 0.05
    reference_speed_m_s: float = 0.04
    minimum_duration_s: float = 0.2
    initial_budget_s: float = 45.0
    start_retries: int = 5
    start_perturb_m: float = 0.01
    empty_obstacle_top_m: float = 0.2
    lift_min_z_m: float = 0.36
    lift_margin_m: float = 0.16
    reference_waypoints: int = 161


BASELINE_CONFIG = BaselineConfig()


@dataclass
class GeoPFParams:
    """Frozen GeoPFParams from the archived numerical registration."""

    dt: float = 0.01
    v_max: float = BASELINE_CONFIG.reference_speed_m_s
    mass: float = 1.0
    k_attr: float = 1.0
    k_boundary: float = 0.1
    k_circ: float = 0.1
    k_line: float = 0.1
    k_plane: float = 0.1
    k_cubic: float = 0.1
    k_cylinder: float = 0.1
    margin: float = BASELINE_CONFIG.hand_margin_m
    max_steps: int = 200000
    seed: int = 0
    boundary_center: tuple = (0.0, 0.0, 0.0)
    boundary_radius: float = 2.0
    time_limit_s: float = 540.0


@dataclass
class ArmParams:
    """Frozen ArmParams from the archived numerical registration."""

    method: str = "nullspace"
    task: str = "pose"
    alpha: float = 1.0
    damping: float = 0.01
    margin: float = 0.01
    dt: float = 0.01
    v_max: float = 0.04
    v_max_task: float = 0.1
    omega_max_task: float = 0.5
    velocity_policy: str = "priority"
    k_attr: float = 1.0
    obstacle_gain: float = 0.1
    joint_margin: float = 0.05
    limit_gain: float = 0.002
    arm_enabled: bool = True
    eef_radius_scale: float = 1.0
    point_eef: bool = False
    max_steps: int = 200000
    stuck_window: int = 2000
    time_limit_s: float = 180.0
    seed: int = 0
    force_stride: int = 1
    fast: bool = True
    force_backend: str = "numpy_exact_ambiguity"
    allow_noise: bool = True
    allow_internal_fallbacks: bool = True
    safety_force_caps: bool = True
    penetration_outward: bool = True
    force_cap_attr_multiple: float = 10.0
    virtual_leash_m: float = 0.05
    strict_initialization: bool = False
    tracking_task_source: str = "geopf_virtual"


@dataclass
class TrackingBaseParams(ArmParams):
    """Frozen TrackingBaseParams from the archived numerical registration."""

    reference_speed_ratio: float = 0.75
    settle_after_reference: bool = True


@dataclass
class TrackingParams(TrackingBaseParams):
    """Frozen TrackingParams from the archived numerical registration."""

    tracking_task_source: str = "point_route_v2"
    tracking_gain_per_s: float = 5.0


@dataclass(frozen=True)
class HybridConfig:
    """Experimental policy registered before the hybrid sixteen-task comparison."""

    alphas: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.0)
    ik_max_evaluations: int = 160
    ik_rotation_weight_m: float = 0.05
    ik_bound_reserve_rad: float = 0.00001
    preference_speed_ratio: float = 1.1
    preference_lateral_m: float = 0.01
    preference_progress_samples: int = 1001


HYBRID_CONFIG = HybridConfig()
