#!/usr/bin/env python3
"""
mpc_optimizer.py — Block: Optimizer (MPC)
Package: mpc_dynamic_control

Thesis: Energy Optimization on Autonomous Car using Model Predictive Control

════════════════════════════════════════════════════════════════════════════════
 MATHEMATICAL MODEL  (as given in thesis)
════════════════════════════════════════════════════════════════════════════════

Vehicle Parameters:
  m  = 2089 kg        Vehicle Mass
  Iz = 2500 kg·m²     Yaw Moment of Inertia
  lf = 1.539 m        CG to Front Axle
  lr = 1.421 m        CG to Rear Axle
  Cf = 40000 N/rad    Front tyre cornering stiffness
  Cr = 45000 N/rad    Rear tyre cornering stiffness
  Cx = 150000 N/unit  Longitudinal tyre stiffness per tyre
  Tw = 1.69 m         Track Width
  Cd = 0.28           Drag Coefficient
  Af = 2.37 m²        Frontal Area

Equations of the Model:

  Longitudinal:
    ẋ = vy·ψ̇ + (1/m)·(Fxfl + Fxfr + Fxrl + Fxrr + Fxext)

  Lateral:
    ẏ = vx·ψ̇ + (1/m)·(Fyfl + Fyfr + Fyrl + Fyrr + Fyext)

  Yaw:
    ψ̈ = (1/Iz)·[ (Fxfl + Fxfr)·sin(δ)·lf
                 − (Fyfl + Fyfr)·cos(δ)·lf
                 + (Fyrl + Fyrr)·lr
                 + Tw(Fxfl − Fxfr)/2
                 + Tw(Fxrl − Fxrr)/2
                 + Mext ]

════════════════════════════════════════════════════════════════════════════════
 STATE VECTOR  s = [X, Y, ψ, vx, vy, r]   (6 states)
 INPUT VECTOR  u = [Fx, δ]                 (Optimal Speed & Optimal Angle)
════════════════════════════════════════════════════════════════════════════════

 MPC COST:
   J = Σ_{k=0}^{Np-1} [
         w_cte    · CTE(k)²
       + w_head   · Δψ(k)²
       + w_speed  · (vx(k) − vref(k))²
       + w_energy · Pbat(vx(k), Fx(k)) · dt
       + w_dFx    · (Fx(k) − Fx(k-1))²
       + w_ddelta · (δ(k)  −  δ(k-1))²
     ]
     + w_tCTE  · CTE(Np)²
     + w_tHead · Δψ(Np)²

 OPTIMIZER: Projected Gradient Descent + Armijo Backtracking

Publishes:
  /mpc/optimal_speed_ms     (Float64)         — Optimal Speed → Throttle PI
  /mpc/optimal_steer_rad    (Float64)         — Optimal Angle → Steer PI
  /mpc/horizon_speed        (Float64MultiArray)
  /mpc/debug                (String)

Subscribes:
  /carla/ego_vehicle/odometry   (Odometry)    — Vehicle Odometry (feedback)
  /mpc/waypoints                (Float64MultiArray)
  /mpc/path_heading             (Float64MultiArray)
  /mpc/path_curvature           (Float64MultiArray)
  /object_detection/lead_car    (Float64MultiArray)  [x, y, vx]
"""

import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg       import Odometry
from std_msgs.msg       import Float64, Float64MultiArray, String
from ament_index_python.packages import get_package_share_directory


# ═════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ═════════════════════════════════════════════════════════════════════════════
def quat_to_yaw(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def wrap(a: float) -> float:
    """Wrap angle to [−π, π]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ═════════════════════════════════════════════════════════════════════════════
# Full 4-Wheel Dynamic Vehicle Model — Euler Integration
# ═════════════════════════════════════════════════════════════════════════════
def simulate_horizon(X0, Y0, psi0, vx0, vy0, r0,
                     Fx_seq, d_seq, dt, veh):
    """
    Propagate the full dynamic 4-wheel model over Np steps using Euler integration.

    Model equations (from thesis):
      Longitudinal: ẋ  = vy·r + (1/m)·(Fxfl + Fxfr + Fxrl + Fxrr + Fxext)
      Lateral:      ẏ  = vx·r + (1/m)·(Fyfl + Fyfr + Fyrl + Fyrr + Fyext)
      Yaw:          ψ̈ = (1/Iz)·[(Fxfl+Fxfr)·sin(δ)·lf
                                  −(Fyfl+Fyfr)·cos(δ)·lf
                                  +(Fyrl+Fyrr)·lr
                                  +Tw/2·(Fxfl−Fxfr)+Tw/2·(Fxrl−Fxrr)+Mext]

    Parameters
    ----------
    veh : tuple
        (m, Iz, lf, lr, Tw, Cf, Cr, Cd, Af, Crr, rho, g,
         front_ratio, eff_d, eff_r, P_aux)

    Returns
    -------
    traj : ndarray shape (Np+1, 6)
        Trajectory columns: [X, Y, ψ, vx, vy, r]
    """
    (m, Iz, lf, lr, Tw, Cf, Cr,
     Cd, Af, Crr, rho, g,
     front_ratio, eff_d, eff_r, P_aux) = veh

    Np   = len(Fx_seq)
    traj = np.empty((Np + 1, 6))
    traj[0] = (X0, Y0, psi0, vx0, vy0, r0)

    X, Y, psi, vx, vy, r = X0, Y0, psi0, vx0, vy0, r0

    for k in range(Np):
        Fx    = Fx_seq[k]
        delta = d_seq[k]

        # ── Longitudinal wheel forces ──────────────────────────────────────────
        Fxf  = front_ratio * Fx           # Front axle total
        Fxr  = (1.0 - front_ratio) * Fx  # Rear axle total
        # Equal L/R split (no differential) → track torques cancel (Tw terms = 0)
        Fxfl = Fxfr = 0.5 * Fxf
        Fxrl = Fxrr = 0.5 * Fxr

        # External longitudinal force: aerodynamic drag + rolling resistance
        Faero = 0.5 * rho * Cd * Af * vx * vx
        Frr   = Crr * m * g
        Fxext = -Faero - Frr          # Fyext  = 0 (flat road, no crosswind)

        # ── Lateral tire forces (linear tire model) ────────────────────────────
        vx_safe = max(abs(vx), 0.5)   # avoid singularity in slip angle at standstill
        # Slip angles (SAE sign convention)
        alpha_f = delta - math.atan2(vy + lf * r, vx_safe)
        alpha_r =       - math.atan2(vy - lr * r, vx_safe)

        Fyf = -2.0 * Cf * alpha_f   # total front lateral force (both wheels)
        Fyr = -2.0 * Cr * alpha_r   # total rear  lateral force

        Fyfl = Fyfr = 0.5 * Fyf
        Fyrl = Fyrr = 0.5 * Fyr

        # ── Newton–Euler equations (thesis model) ──────────────────────────────
        # Longitudinal: ẋ = vy·r + (1/m)·(ΣFx + Fxext)
        ax = vy * r + (1.0 / m) * (Fxfl + Fxfr + Fxrl + Fxrr + Fxext)

        # Lateral: ẏ = vx·r + (1/m)·(ΣFy)
        ay = vx * r + (1.0 / m) * (Fyfl + Fyfr + Fyrl + Fyrr)

        # Yaw: ψ̈ = (1/Iz)·[(Fxfl+Fxfr)·sin(δ)·lf − (Fyfl+Fyfr)·cos(δ)·lf
        #                    + (Fyrl+Fyrr)·lr + Tw/2·(Fxfl−Fxfr) + Tw/2·(Fxrl−Fxrr)]
        # Note: Tw terms are zero since Fxfl=Fxfr and Fxrl=Fxrr (no differential)
        ar = (1.0 / Iz) * (
              (Fxfl + Fxfr) * math.sin(delta) * lf
            - (Fyfl + Fyfr) * math.cos(delta) * lf
            + (Fyrl + Fyrr) * lr
        )

        # ── Euler integration ──────────────────────────────────────────────────
        vx2 = max(0.0, vx + ax * dt)   # clamp: car doesn't go backwards
        vy2 = vy + ay * dt
        r2  = r  + ar * dt

        vx_avg = 0.5 * (vx + vx2)
        X   += (vx_avg * math.cos(psi) - vy * math.sin(psi)) * dt
        Y   += (vx_avg * math.sin(psi) + vy * math.cos(psi)) * dt
        psi += r * dt

        vx, vy, r = vx2, vy2, r2
        traj[k + 1] = (X, Y, psi, vx, vy, r)

    return traj


# ═════════════════════════════════════════════════════════════════════════════
# Battery Energy Model
# ═════════════════════════════════════════════════════════════════════════════
def battery_power(vx: float, Fx: float,
                  eff_d: float, eff_r: float, P_aux: float) -> float:
    """
    Battery power [W].
      Drive  (Fx ≥ 0): Pbat = Fx·vx / η_drive + P_aux
      Regen  (Fx < 0): Pbat = Fx·vx · η_regen + P_aux   (< 0 = charging)
    """
    Pmech = Fx * max(vx, 0.0)
    return (Pmech / eff_d if Pmech >= 0.0 else Pmech * eff_r) + P_aux


# ═════════════════════════════════════════════════════════════════════════════
# MPC Cost Function
# ═════════════════════════════════════════════════════════════════════════════
def mpc_cost(Fx_seq, d_seq,
             X0, Y0, psi0, vx0, vy0, r0,
             ref_xy, ref_psi, ref_vx,
             prev_Fx, prev_d,
             dt, veh,
             w_cte, w_head, w_speed, w_energy,
             w_dFx, w_ddelta, w_tCTE, w_tHead) -> float:
    """
    Evaluate total MPC cost J over the prediction horizon.
    J = Σ[w_cte·CTE² + w_head·Δψ² + w_speed·(vx−vref)² + w_energy·Pbat·dt
         + w_dFx·ΔFx² + w_ddelta·Δδ²] + terminal terms
    """
    traj = simulate_horizon(X0, Y0, psi0, vx0, vy0, r0,
                            Fx_seq, d_seq, dt, veh)
    J  = 0.0
    Np = len(Fx_seq)

    (_, _, _, _, _, _, _,
     _, _, _, _, _,
     _, eff_d, eff_r, P_aux) = veh

    for k in range(Np):
        Xk, Yk, psik, vxk = traj[k, 0], traj[k, 1], traj[k, 2], traj[k, 3]
        xr, yr = ref_xy[k]
        psi_r  = ref_psi[k]
        vx_r   = ref_vx[k]

        # Signed CTE (perpendicular to path heading at waypoint)
        cte  = (Xk - xr) * math.sin(psi_r) - (Yk - yr) * math.cos(psi_r)
        head = wrap(psik - psi_r)

        Fx_km1 = prev_Fx if k == 0 else Fx_seq[k - 1]
        d_km1  = prev_d  if k == 0 else   d_seq[k - 1]

        Pbat = battery_power(vxk, Fx_seq[k], eff_d, eff_r, P_aux)

        J += w_cte    * cte  * cte
        J += w_head   * head * head
        J += w_speed  * (vxk - vx_r) ** 2
        J += w_energy * Pbat * dt
        J += w_dFx    * (Fx_seq[k] - Fx_km1) ** 2
        J += w_ddelta * (d_seq[k]  - d_km1)  ** 2

    # Terminal cost
    XT, YT, psiT = traj[Np, 0], traj[Np, 1], traj[Np, 2]
    xrT, yrT     = ref_xy[Np]
    psiRT        = ref_psi[Np]
    cteT         = (XT - xrT) * math.sin(psiRT) - (YT - yrT) * math.cos(psiRT)
    headT        = wrap(psiT - psiRT)
    J += w_tCTE  * cteT  * cteT
    J += w_tHead * headT * headT

    return J


# ═════════════════════════════════════════════════════════════════════════════
# Constraint Projection
# ═════════════════════════════════════════════════════════════════════════════
def project(Fx_seq, d_seq,
            Fx_min, Fx_max, dFx_max,
            d_max, dd_max,
            prev_Fx, prev_d):
    """Project (Fx, δ) sequences onto feasible constraint set."""
    Np = len(Fx_seq)
    Fx = np.clip(Fx_seq, Fx_min, Fx_max)
    d  = np.clip(d_seq,  -d_max,  d_max)
    fp = prev_Fx
    for i in range(Np):
        Fx[i] = np.clip(Fx[i], fp - dFx_max, fp + dFx_max); fp = Fx[i]
    dp = prev_d
    for i in range(Np):
        d[i]  = np.clip(d[i],  dp - dd_max,  dp + dd_max);  dp = d[i]
    return Fx, d


# ═════════════════════════════════════════════════════════════════════════════
# Projected Gradient Descent + Armijo Line Search
# ═════════════════════════════════════════════════════════════════════════════
def solve_mpc(X0, Y0, psi0, vx0, vy0, r0,
              ref_xy, ref_psi, ref_vx,
              prev_Fx, prev_d,
              warm_Fx, warm_d,
              dt, veh,
              Fx_min, Fx_max, dFx_max,
              d_max, dd_max,
              w_cte, w_head, w_speed, w_energy,
              w_dFx, w_ddelta, w_tCTE, w_tHead,
              dFx_fd=300.0, dd_fd=0.04,
              max_iter=25, step0=0.5, arm_c=0.1, arm_r=0.5):
    """
    MPC optimizer — Projected Gradient Descent with Armijo backtracking.

    Decision variable: u = [Fx_0..Np-1 | δ_0..Np-1]
    Constraints:
      Fx ∈ [Fx_min, Fx_max],  |ΔFx| ≤ dFx_max
      δ  ∈ [−δmax, δmax],     |Δδ|  ≤ dd_max

    Returns optimal (Fx_seq, d_seq) of length Np.
    """
    Np = len(warm_Fx)

    # Warm start: shift horizon by 1 step
    Fx = np.roll(warm_Fx, -1); Fx[-1] = warm_Fx[-1]
    d  = np.roll(warm_d,  -1); d[-1]  = warm_d[-1]
    Fx, d = project(Fx, d, Fx_min, Fx_max, dFx_max, d_max, dd_max, prev_Fx, prev_d)

    def cost(Fx_, d_):
        return mpc_cost(Fx_, d_,
                        X0, Y0, psi0, vx0, vy0, r0,
                        ref_xy, ref_psi, ref_vx,
                        prev_Fx, prev_d, dt, veh,
                        w_cte, w_head, w_speed, w_energy,
                        w_dFx, w_ddelta, w_tCTE, w_tHead)

    J0 = cost(Fx, d)

    for _ in range(max_iter):
        # Finite-difference gradient
        gFx = np.empty(Np)
        gd  = np.empty(Np)
        for i in range(Np):
            Fp = Fx.copy(); Fp[i] = np.clip(Fx[i] + dFx_fd, Fx_min, Fx_max)
            Fm = Fx.copy(); Fm[i] = np.clip(Fx[i] - dFx_fd, Fx_min, Fx_max)
            den = Fp[i] - Fm[i]
            gFx[i] = (cost(Fp, d) - cost(Fm, d)) / den if abs(den) > 1e-9 else 0.0

            dp = d.copy(); dp[i] = np.clip(d[i] + dd_fd, -d_max, d_max)
            dm = d.copy(); dm[i] = np.clip(d[i] - dd_fd, -d_max, d_max)
            den = dp[i] - dm[i]
            gd[i] = (cost(Fx, dp) - cost(Fx, dm)) / den if abs(den) > 1e-9 else 0.0

        norm_Fx = math.sqrt(np.dot(gFx, gFx))
        norm_d  = math.sqrt(np.dot(gd,  gd))
        grad_norm = norm_Fx + norm_d
        if grad_norm < 0.01:
            break

        # Normalize each sub-gradient independently so their very different
        # physical scales (N vs rad) don't corrupt the Armijo slope check.
        dir_Fx = -gFx / (norm_Fx if norm_Fx > 1e-9 else 1.0)
        dir_d  = -gd  / (norm_d  if norm_d  > 1e-9 else 1.0)
        slope  = -(norm_Fx + norm_d)   # achievable descent magnitude

        # Armijo backtracking line search
        alpha = step0
        for _ in range(15):
            Fxt, dt_ = project(Fx + alpha * dir_Fx,
                                d  + alpha * dir_d,
                                Fx_min, Fx_max, dFx_max,
                                d_max, dd_max, prev_Fx, prev_d)
            Jt = cost(Fxt, dt_)
            if Jt <= J0 + arm_c * alpha * slope:
                if Jt < J0:
                    Fx, d, J0 = Fxt, dt_, Jt
                break
            alpha *= arm_r

    return Fx, d


# ═════════════════════════════════════════════════════════════════════════════
# ROS2 Node — MPC Optimizer
# ═════════════════════════════════════════════════════════════════════════════
class MPCOptimizerNode(Node):
    """
    Central MPC optimizer node.

    Block diagram role:
      Input  ← .csv waypoints (via PathPlanner) + Vehicle Odometry (feedback)
      Output → Optimal Speed  (→ ThrottlePI) + Optimal Angle (→ SteerPI)
    """

    def __init__(self):
        super().__init__('mpc_optimizer')

        # ── Declare parameters ─────────────────────────────────────────────────
        self.declare_parameter('mass',              2089.0)
        self.declare_parameter('Iz',                2500.0)
        self.declare_parameter('lf',                1.539)
        self.declare_parameter('lr',                1.421)
        self.declare_parameter('Cf',                40000.0)
        self.declare_parameter('Cr',                45000.0)
        self.declare_parameter('Cx',                150000.0)
        self.declare_parameter('track_width',       1.69)
        self.declare_parameter('Cd',                0.28)
        self.declare_parameter('Af',                2.37)
        self.declare_parameter('Crr',               0.0034)
        self.declare_parameter('rho',               1.225)
        self.declare_parameter('gravity',           9.81)
        self.declare_parameter('front_drive_ratio', 0.4)
        self.declare_parameter('eff_drive',         0.90)
        self.declare_parameter('eff_regen',         0.75)
        self.declare_parameter('E_battery_kwh',     100.0)
        self.declare_parameter('P_aux_w',           500.0)
        self.declare_parameter('Fx_max',            7000.0)
        self.declare_parameter('Fx_min',           -5000.0)
        self.declare_parameter('dFx_max',           2000.0)
        self.declare_parameter('max_steer_deg',     35.0)
        self.declare_parameter('ddelta_max_deg',    15.0)  # was 8.0 — too tight for curves
        self.declare_parameter('Np',                10)
        self.declare_parameter('dt_mpc',            0.2)
        self.declare_parameter('v_cruise_ms',       11.0)
        self.declare_parameter('v_max_ms',          16.67)
        self.declare_parameter('v_min_curve_ms',    4.0)
        self.declare_parameter('curve_horizon_m',   20.0)
        self.declare_parameter('curve_gain',        80.0)
        self.declare_parameter('w_cte',             80.0)
        self.declare_parameter('w_heading',         40.0)
        self.declare_parameter('w_speed',           10.0)
        self.declare_parameter('w_energy',          0.006)
        self.declare_parameter('w_dFx',             0.0002)
        self.declare_parameter('w_ddelta',          4.0)   # was 8.0 — over-penalised steering
        self.declare_parameter('w_tCTE',            200.0)
        self.declare_parameter('w_tHeading',        80.0)
        self.declare_parameter('mpc_max_iter',      25)
        self.declare_parameter('gd_step',           0.5)
        self.declare_parameter('arm_c',             0.1)
        self.declare_parameter('arm_r',             0.5)
        self.declare_parameter('dFx_fd',            300.0)
        self.declare_parameter('dd_fd_deg',         3.0)
        self.declare_parameter('wp_spacing_m',      0.5)
        self.declare_parameter('search_fwd',        300)

        p = self.get_parameter

        # ── Build vehicle tuple ────────────────────────────────────────────────
        m       = p('mass').value
        Iz      = p('Iz').value
        lf      = p('lf').value
        lr      = p('lr').value
        Tw      = p('track_width').value
        Cf      = p('Cf').value
        Cr      = p('Cr').value
        Cd      = p('Cd').value
        Af      = p('Af').value
        Crr     = p('Crr').value
        rho     = p('rho').value
        g       = p('gravity').value
        fr      = p('front_drive_ratio').value
        eff_d   = p('eff_drive').value
        eff_r   = p('eff_regen').value
        P_aux   = p('P_aux_w').value

        self.veh_  = (m, Iz, lf, lr, Tw, Cf, Cr,
                      Cd, Af, Crr, rho, g,
                      fr, eff_d, eff_r, P_aux)

        self.eff_d_   = eff_d
        self.eff_r_   = eff_r
        self.E_bat_   = p('E_battery_kwh').value * 3.6e6  # J
        self.P_aux_   = P_aux
        self.Fx_max_  = p('Fx_max').value
        self.Fx_min_  = p('Fx_min').value
        self.dFx_max_ = p('dFx_max').value
        self.d_max_   = math.radians(p('max_steer_deg').value)
        self.dd_max_  = math.radians(p('ddelta_max_deg').value)
        self.Np_      = p('Np').value
        self.dt_      = p('dt_mpc').value
        self.v_crs_   = p('v_cruise_ms').value
        self.v_max_   = p('v_max_ms').value
        self.v_min_c_ = p('v_min_curve_ms').value
        self.c_hor_   = p('curve_horizon_m').value
        self.c_gain_  = p('curve_gain').value
        self.w_cte_   = p('w_cte').value
        self.w_head_  = p('w_heading').value
        self.w_spd_   = p('w_speed').value
        self.w_nrg_   = p('w_energy').value
        self.w_dFx_   = p('w_dFx').value
        self.w_ddl_   = p('w_ddelta').value
        self.w_tCTE_  = p('w_tCTE').value
        self.w_tHd_   = p('w_tHeading').value
        self.max_it_  = p('mpc_max_iter').value
        self.step0_   = p('gd_step').value
        self.arm_c_   = p('arm_c').value
        self.arm_r_   = p('arm_r').value
        self.dFx_fd_  = p('dFx_fd').value
        self.dd_fd_   = math.radians(p('dd_fd_deg').value)
        self.wp_sp_   = p('wp_spacing_m').value
        self.srch_    = p('search_fwd').value

        # ── State ──────────────────────────────────────────────────────────────
        self.X_    = 0.0; self.Y_   = 0.0; self.psi_ = 0.0
        self.vx_   = 0.0; self.vy_  = 0.0; self.r_   = 0.0
        self.wp_i_ = 0
        self.got_odom_  = False
        self.wps_       = None   # loaded from PathPlanner topic
        self.headings_  = None
        self.kappas_    = None
        self.last_t_    = None
        self.warm_Fx_   = np.zeros(self.Np_)
        self.warm_d_    = np.zeros(self.Np_)
        self.prev_Fx_   = 0.0
        self.prev_d_    = 0.0
        self.soc_       = 0.95
        self.gross_j_   = 0.0
        self.regen_j_   = 0.0
        self.dist_m_    = 0.0
        self.prev_xy_   = None
        self.finished_  = False
        self.startup_ctr_ = 0          # counts loop iterations since first run
        self.STARTUP_RAMP = 30         # iterations over which Stanley ramps to full (≈3 s)

        # ── Publishers ─────────────────────────────────────────────────────────
        Q = 10
        # → Throttle PI
        self.pub_vopt_  = self.create_publisher(Float64,
                            '/mpc/optimal_speed_ms',    Q)
        # → Steer PI (kept for debug/telemetry; no longer used for control)
        self.pub_dopt_  = self.create_publisher(Float64,
                            '/mpc/optimal_steer_rad',   Q)
        # → Vehicle Commander (direct MPC steering — bypasses Steer PI)
        self.pub_steer_ = self.create_publisher(Float64,
                            '/steering_command',        Q)
        self.pub_hz_v_  = self.create_publisher(Float64MultiArray,
                            '/mpc/horizon_speed',       Q)
        self.pub_dbg_   = self.create_publisher(String,
                            '/mpc/debug',               Q)
        self.pub_soc_   = self.create_publisher(Float64,
                            '/energy/soc',              Q)
        self.pub_pwr_   = self.create_publisher(Float64,
                            '/energy/power_kw',         Q)
        self.pub_cte_   = self.create_publisher(Float64,
                            '/mpc/cte',                 Q)
        self.pub_gross_ = self.create_publisher(Float64,
                            '/energy/gross_wh',         Q)
        self.pub_regen_ = self.create_publisher(Float64,
                            '/energy/regen_wh',         Q)

        # ── Subscribers ────────────────────────────────────────────────────────
        self.create_subscription(Odometry, '/carla/ego_vehicle/odometry',
                                 self._cb_odom, Q)
        self.create_subscription(Float64MultiArray, '/mpc/waypoints',
                                 self._cb_wp, Q)
        self.create_subscription(Float64MultiArray, '/mpc/path_heading',
                                 self._cb_head, Q)
        self.create_subscription(Float64MultiArray, '/mpc/path_curvature',
                                 self._cb_kap, Q)

        # ── 10 Hz control loop ─────────────────────────────────────────────────
        self.create_timer(0.1, self._loop)

        self.get_logger().info(
            f'=== MPC Optimizer Ready ===\n'
            f'  Vehicle : m={m:.0f}kg  Iz={Iz:.0f}kg·m²  '
            f'lf={lf}m  lr={lr}m  Tw={Tw}m\n'
            f'  Tyres   : Cf={Cf:.0f}N/rad  Cr={Cr:.0f}N/rad  Cx={p("Cx").value:.0f}N/slip\n'
            f'  Aero    : Cd={Cd}  Af={Af}m²\n'
            f'  Horizon : Np={self.Np_}  dt={self.dt_}s  '
            f'({self.Np_*self.dt_:.1f}s look-ahead)\n'
            f'  Weights : cte={self.w_cte_}  head={self.w_head_}  '
            f'spd={self.w_spd_}  energy={self.w_nrg_}'
        )

    # ── Callbacks ──────────────────────────────────────────────────────────────
    def _cb_odom(self, msg: Odometry):
        self.X_   = msg.pose.pose.position.x
        self.Y_   = msg.pose.pose.position.y
        self.psi_ = quat_to_yaw(msg.pose.pose.orientation)
        self.vx_  = msg.twist.twist.linear.x   # keep sign; abs() corrupts slip-angle calc
        self.vy_  = msg.twist.twist.linear.y
        self.r_   = msg.twist.twist.angular.z
        self.got_odom_ = True

    def _cb_wp(self, msg: Float64MultiArray):
        flat = np.array(msg.data)
        N    = len(flat) // 2
        self.wps_ = flat.reshape(N, 2)

    def _cb_head(self, msg: Float64MultiArray):
        self.headings_ = np.array(msg.data)

    def _cb_kap(self, msg: Float64MultiArray):
        self.kappas_ = np.array(msg.data)

    # ── Waypoint helpers ───────────────────────────────────────────────────────
    def _nearest_wp(self):
        N = len(self.wps_)
        best_d, best_i = float('inf'), self.wp_i_
        for di in range(self.srch_):
            i = (self.wp_i_ + di) % N
            d = math.hypot(self.X_ - self.wps_[i, 0],
                           self.Y_ - self.wps_[i, 1])
            if d < best_d:
                best_d, best_i = d, i
            elif d > best_d + 10.0 and di > 20:
                break
        return best_i, best_d

    def _curve_speed(self, wi):
        N = len(self.wps_)
        accum, mk, i = 0.0, 0.0, wi
        for _ in range(self.srch_):
            i2 = (i + 1) % N
            accum += math.hypot(self.wps_[i2, 0] - self.wps_[i, 0],
                                 self.wps_[i2, 1] - self.wps_[i, 1])
            if accum > self.c_hor_:
                break
            mk = max(mk, abs(self.kappas_[i]))
            i  = i2
        return float(np.clip(self.v_crs_ / (1.0 + self.c_gain_ * mk),
                             self.v_min_c_, self.v_max_))

    def _reference_trajectory(self, ni):
        N = len(self.wps_)
        vr   = self._curve_speed(ni)
        step = max(1, int(vr * self.dt_ / self.wp_sp_))
        ref_xy  = np.empty((self.Np_ + 1, 2))
        ref_psi = np.empty(self.Np_ + 1)
        ref_vx  = np.empty(self.Np_ + 1)
        for k in range(self.Np_ + 1):
            i = (ni + k * step) % N
            ref_xy[k]  = self.wps_[i]
            ref_psi[k] = self.headings_[i]
            ref_vx[k]  = self._curve_speed(i)
        return ref_xy, ref_psi, ref_vx

    # ── Energy accounting ──────────────────────────────────────────────────────
    def _update_energy(self, Pbat: float, dt: float):
        self.soc_ = float(np.clip(
            self.soc_ - Pbat * dt / self.E_bat_, 0.0, 1.0))
        if Pbat > 0:
            self.gross_j_ += Pbat * dt
        else:
            self.regen_j_ -= Pbat * dt
        if self.prev_xy_ is not None:
            dd = math.hypot(self.X_ - self.prev_xy_[0],
                            self.Y_ - self.prev_xy_[1])
            if dd < self.vx_ * dt * 3.0 + 1.0:
                self.dist_m_ += dd
        self.prev_xy_ = (self.X_, self.Y_)

    def _pub_f64(self, pub, val: float):
        m = Float64(); m.data = float(val); pub.publish(m)

    # ── Main control loop ──────────────────────────────────────────────────────
    def _loop(self):
        if (not self.got_odom_ or self.wps_ is None
                or self.headings_ is None or self.kappas_ is None):
            return

        N = len(self.wps_)

        # On the very first run, search for the nearest heading-COMPATIBLE
        # waypoint so we don't accidentally enter a closed-loop path at a curve.
        # A waypoint is compatible if the car's heading is within ±90° of the
        # path direction at that waypoint.
        if self.prev_xy_ is None:
            best_d, best_i = float('inf'), 0
            for i in range(N):
                # Heading compatibility gate
                if abs(wrap(self.headings_[i] - self.psi_)) > math.pi / 2:
                    continue
                d = math.hypot(self.X_ - self.wps_[i, 0],
                               self.Y_ - self.wps_[i, 1])
                if d < best_d:
                    best_d, best_i = d, i

            # If heading filter rejected everything (rare), fall back to pure dist
            if best_d == float('inf'):
                dists = np.hypot(self.wps_[:, 0] - self.X_,
                                 self.wps_[:, 1] - self.Y_)
                best_i = int(np.argmin(dists))
                best_d = dists[best_i]
                self.get_logger().warn(
                    '[MPC] No heading-compatible wp found — using nearest by dist')

            self.wp_i_ = best_i
            self.get_logger().info(
                f'[MPC] Init wp search (heading-filtered) → wi={self.wp_i_} '
                f'dist={best_d:.1f}m '
                f'path_hdg={math.degrees(self.headings_[best_i]):.1f}° '
                f'car_hdg={math.degrees(self.psi_):.1f}°')

        now = self.get_clock().now()
        if self.last_t_ is None:
            self.last_t_ = now; return
        dt_real = (now - self.last_t_).nanoseconds * 1e-9
        self.last_t_ = now
        if dt_real <= 0.0 or dt_real > 1.0:
            return

        # 1. Nearest waypoint
        ni, cte_d = self._nearest_wp()
        self.wp_i_ = ni
        if ni >= N - 5:
            self.get_logger().info('=== Route complete ===')
            return

        # ── Geometric reference (computed early for warm-start AND telemetry) ──
        xr, yr   = self.wps_[ni]
        # Use headings_[ni-1] = heading OF the segment the car is currently ON
        # (from prev wp → corner).  headings_[ni] would be the heading FROM the
        # corner onward, which causes the controller to react to the turn BEFORE
        # the car has actually reached the corner (early pre-turn steering).
        seg_i    = max(ni - 1, 0)
        psi_r    = self.headings_[seg_i]
        # Signed CTE: positive → car is to the RIGHT of the path direction.
        cte_sgn  = ((self.X_ - xr) * math.sin(psi_r)
                    - (self.Y_ - yr) * math.cos(psi_r))
        head_err = wrap(self.psi_ - psi_r)

        # Stanley lateral controller:  δ = −ψ_err + arctan(k·e / vx)
        # Positive δ = LEFT turn (ISO vehicle / dynamic-model convention).
        # min-speed clamp is 2.0 m/s so angular correction doesn't blow up at
        # standstill (at vx=0, atan2(0.8*1m, 0.3) = 69° which is far too large).
        _k_s      = 0.4
        d_stanley_raw = float(np.clip(
            -head_err + math.atan2(_k_s * cte_sgn, max(abs(self.vx_), 2.0)),
            -self.d_max_, self.d_max_))

        # Startup ramp: linearly scale Stanley from 0→100% over STARTUP_RAMP
        # iterations so the car can't slam to full-lock steering at launch.
        self.startup_ctr_ += 1
        _ramp     = min(self.startup_ctr_ / self.STARTUP_RAMP, 1.0)
        d_stanley = d_stanley_raw * _ramp

        # 2. Reference trajectory
        ref_xy, ref_psi, ref_vx = self._reference_trajectory(ni)
        vref = float(ref_vx[0])

        # 3. Warm-start kick
        if np.all(np.abs(self.warm_Fx_) < 1.0) and vref > 1.0:
            m_, Crr_, g_, Cd_, Af_, rho_ = (
                self.veh_[0], self.veh_[9], self.veh_[11],
                self.veh_[7], self.veh_[8], self.veh_[10])
            Frr = Crr_ * m_ * g_ + 0.5 * rho_ * Cd_ * Af_ * self.vx_ ** 2
            Fx0 = float(np.clip(600.0 * (vref - self.vx_) + Frr,
                                self.Fx_min_, self.Fx_max_))
            self.warm_Fx_[:] = Fx0

        # Prime the δ warm-start with Stanley whenever MPC hasn't built steering.
        if np.all(np.abs(self.warm_d_) < math.radians(1.0)):
            self.warm_d_[:] = d_stanley

        # 4. Solve MPC
        t0 = time.time()
        Fx_seq, d_seq = solve_mpc(
            self.X_, self.Y_, self.psi_,
            self.vx_, self.vy_, self.r_,
            ref_xy, ref_psi, ref_vx,
            self.prev_Fx_, self.prev_d_,
            self.warm_Fx_,  self.warm_d_,
            self.dt_, self.veh_,
            self.Fx_min_, self.Fx_max_, self.dFx_max_,
            self.d_max_,  self.dd_max_,
            self.w_cte_, self.w_head_, self.w_spd_, self.w_nrg_,
            self.w_dFx_, self.w_ddl_, self.w_tCTE_, self.w_tHd_,
            dFx_fd=self.dFx_fd_, dd_fd=self.dd_fd_,
            max_iter=self.max_it_,
            step0=self.step0_, arm_c=self.arm_c_, arm_r=self.arm_r_)
        solve_ms = (time.time() - t0) * 1000.0

        self.warm_Fx_ = Fx_seq.copy()
        self.warm_d_  = d_seq.copy()
        Fx_opt = float(Fx_seq[0])
        d_opt  = float(d_seq[0])
        self.prev_Fx_ = Fx_opt
        self.prev_d_  = d_opt

        # Stanley fallback: if gradient-descent steering is negligible but the
        # path clearly requires a turn, override with Stanley output.
        if abs(d_opt) < math.radians(1.0) and abs(d_stanley) > math.radians(3.0):
            d_opt = d_stanley
            self.get_logger().warn(
                f'[MPC] δ≈0 → Stanley fallback {math.degrees(d_stanley):.1f}°',
                throttle_duration_sec=2.0)

        # 5. Energy accounting
        Pbat = battery_power(self.vx_, Fx_opt, self.eff_d_, self.eff_r_, self.P_aux_)
        self._update_energy(Pbat, dt_real)

        # 6. Publish outputs
        #    Optimal Speed  → Throttle PI
        self._pub_f64(self.pub_vopt_, vref)
        #    Optimal Angle  → telemetry topic (for debug)
        self._pub_f64(self.pub_dopt_, d_opt)
        #    Direct normalised steer → Vehicle Commander (bypasses Steer PI)
        #    Negate: ISO model δ>0 = LEFT, but CARLA ctrl.steer>0 = RIGHT
        steer_norm = float(np.clip(-d_opt / self.d_max_, -1.0, 1.0))
        self._pub_f64(self.pub_steer_, steer_norm)

        # 7. Telemetry
        traj = simulate_horizon(self.X_, self.Y_, self.psi_,
                                self.vx_, self.vy_, self.r_,
                                Fx_seq, d_seq, self.dt_, self.veh_)
        hz_msg = Float64MultiArray()
        hz_msg.data = list(traj[:, 3] * 3.6)
        self.pub_hz_v_.publish(hz_msg)

        gross_wh = self.gross_j_ / 3600.0
        regen_wh = self.regen_j_ / 3600.0
        net_wh   = gross_wh - regen_wh
        dist_km  = self.dist_m_ / 1000.0
        eff      = net_wh / dist_km if dist_km > 0.01 else 0.0

        self._pub_f64(self.pub_soc_,   self.soc_)
        self._pub_f64(self.pub_pwr_,   Pbat / 1000.0)
        self._pub_f64(self.pub_cte_,   cte_d)
        self._pub_f64(self.pub_gross_, gross_wh)
        self._pub_f64(self.pub_regen_, regen_wh)

        # xr, yr, psi_r, cte_sgn already computed above before the MPC solve.
        dbg = (f'[{ni}/{N}] '
               f'vx={self.vx_*3.6:.1f}km/h vy={self.vy_:.2f} r={math.degrees(self.r_):.1f}°/s | '
               f'vref={vref*3.6:.1f}km/h Fx={Fx_opt:.0f}N δ={math.degrees(d_opt):.1f}° | '
               f'CTE={cte_sgn:.2f}m SoC={self.soc_*100:.1f}% '
               f'P={Pbat/1000:.1f}kW η={eff:.0f}Wh/km Regen={regen_wh:.1f}Wh '
               f'[{solve_ms:.0f}ms]')
        sm = String(); sm.data = dbg
        self.pub_dbg_.publish(sm)
        self.get_logger().info(dbg, throttle_duration_sec=1.0)


# ─── Entry point ──────────────────────────────────────────────────────────────
def main():
    rclpy.init()
    node = MPCOptimizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
