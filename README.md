# mpc_dynamic_control

**Thesis:** Energy Optimization on Autonomous Car using Model Predictive Control  
**Author:** linuxandhika

---

## Block Diagram

```
.csv (Path Planning)
        │
        ▼
  Optimizer (MPC)
        │
   ┌────┴────────────────┐
   │                     │
   ▼                     ▼
Optimal Speed       Optimal Angle
(Throttle Control)  (Steer Control)
   │                     │
   ▼                     ▼
Throttle PI         Steer PI
   │                     │
   └──────────┬──────────┘
              ▼
   Vehicle Dynamics &
   Object Detection
              │
       Vehicle Odometry
       (feedback to MPC)
```

---

## Vehicle Parameters

| Symbol | Value | Description |
|--------|-------|-------------|
| m      | 2089 kg      | Vehicle Mass |
| Iz     | 2500 kg·m²   | Yaw Moment of Inertia |
| lf     | 1.539 m      | CG to Front Axle |
| lr     | 1.421 m      | CG to Rear Axle |
| Cf     | 40 000 N/rad | Front tyre cornering stiffness |
| Cr     | 45 000 N/rad | Rear tyre cornering stiffness |
| Cx     | 150 000 N/slip | Longitudinal tyre stiffness per tyre |
| Tw     | 1.69 m       | Track Width |
| Cd     | 0.28         | Drag Coefficient |
| Af     | 2.37 m²      | Frontal Area |

---

## Mathematical Model

### Equation of The Model

**Longitudinal:**
```
ẋ = vy·ψ̇ + (1/m)·(Fxfl + Fxfr + Fxrl + Fxrr + Fxext)
```

**Lateral:**
```
ẏ = vx·ψ̇ + (1/m)·(Fyfl + Fyfr + Fyrl + Fyrr + Fyext)
```

**Yaw:**
```
ψ̈ = (1/Iz)·[ (Fxfl + Fxfr)·sin(δ)·lf
              − (Fyfl + Fyfr)·cos(δ)·lf
              + (Fyrl + Fyrr)·lr
              + Tw(Fxfl − Fxfr)/2
              + Tw(Fxrl − Fxrr)/2
              + Mext ]
```

### MPC State & Input

| Vector | Definition |
|--------|-----------|
| State  | s = [X, Y, ψ, vx, vy, r]   — 6 states |
| Input  | u = [Fx, δ]                — 2 inputs |

### MPC Cost Function

```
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
```

**Optimizer:** Projected Gradient Descent + Armijo Backtracking Line Search

---

## Package Structure

```
mpc_dynamic_control/
├── CMakeLists.txt
├── package.xml
├── config/
│   └── params.yaml          ← All vehicle & MPC parameters
├── data/
│   └── waypoint4_adjust_8.csv
├── launch/
│   └── mpc_dynamic.launch.py
└── scripts/
    ├── path_planner.py      ← Block: .csv (Path Planning)
    ├── mpc_optimizer.py     ← Block: Optimizer (MPC)
    ├── throttle_pi.py       ← Block: Throttle PI
    ├── steer_pi.py          ← Block: Steer PI
    ├── vehicle_dynamics.py  ← Block: Vehicle Dynamics & Object Detection
    └── energy_monitor.py    ← Energy logging & telemetry
```

---

## ROS2 Topic Graph

```
/mpc/waypoints            ← path_planner → mpc_optimizer
/mpc/path_heading         ← path_planner → mpc_optimizer
/mpc/path_curvature       ← path_planner → mpc_optimizer

/mpc/optimal_speed_ms     ← mpc_optimizer → throttle_pi
/mpc/optimal_steer_rad    ← mpc_optimizer → steer_pi

/steer_pi/steer_cmd       ← steer_pi → throttle_pi
/carla/.../vehicle_control_cmd  ← throttle_pi → CARLA

/carla/.../odometry       ← CARLA → vehicle_dynamics → mpc_optimizer (feedback)

/energy/power_kw          ← mpc_optimizer → energy_monitor
/energy/soc               ← mpc_optimizer → energy_monitor
/energy/gross_wh          ← mpc_optimizer → energy_monitor
/energy/regen_wh          ← mpc_optimizer → energy_monitor
```

---

## Build & Run

```bash
# From your workspace root
cd ~/tugasAkhir
colcon build --packages-select mpc_dynamic_control
source install/setup.bash

# Launch (with default CSV)
ros2 launch mpc_dynamic_control mpc_dynamic.launch.py

# Launch (custom CSV)
ros2 launch mpc_dynamic_control mpc_dynamic.launch.py \
    csv_path:=/path/to/your/waypoints.csv
```

---

## Tuning Guide

All parameters are in `config/params.yaml`. Key tuning knobs:

| Parameter | Effect |
|-----------|--------|
| `w_energy` | ↑ increases energy saving, ↓ prioritises tracking |
| `w_cte` | Cross-track error penalty |
| `w_heading` | Heading alignment penalty |
| `Np` | MPC horizon (longer = smoother but slower) |
| `v_cruise_ms` | Cruise speed target [m/s] |
| `throttle_pi/Kp`, `Ki` | Speed PI gains |
| `steer_pi/Kp`, `Ki` | Steer PI gains |
