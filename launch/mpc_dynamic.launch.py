#!/usr/bin/env python3
"""
mpc_dynamic.launch.py
Package: mpc_dynamic_control

Thesis: Energy Optimization on Autonomous Car using Model Predictive Control

Launch file — starts all nodes in the block diagram:

  .csv (Path Planning)
      └─► Optimizer (MPC)
              ├─► Optimal Speed ─► Throttle PI ──►┐
              └─► Steer Norm (normalised) ─────────┤  (direct, no Steer PI)
                                                   ▼
                                          Vehicle Commander ─► CARLA
                                               │
                                          Vehicle Odometry (feedback)
                                               └──────────────────► MPC

"""

import os
from launch                            import LaunchDescription
from launch.actions                    import (DeclareLaunchArgument,
                                               LogInfo)
from launch.substitutions              import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions                import Node
from launch_ros.substitutions          import FindPackageShare
from ament_index_python.packages       import get_package_share_directory


PKG = 'mpc_dynamic_control'


def generate_launch_description():

    # ── Declare arguments ──────────────────────────────────────────────────────
    csv_arg = DeclareLaunchArgument(
        'csv_path',
        default_value=os.path.join(
            get_package_share_directory(PKG), 'data', 'waypoint4_adjust_8.csv'),
        description='Absolute path to the waypoint CSV file'
    )

    params_arg = DeclareLaunchArgument(
        'params_file',
        default_value=PathJoinSubstitution(
            [FindPackageShare(PKG), 'config', 'params.yaml']),
        description='Path to params.yaml'
    )

    csv_path   = LaunchConfiguration('csv_path')
    params_file = LaunchConfiguration('params_file')

    # ── Nodes ──────────────────────────────────────────────────────────────────

    # Block 1: .csv (Path Planning)
    path_planner_node = Node(
        package    = PKG,
        executable = 'path_planner.py',
        name       = 'path_planner',
        output     = 'screen',
        parameters = [
            params_file,
            {'csv_path': csv_path,
             'negate_csv_y': False,   # CSV is in CARLA world frame (Y already negative going south)
             'publish_hz': 1.0}
        ],
        emulate_tty = True,
    )

    # Block 2: Optimizer (MPC)
    mpc_optimizer_node = Node(
        package    = PKG,
        executable = 'mpc_optimizer.py',
        name       = 'mpc_optimizer',
        output     = 'screen',
        parameters = [params_file],
        emulate_tty = True,
    )

    # Block 3: Optimal Speed (Throttle Control) → Throttle PI
    throttle_pi_node = Node(
        package    = PKG,
        executable = 'throttle_pi.py',
        name       = 'throttle_pi',
        output     = 'screen',
        parameters = [params_file],
        emulate_tty = True,
    )


    # Command Assembler: merges throttle + brake + steer → CarlaEgoVehicleControl
    vehicle_commander_node = Node(
        package    = PKG,
        executable = 'vehicle_commander.py',
        name       = 'vehicle_commander',
        output     = 'screen',
        parameters = [params_file],
        emulate_tty = True,
    )

    # Block 5: Vehicle Dynamics & Object Detection (closed-loop feedback)
    vehicle_dynamics_node = Node(
        package    = PKG,
        executable = 'vehicle_dynamics.py',
        name       = 'vehicle_dynamics',
        output     = 'screen',
        parameters = [params_file],
        emulate_tty = True,
    )

    # Energy Monitor (logging & telemetry)
    energy_monitor_node = Node(
        package    = PKG,
        executable = 'energy_monitor.py',
        name       = 'energy_monitor',
        output     = 'screen',
        parameters = [params_file],
        emulate_tty = True,
    )

    return LaunchDescription([
        csv_arg,
        params_arg,
        LogInfo(msg='=== Launching mpc_dynamic_control ==='),
        LogInfo(msg='  Block order: PathPlanner → MPC Optimizer → '
                    'SteerNorm(direct) + ThrottlePI → VehicleCommander → CARLA'),
        path_planner_node,
        mpc_optimizer_node,
        throttle_pi_node,
        vehicle_commander_node,
        vehicle_dynamics_node,
        energy_monitor_node,
    ])
