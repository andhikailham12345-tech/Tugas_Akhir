#!/usr/bin/env python3
"""
simple_path_follower.py — Standalone Pure-Pursuit Path Follower
Package: mpc_dynamic_control

Thesis: Energy Optimization on Autonomous Car using Model Predictive Control

Reads waypoints4_adjust_8.csv and drives the CARLA ego vehicle along the path
using ONLY geometric pure-pursuit steering. No MPC, no PI controllers.

Algorithm:
  1. Load all waypoints from CSV at startup.
  2. At each timer tick, read the vehicle's current (x, y, yaw) from odometry.
  3. Find the "look-ahead" waypoint: the first waypoint that is at least
     LOOKAHEAD_DIST metres ahead of the vehicle.
  4. Calculate the pure-pursuit steering angle:
       alpha   = angle from vehicle heading to look-ahead point
       delta   = atan2(2 * L * sin(alpha), LOOKAHEAD_DIST)
     where L is the wheelbase.
  5. Normalise steer to [-1, 1] using steer = delta / MAX_STEER_RAD.
  6. Apply a fixed throttle (constant speed open-loop control).
  7. Publish CarlaEgoVehicleControl directly — no extra nodes needed.

Topics:
  Subscribe : /carla/ego_vehicle/odometry  (nav_msgs/Odometry)
  Publish   : /carla/ego_vehicle/vehicle_control_cmd  (carla_msgs/CarlaEgoVehicleControl)

Run:
  ros2 run mpc_dynamic_control simple_path_follower
"""

import math
import csv
import os

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from carla_msgs.msg import CarlaEgoVehicleControl
from ament_index_python.packages import get_package_share_directory

# ─── Tunable Parameters ────────────────────────────────────────────────────────
LOOKAHEAD_DIST  = 8.0      # [m]  look-ahead distance for pure-pursuit
WHEELBASE       = 2.875    # [m]  CARLA Lincoln MKZ wheelbase
MAX_STEER_RAD   = math.radians(70.0)  # [rad] CARLA physical steer limit
THROTTLE        = 0.50     # [0-1] constant throttle (≈ 3–4 m/s in CARLA)
CONTROL_HZ      = 20.0     # [Hz] control loop frequency
ARRIVAL_DIST    = 3.0      # [m]  stop this close to the last waypoint
# ───────────────────────────────────────────────────────────────────────────────


def load_waypoints(filepath: str) -> list:
    """
    Parse the CSV with a ';'-separated header line  X_new;Y_new
    and return a list of (x, y) tuples.
    """
    waypoints = []
    with open(filepath, newline='') as f:
        reader = csv.reader(f, delimiter=';')
        header = next(reader)  # skip header row
        for row in reader:
            if len(row) < 2:
                continue
            try:
                x = float(row[0])
                y = float(row[1])
                waypoints.append((x, y))
            except ValueError:
                continue
    return waypoints


def quat_to_yaw(q) -> float:
    """Convert ROS quaternion to yaw angle [rad]."""
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


class SimplePathFollowerNode(Node):
    """
    Pure-pursuit path follower.  No MPC, no PI — just geometry.
    """

    def __init__(self):
        super().__init__('simple_path_follower')

        # ── Load waypoints ──────────────────────────────────────────────────────
        csv_path = os.path.join(
            get_package_share_directory('mpc_dynamic_control'),
            'data', 'waypoint4_adjust_8.csv'
        )
        self.waypoints_ = load_waypoints(csv_path)
        self.get_logger().info(
            f'[SimplePathFollower] Loaded {len(self.waypoints_)} waypoints from:\n  {csv_path}')

        # ── State ───────────────────────────────────────────────────────────────
        self.x_   = 0.0
        self.y_   = 0.0
        self.yaw_ = 0.0
        self.has_odom_ = False
        self.wp_idx_   = 0          # index of the current search start
        self.finished_ = False

        # ── Publisher ───────────────────────────────────────────────────────────
        self.pub_ctrl_ = self.create_publisher(
            CarlaEgoVehicleControl,
            '/carla/ego_vehicle/vehicle_control_cmd',
            10)

        # ── Subscriber ──────────────────────────────────────────────────────────
        self.create_subscription(
            Odometry,
            '/carla/ego_vehicle/odometry',
            self._cb_odom,
            10)

        # ── Control timer ───────────────────────────────────────────────────────
        self.create_timer(1.0 / CONTROL_HZ, self._loop)

        self.get_logger().info(
            f'[SimplePathFollower] Running — '
            f'lookahead={LOOKAHEAD_DIST}m  throttle={THROTTLE}  '
            f'wheelbase={WHEELBASE}m')

    # ── Odometry callback ───────────────────────────────────────────────────────
    def _cb_odom(self, msg: Odometry):
        self.x_   = msg.pose.pose.position.x
        self.y_   = msg.pose.pose.position.y
        self.yaw_ = quat_to_yaw(msg.pose.pose.orientation)
        self.has_odom_ = True

    # ── Control loop ────────────────────────────────────────────────────────────
    def _loop(self):
        if not self.has_odom_:
            self.get_logger().warn('[SimplePathFollower] Waiting for odometry…',
                                   throttle_duration_sec=2.0)
            return

        if self.finished_:
            self._publish(throttle=0.0, brake=1.0, steer=0.0)
            return

        # ── Advance wp_idx_ so we skip waypoints already behind us ─────────────
        # Update the nearest waypoint index to avoid getting stuck
        min_dist = float('inf')
        near_idx = self.wp_idx_
        search_end = min(self.wp_idx_ + 200, len(self.waypoints_))
        for i in range(self.wp_idx_, search_end):
            wx, wy = self.waypoints_[i]
            d = math.hypot(wx - self.x_, wy - self.y_)
            if d < min_dist:
                min_dist = d
                near_idx = i
        self.wp_idx_ = near_idx

        # ── Check if we reached the final waypoint ──────────────────────────────
        last_x, last_y = self.waypoints_[-1]
        dist_to_end = math.hypot(last_x - self.x_, last_y - self.y_)
        if dist_to_end < ARRIVAL_DIST:
            self.get_logger().info('[SimplePathFollower] ✓ Reached destination — stopping.')
            self.finished_ = True
            self._publish(throttle=0.0, brake=1.0, steer=0.0)
            return

        # ── Find look-ahead waypoint ────────────────────────────────────────────
        lookahead_wp = None
        for i in range(self.wp_idx_, len(self.waypoints_)):
            wx, wy = self.waypoints_[i]
            d = math.hypot(wx - self.x_, wy - self.y_)
            if d >= LOOKAHEAD_DIST:
                lookahead_wp = (wx, wy)
                break

        # If no waypoint is far enough (near end of path), use the last one
        if lookahead_wp is None:
            lookahead_wp = self.waypoints_[-1]

        # ── Pure-pursuit steering ───────────────────────────────────────────────
        lx, ly = lookahead_wp
        # angle from vehicle frame to the look-ahead point
        dx = lx - self.x_
        dy = ly - self.y_
        angle_to_target = math.atan2(dy, dx)
        alpha = angle_to_target - self.yaw_
        # wrap to [-pi, pi]
        alpha = (alpha + math.pi) % (2.0 * math.pi) - math.pi

        # Pure-pursuit formula: δ = atan2(2 * L * sin(α), ld)
        ld = math.hypot(dx, dy)
        ld = max(ld, 0.1)  # guard against division by zero
        delta = math.atan2(2.0 * WHEELBASE * math.sin(alpha), ld)

        # Normalise: CARLA steer > 0 = RIGHT, delta > 0 = LEFT (math convention)
        steer_norm = -delta / MAX_STEER_RAD
        steer_norm = max(-1.0, min(1.0, steer_norm))

        self._publish(throttle=THROTTLE, brake=0.0, steer=steer_norm)

        self.get_logger().info(
            f'pos=({self.x_:.1f},{self.y_:.1f})  '
            f'yaw={math.degrees(self.yaw_):.1f}°  '
            f'target=({lx:.1f},{ly:.1f})  '
            f'alpha={math.degrees(alpha):.1f}°  '
            f'steer={steer_norm:.3f}  '
            f'wp={self.wp_idx_}/{len(self.waypoints_)}',
            throttle_duration_sec=0.5)

    # ── Publish helper ──────────────────────────────────────────────────────────
    def _publish(self, throttle: float, brake: float, steer: float):
        ctrl = CarlaEgoVehicleControl()
        ctrl.throttle          = float(throttle)
        ctrl.brake             = float(brake)
        ctrl.steer             = float(steer)
        ctrl.hand_brake        = False
        ctrl.reverse           = False
        ctrl.manual_gear_shift = False
        ctrl.gear              = 1
        self.pub_ctrl_.publish(ctrl)


# ─── Entry point ──────────────────────────────────────────────────────────────
def main():
    rclpy.init()
    node = SimplePathFollowerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
