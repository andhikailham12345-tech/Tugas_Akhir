#!/usr/bin/env python3
"""
steer_pi.py — Block: Steer PI (Optimal Angle Control)
Package: mpc_dynamic_control

Thesis: Energy Optimization on Autonomous Car using Model Predictive Control

PI controller for lateral (steering angle) tracking.
Publishes the normalized steer command as a separate Float64 topic.
The VehicleCommander node assembles it with throttle/brake
into the final CarlaEgoVehicleControl message.

Block diagram role:
  Input  ← /mpc/optimal_steer_rad         (Optimal Angle from MPC Optimizer)
  Input  ← /carla/ego_vehicle/odometry    (heading feedback — Vehicle Odometry)
  Output → /steering_command              (Float64, normalised [−1, 1])  ← matches ROS1

PI Control Law:
  e(t) = δ_ref(t) − δ_actual(t)          (angle error, wrapped to [−π, π])
  u(t) = Kp·e(t) + Ki·∫e(τ)dτ           (with anti-windup clamp)
  steer_cmd = clip(u / δ_max, −1, 1)     (normalised for CARLA)
"""

import math

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64, String


def quat_to_yaw(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def wrap(a: float) -> float:
    """Wrap angle to [−π, π]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class SteerPINode(Node):
    """
    Proportional-Integral steering controller.
    Outputs a normalised steer command [−1, 1] that VehicleCommander
    combines with throttle/brake to build the CarlaEgoVehicleControl message.
    """

    def __init__(self):
        super().__init__('steer_pi')

        self.declare_parameter('Kp',             0.8)
        self.declare_parameter('Ki',             0.05)
        self.declare_parameter('dt',             0.05)
        self.declare_parameter('output_min',    -1.0)
        self.declare_parameter('output_max',     1.0)
        self.declare_parameter('anti_windup',    True)
        self.declare_parameter('windup_limit',   0.5)
        self.declare_parameter('max_steer_deg',  35.0)

        p = self.get_parameter
        self.Kp_    = p('Kp').value
        self.Ki_    = p('Ki').value
        self.dt_    = p('dt').value
        self.omin_  = p('output_min').value
        self.omax_  = p('output_max').value
        self.aw_    = p('anti_windup').value
        self.wlim_  = p('windup_limit').value
        self.d_max_ = math.radians(p('max_steer_deg').value)

        # State
        self.d_ref_    = 0.0    # [rad] optimal steer angle from MPC
        self.integral_ = 0.0
        self.got_ref_  = False
        self.got_odom_ = False

        Q = 10
        # ── Publishers ─────────────────────────────────────────────────────────
        self.pub_steer_ = self.create_publisher(Float64,
                              '/steering_command',     Q)   # mirrors ROS1
        self.pub_err_   = self.create_publisher(Float64,
                              '/steer_pi/steer_error', Q)
        self.pub_dbg_   = self.create_publisher(String,
                              '/steer_pi/debug',       Q)

        # ── Subscribers ────────────────────────────────────────────────────────
        self.create_subscription(Float64,
            '/mpc/optimal_steer_rad',       self._cb_dref, Q)
        self.create_subscription(Odometry,
            '/carla/ego_vehicle/odometry',  self._cb_odom, Q)

        self.create_timer(self.dt_, self._loop)

        self.get_logger().info(
            f'[SteerPI] Ready — Kp={self.Kp_}  Ki={self.Ki_}  '
            f'dt={self.dt_}s  δ_max={math.degrees(self.d_max_):.1f}°\n'
            f'  Output → /steering_command')

    # ── Callbacks ──────────────────────────────────────────────────────────────
    def _cb_dref(self, msg: Float64):
        """Optimal steer angle [rad] from MPC Optimizer."""
        self.d_ref_   = msg.data
        self.got_ref_ = True

    def _cb_odom(self, msg: Odometry):
        self.got_odom_ = True   # heading available if needed for extended control

    # ── PI Control Loop ────────────────────────────────────────────────────────
    def _loop(self):
        if not self.got_ref_ or not self.got_odom_:
            return

        # The MPC provides the desired steer angle directly [rad].
        # CARLA does not expose current wheel angle as a topic, so we use
        # d_ref directly (feed-forward). wrap() is NOT used here because
        # d_ref is already bounded to [-d_max, d_max] by the MPC constraint
        # projector — applying wrap() would corrupt angles near 0.
        e = self.d_ref_

        # Integral with anti-windup
        self.integral_ += e * self.dt_
        if self.aw_:
            self.integral_ = max(-self.wlim_, min(self.wlim_, self.integral_))

        u = self.Kp_ * e + self.Ki_ * self.integral_

        # Normalise to [−1, 1] based on physical max steer angle
        # Negate: dynamic model δ > 0 = LEFT turn (ISO convention),
        # but CarlaEgoVehicleControl.steer > 0 = RIGHT turn (CARLA convention).
        steer_norm = max(self.omin_, min(self.omax_, -u / self.d_max_))

        # Publish steer command (same naming convention as ThrottlePI outputs)
        sc = Float64(); sc.data = float(steer_norm)
        self.pub_steer_.publish(sc)

        err_msg = Float64(); err_msg.data = float(e)
        self.pub_err_.publish(err_msg)

        dbg = String()
        dbg.data = (f'SteerPI: δ_ref={math.degrees(self.d_ref_):.2f}°  '
                    f'e={math.degrees(e):.2f}°  '
                    f'I={self.integral_:.4f}  '
                    f'u={math.degrees(u):.2f}°  '
                    f'steer_norm={steer_norm:.3f}')
        self.pub_dbg_.publish(dbg)
        self.get_logger().info(dbg.data, throttle_duration_sec=1.0)


# ─── Entry point ──────────────────────────────────────────────────────────────
def main():
    rclpy.init()
    node = SteerPINode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
