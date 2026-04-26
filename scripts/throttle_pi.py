#!/usr/bin/env python3
"""
throttle_pi.py — Block: Throttle PI (Optimal Speed Control)
Package: mpc_dynamic_control

Thesis: Energy Optimization on Autonomous Car using Model Predictive Control

PI controller for longitudinal (speed) tracking.
Publishes throttle and brake as separate Float64 topics.
The VehicleCommander node assembles them with the steer command
into the final CarlaEgoVehicleControl message.

Block diagram role:
  Input  ← /mpc/optimal_speed_ms         (Optimal Speed from MPC Optimizer)
  Input  ← /carla/ego_vehicle/odometry    (speed feedback — Vehicle Odometry)
  Output → /throttle_command              (Float64, [0, 1])   ← matches ROS1
  Output → /brake_command                 (Float64, [0, 1])   ← matches ROS1

PI Control Law:
  e(t)    = v_ref(t) − v_actual(t)
  u(t)    = Kp·e(t) + Ki·∫e(τ)dτ     (with anti-windup clamp)
  throttle = clip(u,  0, 1)   if u ≥ 0
  brake    = clip(−u, 0, 1)   if u < 0
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64, String


class ThrottlePINode(Node):
    """
    Proportional-Integral speed controller.
    Outputs throttle and brake separately so that VehicleCommander
    can merge them with the steer command before sending to CARLA.
    """

    def __init__(self):
        super().__init__('throttle_pi')

        self.declare_parameter('Kp',           0.5)
        self.declare_parameter('Ki',           0.1)
        self.declare_parameter('dt',           0.05)
        self.declare_parameter('output_min',   0.0)
        self.declare_parameter('output_max',   1.0)
        self.declare_parameter('anti_windup',  True)
        self.declare_parameter('windup_limit', 5.0)

        p = self.get_parameter
        self.Kp_   = p('Kp').value
        self.Ki_   = p('Ki').value
        self.dt_   = p('dt').value
        self.omin_ = p('output_min').value
        self.omax_ = p('output_max').value
        self.aw_   = p('anti_windup').value
        self.wlim_ = p('windup_limit').value

        # State
        self.v_ref_    = 0.0
        self.v_actual_ = 0.0
        self.integral_ = 0.0
        self.got_ref_  = False
        self.got_odom_ = False

        Q = 10
        # ── Publishers ─────────────────────────────────────────────────────────
        self.pub_thr_ = self.create_publisher(Float64,
                            '/throttle_command',         Q)   # mirrors ROS1
        self.pub_brk_ = self.create_publisher(Float64,
                            '/brake_command',            Q)   # mirrors ROS1
        self.pub_err_ = self.create_publisher(Float64,
                            '/throttle_pi/speed_error',  Q)
        self.pub_dbg_ = self.create_publisher(String,
                            '/throttle_pi/debug',        Q)

        # ── Subscribers ────────────────────────────────────────────────────────
        self.create_subscription(Float64,
            '/mpc/optimal_speed_ms',        self._cb_vref, Q)
        self.create_subscription(Odometry,
            '/carla/ego_vehicle/odometry',  self._cb_odom, Q)

        self.create_timer(self.dt_, self._loop)

        self.get_logger().info(
            f'[ThrottlePI] Ready — Kp={self.Kp_}  Ki={self.Ki_}  '
            f'dt={self.dt_}s  anti_windup={self.aw_}\n'
            f'  Output → /throttle_command  /brake_command')

    # ── Callbacks ──────────────────────────────────────────────────────────────
    def _cb_vref(self, msg: Float64):
        self.v_ref_   = msg.data
        self.got_ref_ = True

    def _cb_odom(self, msg: Odometry):
        self.v_actual_ = abs(msg.twist.twist.linear.x)
        self.got_odom_ = True

    # ── PI Control Loop ────────────────────────────────────────────────────────
    def _loop(self):
        if not self.got_ref_ or not self.got_odom_:
            return

        e = self.v_ref_ - self.v_actual_

        # Integral with anti-windup
        self.integral_ += e * self.dt_
        if self.aw_:
            self.integral_ = max(-self.wlim_, min(self.wlim_, self.integral_))

        u = self.Kp_ * e + self.Ki_ * self.integral_

        throttle = min(self.omax_, max(self.omin_,  u)) if u >= 0.0 else 0.0
        brake    = min(self.omax_, max(self.omin_, -u)) if u <  0.0 else 0.0

        # Publish throttle and brake separately
        thr_msg = Float64(); thr_msg.data = float(throttle)
        brk_msg = Float64(); brk_msg.data = float(brake)
        err_msg = Float64(); err_msg.data = float(e)
        self.pub_thr_.publish(thr_msg)
        self.pub_brk_.publish(brk_msg)
        self.pub_err_.publish(err_msg)

        dbg = String()
        dbg.data = (f'ThrottlePI: vref={self.v_ref_*3.6:.1f}km/h  '
                    f'vact={self.v_actual_*3.6:.1f}km/h  '
                    f'e={e:.3f}  I={self.integral_:.3f}  u={u:.3f}  '
                    f'thr={throttle:.3f}  brk={brake:.3f}')
        self.pub_dbg_.publish(dbg)
        self.get_logger().info(dbg.data, throttle_duration_sec=1.0)


# ─── Entry point ──────────────────────────────────────────────────────────────
def main():
    rclpy.init()
    node = ThrottlePINode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
