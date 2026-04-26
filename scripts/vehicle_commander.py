#!/usr/bin/env python3
"""
vehicle_commander.py — Command Assembler → /carla/ego_vehicle/vehicle_control_cmd
Package: mpc_dynamic_control

Thesis: Energy Optimization on Autonomous Car using Model Predictive Control

Single publisher to CARLA. Subscribes to the three PI outputs (matching ROS1
topic naming convention from the thesis Control.cpp) and assembles one
CarlaEgoVehicleControl message.

                                                   (matches ROS1)
  ThrottlePI  →  /throttle_command  (Float64) ─────────┐
  ThrottlePI  →  /brake_command     (Float64) ─────────┤
  SteerPI     →  /steering_command  (Float64) ─────────┤
  (internal)  →  /gear_command      (String)  ─────────┤
                                                        ▼
                                           VehicleCommander
                                                        │
                                                        ▼
                           /carla/ego_vehicle/vehicle_control_cmd
                                    (CarlaEgoVehicleControl)

ROS1 equivalent (Control.cpp):
    cmd_vel_pub  = nh.advertise<CarlaEgoVehicleControl>("/carla/.../vehicle_control_cmd")
    throtle_pub  = nh.advertise<Float64>("/throttle_command")
    steering_pub = nh.advertise<Float64>("/steering_command")
    gear_pub     = nh.advertise<String>("/gear_command")
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String
from carla_msgs.msg import CarlaEgoVehicleControl


class VehicleCommanderNode(Node):
    """
    Assembles throttle, brake, steer (+ gear) into a single CarlaEgoVehicleControl
    and publishes it at a fixed rate.
    This is the ONLY node that publishes to the CARLA control topic.
    """

    def __init__(self):
        super().__init__('vehicle_commander')

        self.declare_parameter('publish_hz', 20.0)
        self.declare_parameter('timeout_s',   0.5)

        pub_hz        = self.get_parameter('publish_hz').value
        self.timeout_ = self.get_parameter('timeout_s').value

        # Latest values
        self.throttle_ = 0.0
        self.brake_    = 0.0
        self.steer_    = 0.0
        self.gear_     = 1    # forward

        # Timestamps for staleness detection
        import time
        self._time  = time.time
        self._t_thr = 0.0
        self._t_brk = 0.0
        self._t_str = 0.0

        Q = 10
        # ── Single CARLA publisher ──────────────────────────────────────────────
        self.pub_ctrl_ = self.create_publisher(
            CarlaEgoVehicleControl,
            '/carla/ego_vehicle/vehicle_control_cmd', Q)
        self.pub_dbg_  = self.create_publisher(String,
            '/vehicle_commander/debug', Q)

        # ── Subscribers (ROS1-compatible topic names) ───────────────────────────
        self.create_subscription(Float64, '/throttle_command',
                                 self._cb_throttle, Q)
        self.create_subscription(Float64, '/brake_command',
                                 self._cb_brake,    Q)
        self.create_subscription(Float64, '/steering_command',
                                 self._cb_steer,    Q)
        self.create_subscription(String,  '/gear_command',
                                 self._cb_gear,     Q)

        # ── Output timer ───────────────────────────────────────────────────────
        period = 1.0 / max(pub_hz, 1.0)
        self.create_timer(period, self._publish)

        self.get_logger().info(
            f'[VehicleCommander] Ready @ {pub_hz:.0f} Hz\n'
            f'  Inputs  \u2190 /throttle_command   (Float64)\n'
            f'            /brake_command      (Float64)\n'
            f'            /steering_command   (Float64)\n'
            f'            /gear_command       (String)\n'
            f'  Output  \u2192 /carla/ego_vehicle/vehicle_control_cmd')

    # ── Callbacks ──────────────────────────────────────────────────────────────
    def _cb_throttle(self, msg: Float64):
        self.throttle_ = float(msg.data)
        self._t_thr    = self._time()

    def _cb_brake(self, msg: Float64):
        self.brake_  = float(msg.data)
        self._t_brk  = self._time()

    def _cb_steer(self, msg: Float64):
        self.steer_  = float(msg.data)
        self._t_str  = self._time()

    def _cb_gear(self, msg: String):
        """Parse gear string: 'forward'|'reverse'|'neutral' → integer gear."""
        g = msg.data.strip().lower()
        if g in ('reverse', 'r'):
            self.gear_ = -1
        elif g in ('neutral', 'n'):
            self.gear_ = 0
        else:
            self.gear_ = 1    # forward (default)

    # ── Assemble and publish ───────────────────────────────────────────────────
    def _publish(self):
        now = self._time()

        # Zero output if signal is stale (PI node not running or lagging)
        thr_ok = (now - self._t_thr) < self.timeout_
        brk_ok = (now - self._t_brk) < self.timeout_
        str_ok = (now - self._t_str) < self.timeout_

        throttle = self.throttle_ if thr_ok else 0.0
        brake    = self.brake_    if brk_ok else 0.0
        steer    = self.steer_    if str_ok else 0.0

        # Safety: resolve simultaneous throttle + brake (dominant signal wins)
        if throttle > 0.0 and brake > 0.0:
            if throttle >= brake:
                brake = 0.0
            else:
                throttle = 0.0

        ctrl                   = CarlaEgoVehicleControl()
        ctrl.throttle          = float(throttle)
        ctrl.brake             = float(brake)
        ctrl.steer             = float(steer)
        ctrl.hand_brake        = False
        ctrl.reverse           = (self.gear_ == -1)
        ctrl.manual_gear_shift = False
        ctrl.gear              = abs(self.gear_)
        self.pub_ctrl_.publish(ctrl)

        dbg = String()
        dbg.data = (f'VehicleCommander: '
                    f'thr={throttle:.3f}  brk={brake:.3f}  '
                    f'steer={steer:.3f}  gear={self.gear_}  '
                    f'[thr_ok={thr_ok} brk_ok={brk_ok} str_ok={str_ok}]')
        self.pub_dbg_.publish(dbg)
        self.get_logger().info(dbg.data, throttle_duration_sec=1.0)


# ─── Entry point ──────────────────────────────────────────────────────────────
def main():
    rclpy.init()
    node = VehicleCommanderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
