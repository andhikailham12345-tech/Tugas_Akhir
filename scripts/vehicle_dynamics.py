#!/usr/bin/env python3
"""
vehicle_dynamics.py — Block: Vehicle Dynamics & Object Detection (state observer)
Package: mpc_dynamic_control

Thesis: Energy Optimization on Autonomous Car using Model Predictive Control

This node bridges CARLA's LIDAR/Radar/Camera object detection data with the
vehicle dynamics state, feeding the Vehicle Odometry signal back to the MPC
Optimizer (closing the feedback loop in the block diagram).

Block diagram role:
  Input  ← CARLA sensors (LIDAR, Radar, Camera → object detection)
  Input  ← CARLA odometry
  Output → /carla/ego_vehicle/odometry   (Vehicle Odometry back to MPC)
  Output → /object_detection/lead_car    (lead vehicle data to MPC)
  Output → /vehicle_state/full           (full 6-state vector for logging)

Published topics:
  /vehicle_state/speed_ms        (Float64)  vx [m/s]
  /vehicle_state/lateral_ms      (Float64)  vy [m/s]
  /vehicle_state/yaw_rate        (Float64)  r  [rad/s]
  /vehicle_state/heading         (Float64)  ψ  [rad]
  /vehicle_state/full            (Float64MultiArray)  [X, Y, ψ, vx, vy, r]
  /object_detection/lead_car     (Float64MultiArray)  [x, y, vx_lead]

Subscribed topics:
  /carla/ego_vehicle/odometry            (Odometry)
  /carla/ego_vehicle/lidar               (PointCloud2, optional)
  /carla/ego_vehicle/radar               (PointCloud2, optional)
  /carla/ego_vehicle/rgb_camera/image    (Image, optional)
"""

import math

import rclpy
from rclpy.node import Node
from nav_msgs.msg    import Odometry
from std_msgs.msg    import Float64, Float64MultiArray, String
from sensor_msgs.msg import PointCloud2


# ─── Helpers ──────────────────────────────────────────────────────────────────
def quat_to_yaw(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


# ─── Node ─────────────────────────────────────────────────────────────────────
class VehicleDynamicsNode(Node):
    """
    State observer and object-detection bridge.

    Reads CARLA odometry, extracts the full 6-state vector [X, Y, ψ, vx, vy, r],
    and publishes it for the MPC Optimizer's feedback loop.

    Also processes sensor data (LIDAR / Radar) to detect a lead vehicle and
    publish its position/velocity so the MPC can incorporate safety constraints.
    """

    def __init__(self):
        super().__init__('vehicle_dynamics')

        self.declare_parameter('mass',            2089.0)
        self.declare_parameter('Iz',              2500.0)
        self.declare_parameter('lf',              1.539)
        self.declare_parameter('lr',              1.421)
        self.declare_parameter('Cf',              40000.0)
        self.declare_parameter('Cr',              45000.0)
        self.declare_parameter('Cx',              150000.0)
        self.declare_parameter('track_width',     1.69)
        self.declare_parameter('Cd',              0.28)
        self.declare_parameter('Af',              2.37)
        self.declare_parameter('Crr',             0.0034)
        self.declare_parameter('rho',             1.225)
        self.declare_parameter('gravity',         9.81)
        self.declare_parameter('publish_rate_hz', 20.0)

        p               = self.get_parameter
        self.m_         = p('mass').value
        self.Iz_        = p('Iz').value
        self.lf_        = p('lf').value
        self.lr_        = p('lr').value
        self.Cf_        = p('Cf').value
        self.Cr_        = p('Cr').value
        self.Cx_        = p('Cx').value
        self.Tw_        = p('track_width').value
        self.Cd_        = p('Cd').value
        self.Af_        = p('Af').value
        self.Crr_       = p('Crr').value
        self.rho_       = p('rho').value
        self.g_         = p('gravity').value
        pub_hz          = p('publish_rate_hz').value

        # 6-state vehicle state
        self.X_   = 0.0; self.Y_   = 0.0; self.psi_ = 0.0
        self.vx_  = 0.0; self.vy_  = 0.0; self.r_   = 0.0
        self.got_odom_ = False

        # Object detection: lead vehicle state [x_rel, y_rel, vx_lead]
        self.lead_ = None   # None = no object detected

        Q = 10
        # ── Publishers ─────────────────────────────────────────────────────────
        self.pub_vx_    = self.create_publisher(Float64,
                            '/vehicle_state/speed_ms',   Q)
        self.pub_vy_    = self.create_publisher(Float64,
                            '/vehicle_state/lateral_ms', Q)
        self.pub_r_     = self.create_publisher(Float64,
                            '/vehicle_state/yaw_rate',   Q)
        self.pub_psi_   = self.create_publisher(Float64,
                            '/vehicle_state/heading',    Q)
        self.pub_full_  = self.create_publisher(Float64MultiArray,
                            '/vehicle_state/full',       Q)
        self.pub_lead_  = self.create_publisher(Float64MultiArray,
                            '/object_detection/lead_car',Q)
        self.pub_aero_  = self.create_publisher(Float64,
                            '/vehicle_state/aero_drag_n',Q)
        self.pub_info_  = self.create_publisher(String,
                            '/vehicle_dynamics/info',    Q)

        # ── Subscribers ────────────────────────────────────────────────────────
        self.create_subscription(Odometry,
            '/carla/ego_vehicle/odometry', self._cb_odom,  Q)
        # LIDAR / Radar for object detection (graceful degradation if absent)
        try:
            self.create_subscription(PointCloud2,
                '/carla/ego_vehicle/lidar', self._cb_lidar, Q)
        except Exception:
            pass
        try:
            self.create_subscription(PointCloud2,
                '/carla/ego_vehicle/radar', self._cb_radar, Q)
        except Exception:
            pass

        # ── Periodic publish ───────────────────────────────────────────────────
        period = 1.0 / max(pub_hz, 1.0)
        self.create_timer(period, self._publish)

        self.get_logger().info(
            f'[VehicleDynamics] Ready\n'
            f'  m={self.m_}kg  Iz={self.Iz_}kg·m²  '
            f'lf={self.lf_}m  lr={self.lr_}m\n'
            f'  Cf={self.Cf_}N/rad  Cr={self.Cr_}N/rad  Cx={self.Cx_}N/slip\n'
            f'  Cd={self.Cd_}  Af={self.Af_}m²  Tw={self.Tw_}m\n'
            f'  Publishing @ {pub_hz:.0f} Hz'
        )

    # ── Odometry callback ──────────────────────────────────────────────────────
    def _cb_odom(self, msg: Odometry):
        """Extract full 6-state vector from CARLA odometry."""
        self.X_   = msg.pose.pose.position.x
        self.Y_   = msg.pose.pose.position.y
        self.psi_ = quat_to_yaw(msg.pose.pose.orientation)
        self.vx_  = abs(msg.twist.twist.linear.x)
        self.vy_  = msg.twist.twist.linear.y
        self.r_   = msg.twist.twist.angular.z
        self.got_odom_ = True

    # ── Sensor callbacks ───────────────────────────────────────────────────────
    def _cb_lidar(self, msg: PointCloud2):
        """
        Process LIDAR point cloud to detect lead vehicle.
        Simplified: find closest cluster ahead in ±30° cone.
        Full implementation would use euclidean clustering.
        """
        # Placeholder — full LIDAR clustering can be added here
        pass

    def _cb_radar(self, msg: PointCloud2):
        """
        Process Radar returns to detect lead vehicle distance and velocity.
        CARLA Radar provides (altitude, azimuth, depth, velocity) tuples.
        """
        # Placeholder — parse CARLA radar detections here
        pass

    # ── Periodic state broadcaster ─────────────────────────────────────────────
    def _publish(self):
        if not self.got_odom_:
            return

        def _f64(pub, v: float):
            m = Float64(); m.data = float(v); pub.publish(m)

        _f64(self.pub_vx_,  self.vx_)
        _f64(self.pub_vy_,  self.vy_)
        _f64(self.pub_r_,   self.r_)
        _f64(self.pub_psi_, self.psi_)

        # Full 6-state vector
        full = Float64MultiArray()
        full.data = [self.X_, self.Y_, self.psi_,
                     self.vx_, self.vy_, self.r_]
        self.pub_full_.publish(full)

        # Aerodynamic drag force [N]  (for monitoring)
        Faero = 0.5 * self.rho_ * self.Cd_ * self.Af_ * self.vx_ ** 2
        _f64(self.pub_aero_, Faero)

        # Lead vehicle (if detected)
        if self.lead_ is not None:
            ld = Float64MultiArray()
            ld.data = list(self.lead_)
            self.pub_lead_.publish(ld)

        # Info string
        info = String()
        info.data = (f'VehicleDynamics: '
                     f'vx={self.vx_*3.6:.1f}km/h  '
                     f'vy={self.vy_:.2f}m/s  '
                     f'r={math.degrees(self.r_):.1f}°/s  '
                     f'ψ={math.degrees(self.psi_):.1f}°  '
                     f'Faero={Faero:.0f}N')
        self.pub_info_.publish(info)
        self.get_logger().info(info.data, throttle_duration_sec=2.0)


# ─── Entry point ──────────────────────────────────────────────────────────────
def main():
    rclpy.init()
    node = VehicleDynamicsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
