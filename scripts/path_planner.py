#!/usr/bin/env python3
"""
path_planner.py — Block: .csv (Path Planning)
Package: mpc_dynamic_control

Reads a waypoint CSV file and publishes the planned path to other nodes.
This is the first block in the block diagram feed-forward path.

Published topics:
  /mpc/waypoints              (Float64MultiArray)  — flattened [x0,y0,x1,y1,...]
  /mpc/path_heading           (Float64MultiArray)  — per-wp heading [rad]
  /mpc/path_curvature         (Float64MultiArray)  — per-wp curvature κ [1/m]
"""

import csv
import math
import os

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg   import Float64MultiArray, String
from ament_index_python.packages import get_package_share_directory


# ─── Helpers ──────────────────────────────────────────────────────────────────
def _find_csv(declared: str) -> str:
    """Search for the waypoint CSV in several candidate locations."""
    candidates = [
        declared,
        os.path.join(get_package_share_directory('mpc_dynamic_control'),
                     'data', 'waypoint4_adjust_8.csv'),
        os.path.expanduser('~/tugasAkhir/src/waypoint4_adjust_8.csv'),
        os.path.expanduser('~/shell_ws/src/mpc_energy_control/data/waypoint4_adjust_8.csv'),
        '/home/linuxandhika/tugasAkhir/src/waypoint4_adjust_8.csv',
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return candidates[1]   # installed share path (best effort)


def _load_csv(path: str, negate_y: bool) -> np.ndarray:
    """Load CSV, returning Nx2 float64 array of (x, y) waypoints."""
    pts = []
    with open(path, newline='') as f:
        sample = f.read(512); f.seek(0)
        delim  = ';' if ';' in sample else ','
        reader = csv.DictReader(f, delimiter=delim)
        for row in reader:
            keys = list(row.keys())
            xk   = next((c for c in keys if c.strip().lower().startswith('x')), None)
            yk   = next((c for c in keys if c.strip().lower().startswith('y')), None)
            if xk is None or yk is None:
                continue
            x = float(row[xk])
            y = float(row[yk])
            if negate_y:
                y = -y
            pts.append([x, y])
    return np.array(pts, dtype=np.float64)


def _compute_headings(wps: np.ndarray) -> np.ndarray:
    """Per-waypoint heading angle in [rad]."""
    N = len(wps)
    headings = np.zeros(N)
    for i in range(N - 1):
        headings[i] = math.atan2(wps[i+1, 1] - wps[i, 1],
                                  wps[i+1, 0] - wps[i, 0])
    headings[-1] = headings[-2]
    return headings


def _compute_curvatures(wps: np.ndarray) -> np.ndarray:
    """Per-waypoint Menger curvature κ [1/m]."""
    N = len(wps)
    kappa = np.zeros(N)
    for i in range(1, N - 1):
        ax, ay = wps[i-1]; bx, by = wps[i]; cx, cy = wps[i+1]
        ab = math.hypot(bx-ax, by-ay)
        bc = math.hypot(cx-bx, cy-by)
        ca = math.hypot(ax-cx, ay-cy)
        area2 = abs((bx-ax)*(cy-ay) - (cx-ax)*(by-ay))
        denom = ab * bc * ca
        kappa[i] = area2 / denom if denom > 1e-9 else 0.0
    kappa[0] = kappa[1]; kappa[-1] = kappa[-2]
    return kappa


# ─── Node ─────────────────────────────────────────────────────────────────────
class PathPlannerNode(Node):
    """
    Reads a .csv waypoint file and continuously publishes the full path so that
    the downstream MPC Optimizer can reference it for trajectory tracking.
    """

    def __init__(self):
        super().__init__('path_planner')

        self.declare_parameter('csv_path',     '')
        self.declare_parameter('negate_csv_y', False)
        self.declare_parameter('publish_hz',   1.0)   # path rarely changes

        csv_path  = self.get_parameter('csv_path').value
        negate_y  = self.get_parameter('negate_csv_y').value
        pub_hz    = self.get_parameter('publish_hz').value

        resolved  = _find_csv(csv_path)
        self.wps_     = _load_csv(resolved, negate_y)
        self.headings_= _compute_headings(self.wps_)
        self.kappas_  = _compute_curvatures(self.wps_)

        N = len(self.wps_)
        self.get_logger().info(
            f'[PathPlanner] Loaded {N} waypoints from {resolved}\n'
            f'  Start : ({self.wps_[0,0]:.2f}, {self.wps_[0,1]:.2f})\n'
            f'  End   : ({self.wps_[-1,0]:.2f}, {self.wps_[-1,1]:.2f})'
        )

        Q = 5
        self.pub_wp_   = self.create_publisher(Float64MultiArray,
                                                '/mpc/waypoints',     Q)
        self.pub_head_ = self.create_publisher(Float64MultiArray,
                                                '/mpc/path_heading',  Q)
        self.pub_kap_  = self.create_publisher(Float64MultiArray,
                                                '/mpc/path_curvature',Q)
        self.pub_info_ = self.create_publisher(String,
                                                '/path_planner/info', Q)

        period = 1.0 / max(pub_hz, 0.1)
        self.create_timer(period, self._publish)

    # ── Publish ───────────────────────────────────────────────────────────────
    def _publish(self):
        def _fa(data: np.ndarray) -> Float64MultiArray:
            msg = Float64MultiArray()
            msg.data = data.tolist()
            return msg

        # Flatten [(x0,y0),(x1,y1),...] → [x0,y0,x1,y1,...]
        flat = self.wps_.flatten()
        self.pub_wp_.publish(_fa(flat))
        self.pub_head_.publish(_fa(self.headings_))
        self.pub_kap_.publish(_fa(self.kappas_))

        info = String()
        info.data = f'PathPlanner: {len(self.wps_)} waypoints published'
        self.pub_info_.publish(info)


# ─── Entry point ──────────────────────────────────────────────────────────────
def main():
    rclpy.init()
    node = PathPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
