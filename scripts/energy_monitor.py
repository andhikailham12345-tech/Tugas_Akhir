#!/usr/bin/env python3
"""
energy_monitor.py — Real-Time Energy & Control Dashboard
Package: mpc_dynamic_control

Thesis: Energy Optimization on Autonomous Car using Model Predictive Control

Live matplotlib dashboard — 8 panels:
  Row 1: [Battery Power]  [State of Charge]  [Speed]
  Row 2: [Cumulative Energy]  [Efficiency]   [Steering Angle]
  Row 3: [Throttle / Brake]   [XY Trajectory (reference + actual)]

Subscribed topics:
  /carla/ego_vehicle/odometry              (Odometry)
  /carla/ego_vehicle/vehicle_control_cmd   (CarlaEgoVehicleControl)
  /energy/power_kw                         (Float64)
  /energy/soc                              (Float64)
  /energy/gross_wh                         (Float64)
  /energy/regen_wh                         (Float64)
  /mpc/optimal_steer_rad                   (Float64)
  /mpc/waypoints                           (Float64MultiArray)  — reference path

Published topics:
  /energy/net_wh                           (Float64)
  /energy/efficiency_wh_km                 (Float64)
  /energy/summary                          (String)
"""

import math
import threading
import time
from collections import deque

import matplotlib
matplotlib.use('TkAgg')          # change to Qt5Agg if TkAgg is unavailable
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
import numpy as np

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64, Float64MultiArray, String

try:
    from carla_msgs.msg import CarlaEgoVehicleControl
    HAS_CARLA_CTRL = True
except ImportError:
    HAS_CARLA_CTRL = False

# ── Buffer size ────────────────────────────────────────────────────────────────
MAX_PTS  = 1500   # ≈ 150 s at 10 Hz
MAX_TRAJ = 5000   # XY trajectory points


# ═════════════════════════════════════════════════════════════════════════════
# ROS2 Node
# ═════════════════════════════════════════════════════════════════════════════
class EnergyMonitorNode(Node):

    def __init__(self):
        super().__init__('energy_monitor')

        # ── Parameters ─────────────────────────────────────────────────────────
        self.declare_parameter('mass',           2089.0)
        self.declare_parameter('Cd',             0.28)
        self.declare_parameter('Af',             2.37)
        self.declare_parameter('Crr',            0.0034)
        self.declare_parameter('eff_drive',      0.90)
        self.declare_parameter('eff_regen',      0.75)
        self.declare_parameter('rho',            1.225)
        self.declare_parameter('gravity',        9.81)
        self.declare_parameter('P_aux_w',        500.0)
        self.declare_parameter('E_battery_kwh',  100.0)
        self.declare_parameter('Fx_max',         7000.0)
        self.declare_parameter('Fx_regen_max',   5000.0)
        self.declare_parameter('log_interval',   50)
        self.declare_parameter('max_steer_deg',  35.0)

        p = self.get_parameter
        self.eff_d_      = p('eff_drive').value
        self.eff_r_      = p('eff_regen').value
        self.P_aux_      = p('P_aux_w').value
        self.E_bat_      = p('E_battery_kwh').value * 3.6e6
        self.log_N_      = p('log_interval').value
        self.d_max_deg_  = p('max_steer_deg').value

        # ── Live scalars ────────────────────────────────────────────────────────
        self._lock       = threading.Lock()
        self.power_kw_   = 0.0
        self.soc_        = 1.0
        self.gross_wh_   = 0.0
        self.regen_wh_   = 0.0
        self.dist_m_     = 0.0
        self.vx_         = 0.0
        self.throttle_   = 0.0
        self.brake_      = 0.0
        self.steer_norm_ = 0.0     # normalised [−1, 1]  from vehicle_control_cmd
        self.steer_mpc_  = 0.0    # [deg]  from MPC optimal_steer_rad
        self.prev_xy_    = None
        self.step_       = 0
        self.t_start_    = time.time()

        # ── Time-series history ─────────────────────────────────────────────────
        D = dict(maxlen=MAX_PTS)
        self.h_t_       = deque(**D)
        self.h_power_   = deque(**D)
        self.h_soc_     = deque(**D)
        self.h_speed_   = deque(**D)
        self.h_gross_   = deque(**D)
        self.h_regen_   = deque(**D)
        self.h_net_     = deque(**D)
        self.h_eff_     = deque(**D)
        self.h_throttle_= deque(**D)
        self.h_brake_   = deque(**D)
        self.h_steer_n_ = deque(**D)   # normalised steer [-1, 1]
        self.h_steer_d_ = deque(**D)   # MPC steer [deg]

        # ── XY trajectory ───────────────────────────────────────────────────────
        self.traj_x_    = deque(maxlen=MAX_TRAJ)
        self.traj_y_    = deque(maxlen=MAX_TRAJ)
        self.traj_v_    = deque(maxlen=MAX_TRAJ)   # speed for colour mapping
        self.ref_x_     = []   # reference path (static after first message)
        self.ref_y_     = []

        # ── Publishers ─────────────────────────────────────────────────────────
        Q = 10
        self.pub_net_  = self.create_publisher(Float64, '/energy/net_wh',           Q)
        self.pub_eff_  = self.create_publisher(Float64, '/energy/efficiency_wh_km', Q)
        self.pub_sum_  = self.create_publisher(String,  '/energy/summary',          Q)

        # ── Subscribers ────────────────────────────────────────────────────────
        self.create_subscription(Odometry,
            '/carla/ego_vehicle/odometry',     self._cb_odom,    Q)
        self.create_subscription(Float64,
            '/energy/power_kw',                self._cb_power,   Q)
        self.create_subscription(Float64,
            '/energy/soc',                     self._cb_soc,     Q)
        self.create_subscription(Float64,
            '/energy/gross_wh',                self._cb_gross,   Q)
        self.create_subscription(Float64,
            '/energy/regen_wh',                self._cb_regen,   Q)
        self.create_subscription(Float64,
            '/mpc/optimal_steer_rad',          self._cb_steer_mpc, Q)
        self.create_subscription(Float64MultiArray,
            '/mpc/waypoints',                  self._cb_waypoints, Q)

        # CarlaEgoVehicleControl (throttle, brake, steer)
        if HAS_CARLA_CTRL:
            from carla_msgs.msg import CarlaEgoVehicleControl
            self.create_subscription(CarlaEgoVehicleControl,
                '/carla/ego_vehicle/vehicle_control_cmd',
                self._cb_ctrl, Q)
        else:
            # Fallback: read from steer_pi
            self.create_subscription(Float64,
                '/steer_pi/steer_cmd',         self._cb_steer_norm, Q)

        # ── 10 Hz data timer ───────────────────────────────────────────────────
        self.create_timer(0.1, self._loop)

        self.get_logger().info(
            f'[EnergyMonitor] Dashboard ready — '
            f'{p("E_battery_kwh").value} kWh  '
            f'η_d={self.eff_d_}  η_r={self.eff_r_}')

    # ── Callbacks ──────────────────────────────────────────────────────────────
    def _cb_odom(self, msg: Odometry):
        x  = msg.pose.pose.position.x
        y  = msg.pose.pose.position.y
        vx = abs(msg.twist.twist.linear.x)
        with self._lock:
            self.vx_ = vx
            if self.prev_xy_ is not None:
                dd = math.hypot(x - self.prev_xy_[0], y - self.prev_xy_[1])
                if dd < vx * 0.15 + 1.0:
                    self.dist_m_ += dd
            self.prev_xy_ = (x, y)
            self.traj_x_.append(x)
            self.traj_y_.append(y)
            self.traj_v_.append(vx * 3.6)   # km/h

    def _cb_power(self, msg: Float64):
        with self._lock:
            self.power_kw_ = msg.data

    def _cb_soc(self, msg: Float64):
        with self._lock:
            self.soc_ = msg.data

    def _cb_gross(self, msg: Float64):
        with self._lock:
            self.gross_wh_ = msg.data

    def _cb_regen(self, msg: Float64):
        with self._lock:
            self.regen_wh_ = msg.data

    def _cb_steer_mpc(self, msg: Float64):
        """MPC optimal steer angle [rad] → convert to degrees."""
        with self._lock:
            self.steer_mpc_ = math.degrees(msg.data)

    def _cb_steer_norm(self, msg: Float64):
        """Normalised steer from SteerPI [-1, 1]."""
        with self._lock:
            self.steer_norm_ = msg.data

    def _cb_ctrl(self, msg):
        """Full CarlaEgoVehicleControl — throttle, brake, steer."""
        with self._lock:
            self.throttle_   = msg.throttle
            self.brake_      = msg.brake
            self.steer_norm_ = msg.steer   # normalised [-1, 1]

    def _cb_waypoints(self, msg: Float64MultiArray):
        """Reference path from PathPlanner (only store once)."""
        with self._lock:
            if len(self.ref_x_) == 0 and len(msg.data) >= 4:
                flat = msg.data
                N    = len(flat) // 2
                self.ref_x_ = [flat[2*i]   for i in range(N)]
                self.ref_y_ = [flat[2*i+1] for i in range(N)]

    # ── 10 Hz data push ────────────────────────────────────────────────────────
    def _loop(self):
        with self._lock:
            power_kw   = self.power_kw_
            soc        = self.soc_
            gross_wh   = self.gross_wh_
            regen_wh   = self.regen_wh_
            dist_m     = self.dist_m_
            vx         = self.vx_
            throttle   = self.throttle_
            brake      = self.brake_
            steer_norm = self.steer_norm_
            steer_deg  = self.steer_mpc_

        self.step_ += 1
        elapsed = time.time() - self.t_start_
        net_wh  = gross_wh - regen_wh
        dist_km = dist_m / 1000.0
        eff     = net_wh / dist_km if dist_km > 0.01 else 0.0

        # Publish derived quantities
        def _f64(pub, v):
            m = Float64(); m.data = float(v); pub.publish(m)
        _f64(self.pub_net_, net_wh)
        _f64(self.pub_eff_, eff)

        # Append history
        with self._lock:
            self.h_t_.append(elapsed)
            self.h_power_.append(power_kw)
            self.h_soc_.append(soc * 100.0)
            self.h_speed_.append(vx * 3.6)
            self.h_gross_.append(gross_wh)
            self.h_regen_.append(regen_wh)
            self.h_net_.append(net_wh)
            self.h_eff_.append(eff)
            self.h_throttle_.append(throttle)
            self.h_brake_.append(brake)
            self.h_steer_n_.append(steer_norm)
            self.h_steer_d_.append(steer_deg)

        # Console summary
        if self.step_ % self.log_N_ == 0:
            summary = (
                f'[EnergyMonitor] t={elapsed:.1f}s  '
                f'v={vx*3.6:.1f}km/h  d={dist_km:.3f}km  '
                f'P={power_kw:.2f}kW  SoC={soc*100:.1f}%  '
                f'Net={net_wh:.1f}Wh  η={eff:.1f}Wh/km  '
                f'Regen={regen_wh:.1f}Wh  '
                f'Thr={throttle:.2f}  Brk={brake:.2f}  '
                f'δ={steer_deg:.1f}°'
            )
            sm = String(); sm.data = summary
            self.pub_sum_.publish(sm)
            self.get_logger().info(summary)

    # ── Thread-safe snapshot ───────────────────────────────────────────────────
    def snapshot(self):
        with self._lock:
            return {
                't':        list(self.h_t_),
                'power':    list(self.h_power_),
                'soc':      list(self.h_soc_),
                'speed':    list(self.h_speed_),
                'gross':    list(self.h_gross_),
                'regen':    list(self.h_regen_),
                'net':      list(self.h_net_),
                'eff':      list(self.h_eff_),
                'throttle': list(self.h_throttle_),
                'brake':    list(self.h_brake_),
                'steer_n':  list(self.h_steer_n_),
                'steer_d':  list(self.h_steer_d_),
                'traj_x':   list(self.traj_x_),
                'traj_y':   list(self.traj_y_),
                'traj_v':   list(self.traj_v_),
                'ref_x':    list(self.ref_x_),
                'ref_y':    list(self.ref_y_),
            }


# ═════════════════════════════════════════════════════════════════════════════
# Colour theme
# ═════════════════════════════════════════════════════════════════════════════
DARK_BG    = '#0d0f14'
PANEL_BG   = '#161922'
GRID_CLR   = '#252836'
TEXT_CLR   = '#dde1f0'
ACCENT     = '#5c9eff'

C_POWER    = '#ff6b6b'
C_REGEN    = '#4caf82'
C_SOC      = '#5c9eff'
C_SPEED    = '#ffd54f'
C_GROSS    = '#ef9a9a'
C_NET      = '#ce93d8'
C_EFF      = '#80cbc4'
C_THROTTLE = '#a5d6a7'
C_BRAKE    = '#ef9a9a'
C_STEER    = '#ffcc80'
C_STEER_M  = '#80d8ff'
C_REF      = '#444866'
C_TRAJ     = '#5c9eff'


def _style():
    plt.rcParams.update({
        'figure.facecolor':  DARK_BG,
        'axes.facecolor':    PANEL_BG,
        'axes.edgecolor':    GRID_CLR,
        'axes.labelcolor':   TEXT_CLR,
        'axes.titlecolor':   TEXT_CLR,
        'xtick.color':       TEXT_CLR,
        'ytick.color':       TEXT_CLR,
        'grid.color':        GRID_CLR,
        'grid.linestyle':    '--',
        'grid.alpha':        0.6,
        'text.color':        TEXT_CLR,
        'font.family':       'DejaVu Sans',
        'lines.linewidth':   1.6,
        'legend.fontsize':   7,
        'legend.framealpha': 0.25,
    })


def _line(ax, color, label='', lw=1.6, ls='-', zorder=3):
    ln, = ax.plot([], [], color=color, label=label,
                  linewidth=lw, linestyle=ls, zorder=zorder)
    return ln


def _panel(ax, title, ylabel, legend=True):
    ax.set_title(title, fontsize=9, fontweight='bold', pad=4)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_xlabel('Time [s]', fontsize=7)
    ax.grid(True)
    if legend:
        ax.legend(loc='upper left')


# ═════════════════════════════════════════════════════════════════════════════
# Dashboard
# ═════════════════════════════════════════════════════════════════════════════
class Dashboard:

    def __init__(self, node: EnergyMonitorNode):
        self.node      = node
        self._fills    = {}   # track fill_between polycollections by key

        _style()

        # ── Figure layout ──────────────────────────────────────────────────────
        self.fig = plt.figure(figsize=(18, 10), facecolor=DARK_BG)
        self.fig.canvas.manager.set_window_title(
            'MPC Energy & Control Dashboard')

        gs = gridspec.GridSpec(
            3, 3,
            figure=self.fig,
            hspace=0.52, wspace=0.38,
            left=0.05, right=0.97,
            top=0.92,  bottom=0.06,
        )

        # Row 0
        self.ax_pow  = self.fig.add_subplot(gs[0, 0])   # Battery Power
        self.ax_soc  = self.fig.add_subplot(gs[0, 1])   # SoC
        self.ax_spd  = self.fig.add_subplot(gs[0, 2])   # Speed

        # Row 1
        self.ax_nrg  = self.fig.add_subplot(gs[1, 0])   # Cumulative Energy
        self.ax_eff  = self.fig.add_subplot(gs[1, 1])   # Efficiency
        self.ax_str  = self.fig.add_subplot(gs[1, 2])   # Steering

        # Row 2
        self.ax_thr  = self.fig.add_subplot(gs[2, :])   # Throttle / Brake (spans bottom row)

        # ── Second Window: XY Trajectory ───────────────────────────────────────
        self.fig2 = plt.figure(figsize=(9, 9), facecolor=DARK_BG)
        self.fig2.canvas.manager.set_window_title('MPC Trajectory Map')
        self.ax_traj = self.fig2.add_subplot(111)

        # ── Lines ──────────────────────────────────────────────────────────────
        self.ln_pow   = _line(self.ax_pow,  C_POWER,    'Battery Power [kW]')
        self.ln_soc   = _line(self.ax_soc,  C_SOC,      'SoC [%]')
        self.ln_spd   = _line(self.ax_spd,  C_SPEED,    'Speed [km/h]')

        self.ln_gross = _line(self.ax_nrg,  C_GROSS,    'Gross [Wh]', lw=1.2)
        self.ln_regen = _line(self.ax_nrg,  C_REGEN,    'Regen [Wh]', lw=1.2)
        self.ln_net   = _line(self.ax_nrg,  C_NET,      'Net [Wh]',   lw=2.0, zorder=4)

        self.ln_eff   = _line(self.ax_eff,  C_EFF,      'η [Wh/km]')

        # Steering: normalised cmd + MPC optimal (deg on twin axis)
        self.ln_str_n = _line(self.ax_str,  C_STEER,    'Cmd (norm)', lw=1.4)
        self.ax_str2  = self.ax_str.twinx()
        self.ax_str2.tick_params(axis='y', colors=C_STEER_M)
        self.ax_str2.set_ylabel('MPC δ [°]', fontsize=8, color=C_STEER_M)
        self.ln_str_m = _line(self.ax_str2, C_STEER_M,  'MPC δ [°]',  lw=1.4, ls='--')

        # Throttle / Brake
        self.ln_thr   = _line(self.ax_thr,  C_THROTTLE, 'Throttle')
        self.ln_brk   = _line(self.ax_thr,  C_BRAKE,    'Brake')

        # Trajectory: reference path (static grey) + actual (speed-coloured)
        self.ref_line, = self.ax_traj.plot([], [], color=C_REF, lw=1.0,
                                            ls='--', label='Reference path',
                                            zorder=2)
        self.traj_line, = self.ax_traj.plot([], [], color=C_TRAJ, lw=2.0,
                                             label='Actual trajectory', zorder=3)
        self.car_dot,   = self.ax_traj.plot([], [], 'o', color='#ff6b6b',
                                             markersize=7, zorder=5,
                                             label='Vehicle')
        # Speed-coloured segment collection (drawn once; updated each frame)
        self._traj_coll = None

        # ── Status overlay (on trajectory panel) ───────────────────────────────
        self.status_txt = self.ax_traj.text(
            0.01, 0.97, '',
            transform=self.ax_traj.transAxes,
            ha='left', va='top', fontsize=7.5, color=TEXT_CLR,
            bbox=dict(boxstyle='round,pad=0.4', facecolor=PANEL_BG,
                      edgecolor=GRID_CLR, alpha=0.85)
        )

        # ── Panel styling ──────────────────────────────────────────────────────
        _panel(self.ax_pow,  'Battery Power',      'Power [kW]')
        _panel(self.ax_soc,  'State of Charge',    'SoC [%]')
        _panel(self.ax_spd,  'Vehicle Speed',      'Speed [km/h]')
        _panel(self.ax_nrg,  'Cumulative Energy',  'Energy [Wh]')
        _panel(self.ax_eff,  'Efficiency',         'η [Wh/km]')
        _panel(self.ax_str,  'Steering',           'Norm. Steer [-1,1]')
        _panel(self.ax_thr,  'Throttle / Brake',   'Command [0,1]')
        self.ax_traj.set_title('XY Trajectory', fontsize=9,
                                fontweight='bold', pad=4)
        self.ax_traj.set_xlabel('X [m]', fontsize=8)
        self.ax_traj.set_ylabel('Y [m]', fontsize=8)
        self.ax_traj.set_aspect('equal', adjustable='datalim')
        self.ax_traj.grid(True)
        self.ax_traj.legend(loc='lower right', fontsize=7)

        # Extra axis limits
        self.ax_soc.set_ylim(0, 105)
        self.ax_thr.set_ylim(-0.05, 1.05)
        self.ax_pow.axhline(0, color=GRID_CLR, lw=1.0)
        self.ax_str.set_ylim(-1.1, 1.1)

        # Colourbar for speed-coloured trajectory
        self._sm = plt.cm.ScalarMappable(
            cmap='plasma',
            norm=plt.Normalize(vmin=0, vmax=80))
        self._sm.set_array([])
        self._cbar = self.fig2.colorbar(
            self._sm, ax=self.ax_traj, pad=0.01, fraction=0.03)
        self._cbar.set_label('Speed [km/h]', fontsize=7, color=TEXT_CLR)
        self._cbar.ax.yaxis.set_tick_params(color=TEXT_CLR)
        plt.setp(plt.getp(self._cbar.ax.axes, 'yticklabels'),
                 color=TEXT_CLR, fontsize=7)

        self.fig.suptitle(
            'MPC Autonomous Vehicle — Energy & Control Dashboard',
            fontsize=13, fontweight='bold', color=ACCENT, y=0.975)

        self.anim = FuncAnimation(
            self.fig, self._update,
            interval=200, blit=False, cache_frame_data=False)

    # ── Helper: sync X range ───────────────────────────────────────────────────
    @staticmethod
    def _sync_x(ax, t):
        if len(t) < 2:
            return
        x0, x1 = t[0], max(t[-1], t[0] + 10)
        ax.set_xlim(x0, x1)
        ax.relim()
        ax.autoscale_view(scalex=False)

    # ── Helper: fill_between (removes old, adds new) ───────────────────────────
    def _fill(self, key, ax, x, y0, y1, color, alpha=0.18, where=None):
        if key in self._fills and self._fills[key]:
            try:
                self._fills[key].remove()
            except Exception:
                pass
        kw = dict(alpha=alpha, color=color)
        if where is not None:
            kw['where'] = where
        self._fills[key] = ax.fill_between(x, y0, y1, **kw)

    # ── Animation frame ────────────────────────────────────────────────────────
    def _update(self, _frame):
        d = self.node.snapshot()
        t = np.asarray(d['t'])
        if len(t) < 2:
            return

        # ── 1. Battery Power ───────────────────────────────────────────────────
        pow_ = np.asarray(d['power'])
        self.ln_pow.set_data(t, pow_)
        self._fill('pow_pos', self.ax_pow, t, 0, pow_,
                   C_POWER,  where=(pow_ >= 0))
        self._fill('pow_neg', self.ax_pow, t, 0, pow_,
                   C_REGEN,  where=(pow_ <  0))
        self._sync_x(self.ax_pow, t)

        # ── 2. State of Charge ─────────────────────────────────────────────────
        soc_ = np.asarray(d['soc'])
        last_soc = soc_[-1] if len(soc_) else 100.0
        self.ln_soc.set_color('#ff6b6b' if last_soc < 20 else C_SOC)
        self.ln_soc.set_data(t, soc_)
        self._fill('soc', self.ax_soc, t, 0, soc_, C_SOC)
        self.ax_soc.set_xlim(t[0], max(t[-1], t[0]+10))

        # Low-SoC warning band
        self._fill('soc_warn', self.ax_soc, t, 0,
                   np.full_like(t, 20.0), '#ff6b6b', alpha=0.08)

        # ── 3. Speed ───────────────────────────────────────────────────────────
        spd_ = np.asarray(d['speed'])
        self.ln_spd.set_data(t, spd_)
        self._fill('spd', self.ax_spd, t, 0, spd_, C_SPEED)
        self._sync_x(self.ax_spd, t)

        # ── 4. Cumulative Energy ────────────────────────────────────────────────
        self.ln_gross.set_data(t, d['gross'])
        self.ln_regen.set_data(t, d['regen'])
        self.ln_net.set_data(t,   d['net'])
        self._sync_x(self.ax_nrg, t)

        # ── 5. Efficiency ──────────────────────────────────────────────────────
        eff_ = np.asarray(d['eff'])
        self.ln_eff.set_data(t, eff_)
        self._fill('eff', self.ax_eff, t, 0, eff_, C_EFF)
        self._sync_x(self.ax_eff, t)

        # ── 6. Steering ────────────────────────────────────────────────────────
        sn_ = np.asarray(d['steer_n'])
        sd_ = np.asarray(d['steer_d'])
        self.ln_str_n.set_data(t, sn_)
        self.ln_str_m.set_data(t, sd_)
        self.ax_str.set_xlim(t[0], max(t[-1], t[0]+10))
        self.ax_str2.set_xlim(t[0], max(t[-1], t[0]+10))
        if len(sd_):
            margin = max(abs(sd_).max() * 1.2, 5.0)
            self.ax_str2.set_ylim(-margin, margin)
        # Zero-line
        self.ax_str.axhline(0, color=GRID_CLR, lw=0.8)
        # Shading for left/right steer
        self._fill('str_r', self.ax_str, t, 0, np.clip(sn_, 0, 1),
                   C_STEER, alpha=0.15)
        self._fill('str_l', self.ax_str, t, np.clip(sn_, -1, 0), 0,
                   C_STEER_M, alpha=0.15)

        # ── 7. Throttle / Brake ────────────────────────────────────────────────
        thr_ = np.asarray(d['throttle'])
        brk_ = np.asarray(d['brake'])
        self.ln_thr.set_data(t, thr_)
        self.ln_brk.set_data(t, brk_)
        self._fill('thr', self.ax_thr, t, 0, thr_,  C_THROTTLE)
        self._fill('brk', self.ax_thr, t, 0, -brk_, C_BRAKE)
        self.ax_thr.set_xlim(t[0], max(t[-1], t[0]+10))

        # ── 8. XY Trajectory ───────────────────────────────────────────────────
        tx  = np.asarray(d['traj_x'])
        ty  = np.asarray(d['traj_y'])
        tv  = np.asarray(d['traj_v'])
        rx  = d['ref_x']
        ry  = d['ref_y']

        # Reference path
        if rx:
            self.ref_line.set_data(rx, ry)

        if len(tx) >= 2:
            # Speed-coloured trajectory using LineCollection
            pts    = np.c_[tx, ty].reshape(-1, 1, 2)
            segs   = np.concatenate([pts[:-1], pts[1:]], axis=1)
            speeds = 0.5 * (tv[:-1] + tv[1:])

            if self._traj_coll is not None:
                self._traj_coll.remove()
            lc = LineCollection(segs, cmap='plasma',
                                norm=plt.Normalize(vmin=0, vmax=80),
                                linewidth=2.0, zorder=3)
            lc.set_array(speeds)
            self._traj_coll = self.ax_traj.add_collection(lc)

            # Vehicle position dot
            self.car_dot.set_data([tx[-1]], [ty[-1]])
            self.traj_line.set_data([], [])   # hidden; replaced by collection

            # Auto-fit axes around the reference path to show the whole track
            pad = 50.0
            if rx and ry:
                xmin, xmax = min(rx) - pad, max(rx) + pad
                ymin, ymax = min(ry) - pad, max(ry) + pad
            else:
                xmin, xmax = tx.min() - pad, tx.max() + pad
                ymin, ymax = ty.min() - pad, ty.max() + pad
                
            self.ax_traj.set_xlim(xmin, xmax)
            self.ax_traj.set_ylim(ymin, ymax)

        # ── Status box ─────────────────────────────────────────────────────────
        last_p   = d['power'][-1]   if d['power']   else 0.0
        last_thr = d['throttle'][-1]if d['throttle']else 0.0
        last_brk = d['brake'][-1]   if d['brake']   else 0.0
        last_sn  = d['steer_n'][-1] if d['steer_n'] else 0.0
        last_sd  = d['steer_d'][-1] if d['steer_d'] else 0.0
        last_v   = d['speed'][-1]   if d['speed']   else 0.0
        last_eff = d['eff'][-1]     if d['eff']     else 0.0
        last_net = d['net'][-1]     if d['net']     else 0.0
        last_rg  = d['regen'][-1]   if d['regen']   else 0.0

        self.status_txt.set_text(
            f'Speed   : {last_v:6.1f} km/h    '
            f'Power  : {last_p:+6.2f} kW\n'
            f'SoC     : {last_soc:6.1f} %       '
            f'η      : {last_eff:6.1f} Wh/km\n'
            f'Throttle: {last_thr:6.3f}            '
            f'Brake  : {last_brk:6.3f}\n'
            f'Steer   : {last_sn:+6.3f} (norm)  '
            f'MPC δ  : {last_sd:+6.1f} °\n'
            f'Net     : {last_net:6.1f} Wh       '
            f'Regen  : {last_rg:6.1f} Wh'
        )

        self.fig.canvas.draw_idle()
        self.fig2.canvas.draw_idle()

    def show(self):
        plt.show()


# ═════════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════════
def main():
    rclpy.init()
    node = EnergyMonitorNode()

    # ROS spin in background daemon thread
    spin_thread = threading.Thread(
        target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    dashboard = Dashboard(node)
    try:
        dashboard.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
