"""INDI-Network racing environment (paper Sec. II-C).

The policy outputs collective thrust and body-rate commands instead of motor
RPMs. Two simulation modes share the same track, gates, reward, 17-D
observation and action mapping:

  mode="model"  (training, paper Eq. 3)
      Simplified model of a quadrotor that is already stabilised by an INDI
      inner loop: first-order delay from commanded to actual rates and thrust
      (tau = 0.03 s), plus a linear drag model (dx = 0.34, dy = 0.43).

  mode="full"   (testing)
      The full Bebop simulator from quad_dyn.py, with a real INDI inner-loop
      controller that converts the rate/thrust commands into motor RPM
      commands, and the same random external force/moment disturbances as the
      E2E evaluation. This is the "sim-to-sim" gap analogous to the paper's
      sim-to-real test.

Action (normalised, [-1, 1]^4):
    a[0:3] -> p_cmd, q_cmd, r_cmd in [-3, 3] rad/s
    a[3]   -> T_cmd in [0, 15] m/s^2 (mass-normalised thrust)

Observation (17-D, paper):
    p^gi (3), v^gi (3), lambda^gi (3), Omega (3), T (1, normalised to [-1, 1]),
    next-gate position in current-gate frame (3), next-gate relative yaw (1)
"""


import numpy as np
from gymnasium import spaces

from quad_dyn import QuadrotorDynamics
from quad_env import QuadrotorRacingEnv


# Command limits from the paper (Sec. II-C.1)
RATE_CMD_MAX = 3.0      # rad/s
THRUST_CMD_MIN = 0.0    # m/s^2
THRUST_CMD_MAX = 15.0   # m/s^2


# --------------------------------------------------------------------------- #
# Simplified training model (paper Eq. 3)
# --------------------------------------------------------------------------- #
class IndiCommandModel:
    """Quadrotor already stabilised by INDI: first-order rate/thrust response."""

    def __init__(self, dt=0.01):
        self.dt = dt
        self.g = 9.81
        self.tau_rates = 0.03
        self.tau_thrust = 0.03
        self.dx = 0.34
        self.dy = 0.43

        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.euler = np.zeros(3)
        self.rates = np.zeros(3)
        self.T = 9.81

    # Reuse the exact same rotation conventions as the full simulator
    rotation_matrix = QuadrotorDynamics.rotation_matrix
    euler_rate_matrix = QuadrotorDynamics.euler_rate_matrix

    def specific_thrust(self):
        return float(self.T)

    def step(self, rates_cmd, T_cmd, F_ext=None):
        R = self.rotation_matrix()
        Q = self.euler_rate_matrix()

        v_body = R.T @ self.v
        F = np.array([-self.dx * v_body[0], -self.dy * v_body[1], -self.T])
        if F_ext is not None:
            F = F + F_ext

        p_dot = self.v
        v_dot = np.array([0.0, 0.0, self.g]) + R @ F
        euler_dot = Q @ self.rates
        rates_dot = (np.asarray(rates_cmd) - self.rates) / self.tau_rates
        T_dot = (T_cmd - self.T) / self.tau_thrust

        self.p = self.p + self.dt * p_dot
        self.v = self.v + self.dt * v_dot
        self.euler = self.euler + self.dt * euler_dot
        self.rates = self.rates + self.dt * rates_dot
        self.T = self.T + self.dt * T_dot


# --------------------------------------------------------------------------- #
# Prioritised control allocation (weighted least squares with motor limits)
# --------------------------------------------------------------------------- #
def wls_alloc(G, v, umin, umax, Wv, gamma=1e4, imax=50):
    """Bounded weighted-least-squares allocation (active-set method).

    Solves   min ||Wv (G u - v)||^2 * gamma + ||u||^2   s.t. umin <= u <= umax

    The same formulation as Paparazzi's INDI (Harkegard's active-set WLS):
    when the motors cannot deliver every virtual control, the error goes to the
    axes with the smallest weights first. The small ||u||^2 term only picks the
    smallest motor change when several solutions are equally good.
    """
    n = G.shape[1]
    sg = np.sqrt(gamma)
    A = np.vstack([sg * (Wv[:, None] * G), np.eye(n)])
    b = np.concatenate([sg * Wv * v, np.zeros(n)])

    u = np.clip(np.zeros(n), umin, umax)
    W = np.zeros(n)                      # 0 free, -1 at lower, +1 at upper bound
    for _ in range(imax):
        free = W == 0
        p = np.zeros(n)
        if free.any():
            d = b - A @ u
            p[free] = np.linalg.lstsq(A[:, free], d, rcond=None)[0]
        u_opt = u + p
        feasible = np.all(u_opt[free] >= umin[free] - 1e-9) and np.all(u_opt[free] <= umax[free] + 1e-9)
        if feasible:
            u = u_opt
            grad = A.T @ (A @ u - b)
            lam = -W * grad              # Lagrange multipliers of active bounds
            lam[W == 0] = np.inf
            i = int(np.argmin(lam))
            if lam[i] >= -1e-9:
                return u                 # optimal
            W[i] = 0                     # release the worst active bound
        else:
            alpha = np.full(n, np.inf)
            neg = free & (p < 0)
            pos = free & (p > 0)
            alpha[neg] = (umin[neg] - u[neg]) / p[neg]
            alpha[pos] = (umax[pos] - u[pos]) / p[pos]
            i = int(np.argmin(alpha))
            u = u + min(alpha[i], 1.0) * p
            W[i] = -1.0 if p[i] < 0 else 1.0
            u[i] = umin[i] if p[i] < 0 else umax[i]
    return u


# --------------------------------------------------------------------------- #
# INDI inner loop for the full Bebop simulator
# --------------------------------------------------------------------------- #
class IndiInnerLoop:
    """Incremental Nonlinear Dynamic Inversion: rate/thrust cmd -> motor RPM.

    Virtual control nu = [angular acceleration (3), body-z specific thrust (1)].
    Each step:
        nu_des = [K_rate * (Omega_cmd - Omega),  T_cmd]
        nu_0   = measured angular acceleration (finite difference of gyro rates)
                 and measured specific thrust (accelerometer), both from the
                 previous step, synchronised with the RPM omega_0 of that step
        omega_cmd = omega_0 + G(omega_0)^-1 (nu_des - nu_0)

    G is the control-effectiveness Jacobian d(nu)/d(omega) of the nominal
    Bebop model. Model errors and external disturbances are inside the
    measurement nu_0, which is why INDI rejects them without knowing them.

    Allocation:
        "wls"  (default) prioritised allocation when motors saturate, with
               priority weights wv for [p_dot, q_dot, r_dot, T]
        "clip" solve exactly, then clip each motor to its limits (old version)

    The weights act on errors in OUR units: angular acceleration [rad/s^2] and
    specific thrust [m/s^2]. Typical roll/pitch errors are 10-100 rad/s^2 while
    thrust errors are 1-5 m/s^2, so thrust needs a much larger weight than
    roll/pitch to be protected. Default [1, 1, 0.1, 10]: a 1 m/s^2 thrust
    shortfall costs as much as a 10 rad/s^2 roll/pitch error; yaw gives way first.
    """

    DEFAULT_WV = (1.0, 1.0, 0.1, 10.0)

    # Motor sign patterns from quad_dyn.nominal_moment
    SX = np.array([1.0, -1.0, -1.0, 1.0])
    SY = np.array([1.0, 1.0, -1.0, -1.0])
    SZ = np.array([-1.0, 1.0, -1.0, 1.0])

    def __init__(self, quad: QuadrotorDynamics, k_rate=20.0, yaw_spinup_in_G=True,
                 alloc="wls", wv=None):
        if alloc not in ("wls", "clip"):
            raise ValueError("alloc must be 'wls' or 'clip'")
        self.quad = quad
        self.k_rate = float(k_rate)
        self.alloc = alloc
        self.wv = np.array(self.DEFAULT_WV if wv is None else wv, dtype=float)
        if self.wv.shape != (4,) or np.any(self.wv <= 0):
            raise ValueError("wv must be 4 positive weights for [p_dot, q_dot, r_dot, T]")
        self.yaw_spinup_in_G = bool(yaw_spinup_in_G)
        self.I_inv = np.linalg.inv(quad.I)
        self.reset()

    def reset(self):
        q = self.quad
        self.prev_rates = q.rates.copy()
        self.prev_omega = q.omega.copy()
        self.prev_thrust = self.measured_thrust()
        self.prev_rates_dot = np.zeros(3)
        self.last_cmd = q.omega.copy()
        self.first_step = True

    def measured_thrust(self, F_ext=None):
        """Body-z specific thrust an accelerometer would see (positive up)."""
        F = self.quad.nominal_force()
        if F_ext is not None:
            F = F + F_ext
        return float(-F[2])

    def effectiveness(self, omega):
        q = self.quad
        vz_body = q.body_velocity()[2]
        dM = np.vstack([
            2.0 * q.kp * self.SX * omega,
            2.0 * q.kq * self.SY * omega,
            q.kr1 * self.SZ * np.ones(4)
            + (q.kr2 / q.tau * self.SZ if self.yaw_spinup_in_G else 0.0),
        ])
        G_rot = self.I_inv @ dM                                # 3x4
        G_thr = 2.0 * q.kw * omega + q.kz * vz_body            # 1x4
        return np.vstack([G_rot, G_thr])

    def command(self, rates_cmd, T_cmd):
        q = self.quad
        nu_des = np.concatenate([
            self.k_rate * (np.asarray(rates_cmd) - q.rates),
            [T_cmd],
        ])
        nu_0 = np.concatenate([self.prev_rates_dot, [self.prev_thrust]])
        if self.first_step:
            # No angular-acceleration measurement yet: assume zero
            nu_0[:3] = 0.0
        omega_0 = self.prev_omega
        G = self.effectiveness(np.maximum(omega_0, 1.0))
        d_omega = np.linalg.solve(G, nu_des - nu_0)
        omega_try = omega_0 + d_omega
        if self.alloc == "wls" and (np.any(omega_try > q.omega_max) or np.any(omega_try < q.omega_min)):
            # Motors cannot deliver everything: allocate by priority.
            # Work in kRPM for good numerical conditioning.
            d_k = wls_alloc(
                G * 1000.0, nu_des - nu_0,
                (q.omega_min - omega_0) / 1000.0, (q.omega_max - omega_0) / 1000.0,
                self.wv,
            )
            omega_try = omega_0 + 1000.0 * d_k
        omega_cmd = np.clip(omega_try, q.omega_min, q.omega_max)
        self.last_cmd = omega_cmd
        return omega_cmd

    def after_step(self, F_ext=None):
        """Update sensor 'measurements' after the simulator stepped."""
        q = self.quad
        rates_dot = (q.rates - self.prev_rates) / q.dt
        # Remove the rotor spin-up yaw torque caused by the command just applied
        # (known: kr2 * sum(s_i * (u_i - omega_i)) / tau), so the measurement
        # only contains the part that depends on the motor speeds themselves.
        spinup = q.kr2 * np.sum(self.SZ * (self.last_cmd - self.prev_omega)) / q.tau
        rates_dot = rates_dot - self.I_inv @ np.array([0.0, 0.0, spinup])
        self.prev_rates_dot = rates_dot
        self.prev_rates = q.rates.copy()
        self.prev_omega = q.omega.copy()
        self.prev_thrust = self.measured_thrust(F_ext)
        self.first_step = False


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
class QuadrotorIndiRacingEnv(QuadrotorRacingEnv):
    """Same track, gates and reward as QuadrotorRacingEnv; INDI-style actions."""

    def __init__(self, mode="model", k_rate=20.0, disturbances=None, alloc="wls", wv=None):
        super().__init__()
        if mode not in ("model", "full"):
            raise ValueError("mode must be 'model' or 'full'")
        self.mode = mode
        # Paper trains the INDI Net without disturbances; the full simulator
        # applies the same random disturbances as the E2E evaluation.
        self.use_disturbances = (mode == "full") if disturbances is None else bool(disturbances)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        self.full_quad = QuadrotorDynamics(dt=self.dt)
        self.cmd_model = IndiCommandModel(dt=self.dt)
        self.indi = IndiInnerLoop(self.full_quad, k_rate=k_rate, alloc=alloc, wv=wv)
        # The base-class helpers (gate crossing, ground, bounds) use self.quad
        self.quad = self.cmd_model if mode == "model" else self.full_quad

        self.last_rates_cmd = np.zeros(3)
        self.last_T_cmd = 0.0
        self.last_motor_cmd = np.full(4, np.nan)

    # ------------------------------------------------------------------ #
    @staticmethod
    def action_to_command(action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        rates_cmd = RATE_CMD_MAX * a[:3]
        T_cmd = THRUST_CMD_MIN + 0.5 * (a[3] + 1.0) * (THRUST_CMD_MAX - THRUST_CMD_MIN)
        return rates_cmd, float(T_cmd)

    def current_thrust(self):
        if self.mode == "model":
            return self.cmd_model.specific_thrust()
        return self.indi.measured_thrust(self.F_ext if self.use_disturbances else None)

    def _get_obs(self):
        gate_idx = self.current_gate
        next_gate_idx = (gate_idx + 1) % len(self.gates)
        gate_yaw = self.gates[gate_idx, 3]

        p_gate = self._position_in_gate_frame(self.quad.p, gate_idx)
        v_gate = self._vector_in_gate_frame(self.quad.v, gate_idx)
        euler_gate = self.quad.euler.copy()
        euler_gate[2] = self._wrap_angle(self.quad.euler[2] - gate_yaw)

        next_gate_position = self._position_in_gate_frame(
            self.gates[next_gate_idx, 0:3], gate_idx
        )
        next_gate_yaw = self._wrap_angle(self.gates[next_gate_idx, 3] - gate_yaw)

        T_norm = 2.0 * (self.current_thrust() - THRUST_CMD_MIN) / (THRUST_CMD_MAX - THRUST_CMD_MIN) - 1.0

        obs = np.concatenate([
            p_gate,                      # 3
            v_gate,                      # 3
            euler_gate,                  # 3
            self.quad.rates,             # 3
            [T_norm],                    # 1
            next_gate_position,          # 3
            [next_gate_yaw],             # 1
        ])
        return obs.astype(np.float32)

    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        # Bypass QuadrotorRacingEnv.reset, keep gymnasium seeding
        super(QuadrotorRacingEnv, self).reset(seed=seed)
        rng = self.np_random

        self.current_step = 0
        self.current_gate = 1  # start at G1 centre, first target is G2

        # Same initial-state intervals as the E2E environment (paper Eq. 2)
        start = self.gates[0, :3].copy()
        p0 = start + rng.uniform(-0.5, 0.5, size=3)
        v0 = rng.uniform(-0.5, 0.5, size=3)
        euler0 = np.array([
            rng.uniform(-2 * np.pi / 9, 2 * np.pi / 9),
            rng.uniform(-2 * np.pi / 9, 2 * np.pi / 9),
            rng.uniform(-np.pi, np.pi),
        ])
        rates0 = rng.uniform(-1.0, 1.0, size=3)

        # Same disturbance ranges as the E2E environment
        self.M_ext = np.array([
            rng.uniform(-0.03, 0.03),
            rng.uniform(-0.03, 0.03),
            rng.uniform(-0.01, 0.01),
        ])
        self.F_ext = np.array([0.0, 0.0, rng.uniform(-0.5, 0.5)])
        if not self.use_disturbances:
            self.M_ext = np.zeros(3)
            self.F_ext = np.zeros(3)

        if self.mode == "model":
            m = self.cmd_model
            m.p, m.v, m.euler, m.rates = p0, v0, euler0, rates0
            m.T = rng.uniform(7.4, 7.6)  # paper: initial thrust range
        else:
            q = self.full_quad
            q.reset()
            q.p, q.v, q.euler, q.rates = p0, v0, euler0, rates0
            # Motor speeds that produce the paper's initial thrust range
            T0 = rng.uniform(7.4, 7.6)
            q.omega = np.full(4, np.sqrt(T0 / (4.0 * q.kw)))
            self.indi.reset()

        self.last_rates_cmd = np.zeros(3)
        self.last_T_cmd = 0.0
        self.last_motor_cmd = np.full(4, np.nan)
        return self._get_obs(), {}

    def step(self, action):
        old_position = self.quad.p.copy()
        rates_cmd, T_cmd = self.action_to_command(action)
        self.last_rates_cmd, self.last_T_cmd = rates_cmd, T_cmd

        if self.mode == "model":
            self.cmd_model.step(rates_cmd, T_cmd, F_ext=self.F_ext if self.use_disturbances else None)
        else:
            motor_cmd = self.indi.command(rates_cmd, T_cmd)
            self.last_motor_cmd = motor_cmd
            self.full_quad.step(motor_cmd, F_ext=self.F_ext, M_ext=self.M_ext)
            self.indi.after_step(self.F_ext)

        self.current_step += 1

        gate_passed, gate_collision, gate_offset = self._check_gate_crossing(
            old_position, self.quad.p
        )
        ground_collision = self._check_ground_collision()
        out_of_bounds = self._check_out_of_bounds()
        collision = gate_collision or ground_collision or out_of_bounds

        reward = self._compute_reward(old_position, gate_passed, collision, gate_offset)

        if gate_passed:
            self.current_gate = (self.current_gate + 1) % len(self.gates)

        terminated = bool(collision)
        truncated = bool(self.current_step >= self.max_steps)

        info = {
            "gate_passed": gate_passed,
            "gate_collision": gate_collision,
            "ground_collision": ground_collision,
            "out_of_bounds": out_of_bounds,
            "current_gate": self.current_gate,
        }
        return self._get_obs(), reward, terminated, truncated, info
