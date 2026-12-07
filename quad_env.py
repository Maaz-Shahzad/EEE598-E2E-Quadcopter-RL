import gymnasium as gym
from gymnasium import spaces
import numpy as np

from quad_dyn import QuadrotorDynamics


class QuadrotorRacingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        # Simulation
        self.dt = 0.01
        self.max_episode_time = 12.0
        self.max_steps = int(self.max_episode_time / self.dt)

        # Quadrotor dynamics
        self.quad = QuadrotorDynamics(dt=self.dt)

        # Action: four commanded motor RPMs
        # self.action_space = spaces.Box(
        #     low=self.quad.omega_min,
        #     high=self.quad.omega_max,
        #     shape=(4,),
        #     dtype=np.float32
        # )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),
            dtype=np.float32
        )

        # Observation:
        # p^gi       : 3
        # v^gi       : 3
        # lambda^gi  : 3
        # Omega       : 3
        # omega       : 4
        # M_ext       : 3
        # F_ext       : 3
        # next gate   : added when track representation is finalized

        # Observation = 24 states
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(24,),
            dtype=np.float32
        )

        # External force/moment disturbances
        self.F_ext = np.zeros(3)
        self.M_ext = np.zeros(3)

        self.current_step = 0
        self.current_gate = 0
        # Gate dimensions
        self.gate_size = 1.0

        # Gate format: [x, y, z, yaw]
        # World frame: +x forward, +y right, +z down
        self.gates = np.array([
            [-2.0, -1.5, -1.5,     -np.pi / 4],
            [ 2.0, -1.5, -1.5,      np.pi / 4],
            [ 2.0,  1.5, -1.5,  3 * np.pi / 4],
            [-2.0,  1.5, -1.5, -3 * np.pi / 4]
        ], dtype=float)

    def _get_obs(self):
        gate_idx = self.current_gate
        next_gate_idx = (gate_idx + 1) % len(self.gates)

        # Current gate orientation
        gate_yaw = self.gates[gate_idx, 3]

        # Position in current gate frame
        p_gate = self._position_in_gate_frame(
            self.quad.p,
            gate_idx
        )

        # Velocity in current gate frame
        v_gate = self._vector_in_gate_frame(
            self.quad.v,
            gate_idx
        )

        # Attitude relative to current gate
        euler_gate = self.quad.euler.copy()
        euler_gate[2] = self._wrap_angle(
            self.quad.euler[2] - gate_yaw
        )

        # Next gate expressed relative to current gate
        next_gate_position = self._position_in_gate_frame(
            self.gates[next_gate_idx, 0:3],
            gate_idx
        )

        # Scalar distance/location of succeeding gate
        next_gate_scalar = next_gate_position[0]

        # Relative yaw of succeeding gate
        next_gate_yaw = self._wrap_angle(
            self.gates[next_gate_idx, 3] - gate_yaw
        )

        # Normalize motor RPM observations to [-1, 1].
        # Physical RPM values are unchanged inside the dynamics model.
        omega_normalized = (
            2.0 * (self.quad.omega - self.quad.omega_min)
            / (self.quad.omega_max - self.quad.omega_min)
            - 1.0
        )

        obs = np.concatenate([
            p_gate,                           # 3
            v_gate,                           # 3
            euler_gate,                       # 3
            self.quad.rates,                  # 3
            omega_normalized,                 # 4
            self.M_ext,                       # 3
            np.array([self.F_ext[2]]),        # 1
            next_gate_position,               # 3
            np.array([next_gate_yaw])         # 1
        ])

        return obs.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.quad.reset()

        self.current_step = 0
        self.current_gate = 0

        # Paper's training disturbance ranges
        self.M_ext = np.array([
            self.np_random.uniform(-0.03, 0.03),
            self.np_random.uniform(-0.03, 0.03),
            self.np_random.uniform(-0.01, 0.01)
        ])

        self.F_ext = np.array([
            0.0,
            0.0,
            self.np_random.uniform(-0.5, 0.5)
        ])

        observation = self._get_obs()

        info = {}

        return observation, info

    def _gate_rotation(self, gate_index):
        yaw = self.gates[gate_index, 3]

        c = np.cos(yaw)
        s = np.sin(yaw)

        return np.array([
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0]
        ])


    def _position_in_gate_frame(self, position, gate_index):
        gate_position = self.gates[gate_index, 0:3]
        R_gate = self._gate_rotation(gate_index)

        return R_gate.T @ (position - gate_position)


    def _vector_in_gate_frame(self, vector, gate_index):
        R_gate = self._gate_rotation(gate_index)

        return R_gate.T @ vector

    def _wrap_angle(self, angle):
        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    def _check_gate_crossing(self, old_position, new_position):
        gate = self.gates[self.current_gate]
        gate_position = gate[:3]

        # Express old/new positions in target-gate frame
        old_g = self._position_in_gate_frame(
            old_position,
            self.current_gate
        )

        new_g = self._position_in_gate_frame(
            new_position,
            self.current_gate
        )

        # Gate plane is x_G = 0
        crossed_plane = (old_g[0] < 0.0) and (new_g[0] >= 0.0)

        if not crossed_plane:
            return False, False, 0.0

        # Position where trajectory intersects gate plane
        alpha = -old_g[0] / (new_g[0] - old_g[0])

        crossing_point = old_g + alpha * (new_g - old_g)

        # Distance from gate center at crossing
        gate_offset = np.linalg.norm(crossing_point[1:3])

        half_size = self.gate_size / 2.0

        # Square 1 x 1 m opening
        inside_gate = (
            abs(crossing_point[1]) <= half_size
            and abs(crossing_point[2]) <= half_size
        )

        gate_passed = inside_gate
        gate_collision = not inside_gate
        if gate_collision:
            print(
                f"Gate {self.current_gate + 1} collision | "
                f"intersection gate-frame = "
                f"[{crossing_point[0]:.3f}, "
                f"{crossing_point[1]:.3f}, "
                f"{crossing_point[2]:.3f}] | "
                f"offset = {gate_offset:.3f} m"
            )

        return gate_passed, gate_collision, gate_offset

    def _check_ground_collision(self):
        # World +z points downward.
        # Assuming the gate/flight reference height is z = 0 for now.
        return self.quad.p[2] > 0.0

    def _check_out_of_bounds(self):
        # Numerical/flight bounds used by the reference implementation.
        position_oob = (
            abs(self.quad.p[0]) > 5.0
            or abs(self.quad.p[1]) > 5.0
            or self.quad.p[2] < -7.0
        )

        # Prevent numerical divergence at extreme body rates.
        rates_oob = np.any(np.abs(self.quad.rates) > 1000.0)

        return bool(position_oob or rates_oob)

    def _compute_reward(self, old_position, gate_passed, collision, gate_offset):
        gate_position = self.gates[self.current_gate, :3]

        if collision:
            reward = -10.0

        elif gate_passed:
            reward = 10.0 - 10.0 * gate_offset

        else:
            old_distance = np.linalg.norm(old_position - gate_position)
            new_distance = np.linalg.norm(self.quad.p - gate_position)

            reward = old_distance - new_distance

        return reward

    def step(self, action):
        old_position = self.quad.p.copy()

        # Enforce normalized action limits expected by PPO
        action = np.clip(
            np.asarray(action, dtype=float),
            -1.0,
            1.0
        )

        # Map normalized action [-1, 1] to physical motor RPM commands
        rpm_command = (
            self.quad.omega_min
            + 0.5 * (action + 1.0)
            * (self.quad.omega_max - self.quad.omega_min)
        )

        # Propagate quadrotor dynamics
        self.quad.step(
            rpm_command,
            F_ext=self.F_ext,
            M_ext=self.M_ext
        )

        self.current_step += 1

        # Check gate crossing
        gate_passed, gate_collision, gate_offset = self._check_gate_crossing(
            old_position,
            self.quad.p
        )

        # Check ground collision and numerical/flight bounds
        ground_collision = self._check_ground_collision()
        out_of_bounds = self._check_out_of_bounds()

        collision = gate_collision or ground_collision or out_of_bounds

        # Compute reward BEFORE changing target gate
        reward = self._compute_reward(
            old_position,
            gate_passed,
            collision,
            gate_offset
        )

        # Advance target gate
        if gate_passed:
            self.current_gate = (
                self.current_gate + 1
            ) % len(self.gates)

        # Episode termination
        terminated = bool(collision)

        # 12-second time limit
        truncated = bool(self.current_step >= self.max_steps)

        observation = self._get_obs()

        info = {
            "gate_passed": gate_passed,
            "gate_collision": gate_collision,
            "ground_collision": ground_collision,
            "out_of_bounds": out_of_bounds,
            "current_gate": self.current_gate
        }

        return observation, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.quad.reset()

        self.current_step = 0
        
        # # Nominal starting point: 1 m behind Gate 1 along its normal
        self.current_gate = 0
        start = np.array([
            -2.0 - np.sqrt(0.5),
            -1.5 + np.sqrt(0.5),
            -1.5
        ])

        # # Nominal starting point: center of Gate 1
        # self.current_gate = 1
        # start = self.gates[0, :3].copy()

        # Initial position
        self.quad.p = start + np.array([
            self.np_random.uniform(-0.5, 0.5),
            self.np_random.uniform(-0.5, 0.5),
            self.np_random.uniform(-0.5, 0.5)
        ])

        # Initial velocity
        self.quad.v = np.array([
            self.np_random.uniform(-0.5, 0.5),
            self.np_random.uniform(-0.5, 0.5),
            self.np_random.uniform(-0.5, 0.5)
        ])

        # Initial attitude
        self.quad.euler = np.array([
            self.np_random.uniform(-2*np.pi/9, 2*np.pi/9),
            self.np_random.uniform(-2*np.pi/9, 2*np.pi/9),
            self.np_random.uniform(-np.pi, np.pi)
        ])

        # Initial body rates
        self.quad.rates = np.array([
            self.np_random.uniform(-1.0, 1.0),
            self.np_random.uniform(-1.0, 1.0),
            self.np_random.uniform(-1.0, 1.0)
        ])

        # Initial motor RPM
        self.quad.omega = self.np_random.uniform(
            self.quad.omega_min,
            self.quad.omega_max,
            size=4
        )

        # External moment
        self.M_ext = np.array([
            self.np_random.uniform(-0.03, 0.03),
            self.np_random.uniform(-0.03, 0.03),
            self.np_random.uniform(-0.01, 0.01)
        ])

        # External specific force
        self.F_ext = np.array([
            0.0,
            0.0,
            self.np_random.uniform(-0.5, 0.5)
        ])

        observation = self._get_obs()

        info = {}

        return observation, info