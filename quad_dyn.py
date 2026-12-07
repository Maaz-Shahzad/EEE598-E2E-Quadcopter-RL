import numpy as np

class QuadrotorDynamics:
    def __init__(self, dt=0.01):
        # Simulation parameters
        self.dt = dt
        self.g = 9.81

        # Motor parameters
        self.omega_min = 3000.0
        self.omega_max = 11000.0
        self.tau = 0.03

        # Inertia matrix [kg m^2]
        self.I = np.diag([
            0.000906,
            0.001242,
            0.002054
        ])

        # Force model coefficients
        self.kx = 1.08e-5
        self.ky = 9.65e-6
        self.kw = 4.36e-8
        self.kz = 2.79e-5
        self.kh = 6.26e-2

        # Moment model coefficients
        self.kp = 1.41e-9
        self.kpv = -7.97e-3
        self.kq = 1.22e-9
        self.kqv = 1.29e-2
        self.kr1 = 2.57e-6
        self.kr2 = 4.11e-7
        self.krr = 8.13e-4

        # State
        self.p = np.zeros(3)      # Position [m]
        self.v = np.zeros(3)      # Velocity [m/s]
        self.euler = np.zeros(3)  # [roll, pitch, yaw] [rad]
        self.rates = np.zeros(3)  # Body rates [p, q, r] [rad/s]
        self.omega = np.full(4, self.omega_min)  # Motor speeds [RPM]

    def reset(self):
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.euler = np.zeros(3)
        self.rates = np.zeros(3)
        self.omega = np.full(4, self.omega_min)

    def get_state(self):
        return np.concatenate([
            self.p,
            self.v,
            self.euler,
            self.rates,
            self.omega
        ]) 

    def rotation_matrix(self):
        phi, theta, psi = self.euler

        cphi = np.cos(phi)
        sphi = np.sin(phi)
        ctheta = np.cos(theta)
        stheta = np.sin(theta)
        cpsi = np.cos(psi)
        spsi = np.sin(psi)

        R = np.array([
            [ctheta*cpsi, sphi*stheta*cpsi-cphi*spsi, cphi*stheta*cpsi+sphi*spsi],
            [ctheta*spsi, sphi*stheta*spsi+cphi*cpsi, cphi*stheta*spsi-sphi*cpsi],
            [-stheta, sphi*ctheta, cphi*ctheta]
        ])
        return R

    def euler_rate_matrix(self):
        phi, theta, _ = self.euler

        cphi = np.cos(phi)
        sphi = np.sin(phi)
        ctheta = np.cos(theta)
        ttheta = np.tan(theta)

        Q = np.array([
            [1.0, sphi*ttheta, cphi*ttheta],
            [0.0, cphi, -sphi],
            [0.0, sphi/ctheta, cphi/ctheta]
        ])
        return Q

    def motor_dynamics(self, u):
        u = np.asarray(u, dtype=float)

        # Enforce commanded RPM limits
        u = np.clip(u, self.omega_min, self.omega_max)

        # First-order motor dynamics
        omega_dot = (u - self.omega) / self.tau

        return omega_dot

    def body_velocity(self):
        R = self.rotation_matrix()
        return R.T @ self.v

    
    def nominal_force(self):
        v_body = self.body_velocity()
        vx, vy, vz = v_body

        omega_sum = np.sum(self.omega)
        omega_sq_sum = np.sum(self.omega**2)

        Fx = -self.kx * vx * omega_sum
        Fy = -self.ky * vy * omega_sum
        Fz = -self.kw * omega_sq_sum - self.kz * vz * omega_sum - self.kh * (vx**2 + vy**2)

        return np.array([Fx, Fy, Fz])

    def nominal_moment(self, omega_dot):
        w1, w2, w3, w4 = self.omega
        wd1, wd2, wd3, wd4 = omega_dot
        vx, vy, _ = self.body_velocity()
        _, _, r = self.rates
        Mx = self.kp * (w1**2 - w2**2 - w3**2 + w4**2) + self.kpv * vy
        My = self.kq * (w1**2 + w2**2 - w3**2 - w4**2) + self.kqv * vx
        Mz = (
            self.kr1 * (-w1 + w2 - w3 + w4)
            + self.kr2 * (-wd1 + wd2 - wd3 + wd4)
            - self.krr * r
        )
        return np.array([Mx, My, Mz])

    def derivatives(self, u, F_ext=None, M_ext=None):
        if F_ext is None:
            F_ext = np.zeros(3)

        if M_ext is None:
            M_ext = np.zeros(3)

        # Motor dynamics
        omega_dot = self.motor_dynamics(u)

        # Nominal model
        F_nom = self.nominal_force()
        M_nom = self.nominal_moment(omega_dot)

        # Residual models are not available
        F_res = np.zeros(3)
        M_res = np.zeros(3)

        # Complete modeled force/moment
        F_mod = F_nom + F_res
        M_mod = M_nom + M_res

        R = self.rotation_matrix()
        Q = self.euler_rate_matrix()

        # Translational dynamics
        p_dot = self.v
        gravity = np.array([0.0, 0.0, self.g])
        v_dot = gravity + R @ (F_mod + F_ext)

        # Attitude kinematics
        euler_dot = Q @ self.rates

        # Rotational dynamics
        M_total = M_mod + M_ext

        rates_dot = np.linalg.solve(
            self.I,
            M_total - np.cross(self.rates, self.I @ self.rates)
        )

        return p_dot, v_dot, euler_dot, rates_dot, omega_dot

    def step(self, u, F_ext=None, M_ext=None):
        p_dot, v_dot, euler_dot, rates_dot, omega_dot = self.derivatives(
            u,
            F_ext=F_ext,
            M_ext=M_ext
        )

        self.p += self.dt * p_dot
        self.v += self.dt * v_dot
        self.euler += self.dt * euler_dot
        self.rates += self.dt * rates_dot
        self.omega += self.dt * omega_dot

        self.omega = np.clip(
            self.omega,
            self.omega_min,
            self.omega_max
        )

        return self.get_state()