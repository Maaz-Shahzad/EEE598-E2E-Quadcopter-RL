import numpy as np
import matplotlib.pyplot as plt
from quad_dyn import QuadrotorDynamics

def test_rotation_matrix():
    print("\n--- ROTATION MATRIX TEST ---")

    quad = QuadrotorDynamics()
    quad.euler = np.deg2rad([20.0, -30.0, 45.0])

    R = quad.rotation_matrix()

    orthogonality_error = np.linalg.norm(R.T @ R - np.eye(3))
    determinant = np.linalg.det(R)

    print(f"Orthogonality error: {orthogonality_error:.3e}")
    print(f"Determinant: {determinant:.10f}")

    assert orthogonality_error < 1e-12
    assert np.isclose(determinant, 1.0, atol=1e-12)

    print("PASS")


def test_hover_equilibrium():
    print("\n--- HOVER EQUILIBRIUM TEST ---")

    quad = QuadrotorDynamics()
    quad.reset()

    hover_rpm = np.sqrt(quad.g / (4.0 * quad.kw))
    quad.omega[:] = hover_rpm

    u = np.full(4, hover_rpm)

    p_dot, v_dot, euler_dot, rates_dot, omega_dot = quad.derivatives(u)

    print(f"Hover RPM: {hover_rpm:.2f}")
    print("Acceleration:", v_dot)
    print("Angular acceleration:", rates_dot)

    assert np.allclose(v_dot, 0.0, atol=1e-10)
    assert np.allclose(rates_dot, 0.0, atol=1e-10)
    assert np.allclose(omega_dot, 0.0, atol=1e-10)

    print("PASS")


def test_motor_dynamics():
    print("\n--- MOTOR DYNAMICS TEST ---")

    quad = QuadrotorDynamics()
    quad.reset()

    u = np.full(4, 7500.0)

    expected_omega_dot = (7500.0 - 3000.0) / quad.tau
    omega_dot = quad.motor_dynamics(u)

    print("Expected omega_dot:", expected_omega_dot)
    print("Calculated omega_dot:", omega_dot)

    assert np.allclose(omega_dot, expected_omega_dot)

    quad.step(u)

    expected_omega = 3000.0 + quad.dt * expected_omega_dot

    print("Expected RPM after one step:", expected_omega)
    print("Calculated RPM:", quad.omega)

    assert np.allclose(quad.omega, expected_omega)

    print("PASS")

def run_simulation(quad, command, duration):
    steps = int(duration / quad.dt)
    time = np.arange(steps + 1) * quad.dt

    states = np.zeros((steps + 1, 16))
    states[0] = quad.get_state()

    for k in range(steps):
        if callable(command):
            u = command(time[k])
        else:
            u = command

        states[k + 1] = quad.step(u)

    return time, states


def plot_states(time, states, title):
    p = states[:, 0:3]
    v = states[:, 3:6]
    euler = np.rad2deg(states[:, 6:9])
    rates = np.rad2deg(states[:, 9:12])
    omega = states[:, 12:16]

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    fig.suptitle(title)

    axes[0, 0].plot(time, p)
    axes[0, 0].set_title("Position")
    axes[0, 0].set_ylabel("Position [m]")
    axes[0, 0].legend(["x", "y", "z"])
    axes[0, 0].grid()

    axes[0, 1].plot(time, v)
    axes[0, 1].set_title("Velocity")
    axes[0, 1].set_ylabel("Velocity [m/s]")
    axes[0, 1].legend(["vx", "vy", "vz"])
    axes[0, 1].grid()

    axes[1, 0].plot(time, euler)
    axes[1, 0].set_title("Euler Angles")
    axes[1, 0].set_ylabel("Angle [deg]")
    axes[1, 0].legend(["Roll", "Pitch", "Yaw"])
    axes[1, 0].grid()

    axes[1, 1].plot(time, rates)
    axes[1, 1].set_title("Body Rates")
    axes[1, 1].set_ylabel("Rate [deg/s]")
    axes[1, 1].legend(["p", "q", "r"])
    axes[1, 1].grid()

    axes[2, 0].plot(time, omega)
    axes[2, 0].set_title("Motor Speeds")
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 0].set_ylabel("RPM")
    axes[2, 0].legend(["Motor 1", "Motor 2", "Motor 3", "Motor 4"])
    axes[2, 0].grid()

    axes[2, 1].plot(p[:, 0], p[:, 2])
    axes[2, 1].set_title("X-Z Trajectory")
    axes[2, 1].set_xlabel("x [m]")
    axes[2, 1].set_ylabel("z [m]")
    axes[2, 1].grid()
    axes[2, 1].invert_yaxis()

    plt.tight_layout()
    plt.show()


def test_hover():
    print("\n--- HOVER TEST ---")

    quad = QuadrotorDynamics()
    quad.reset()

    hover_rpm = np.sqrt(quad.g / (4.0 * quad.kw))

    print(f"Calculated hover RPM: {hover_rpm:.2f}")

    quad.omega[:] = hover_rpm
    u = np.full(4, hover_rpm)

    time, states = run_simulation(quad, u, 0.5)

    print("Final position:", states[-1, 0:3])
    print("Final velocity:", states[-1, 3:6])
    print("Final attitude [deg]:", np.rad2deg(states[-1, 6:9]))

    plot_states(time, states, "Test 1: Hover")


def test_minimum_rpm():
    print("\n--- MINIMUM RPM TEST ---")

    quad = QuadrotorDynamics()
    quad.reset()

    u = np.full(4, quad.omega_min)

    time, states = run_simulation(quad, u, 0.5)

    print("Final position:", states[-1, 0:3])
    print("Final velocity:", states[-1, 3:6])

    plot_states(time, states, "Test 2: Minimum RPM")


def test_climb():
    print("\n--- CLIMB TEST ---")

    quad = QuadrotorDynamics()
    quad.reset()

    hover_rpm = np.sqrt(quad.g / (4.0 * quad.kw))
    quad.omega[:] = hover_rpm

    u = np.full(4, 8500.0)

    time, states = run_simulation(quad, u, 0.5)

    print("Final position:", states[-1, 0:3])
    print("Final velocity:", states[-1, 3:6])

    plot_states(time, states, "Test 3: Increased Thrust")


def test_roll():
    print("\n--- ROLL TEST ---")

    quad = QuadrotorDynamics()
    quad.reset()

    hover_rpm = np.sqrt(quad.g / (4.0 * quad.kw))
    quad.omega[:] = hover_rpm

    u = np.array([
        hover_rpm + 300,
        hover_rpm - 300,
        hover_rpm - 300,
        hover_rpm + 300
    ])

    time, states = run_simulation(quad, u, 0.5)

    print("Final attitude [deg]:", np.rad2deg(states[-1, 6:9]))
    print("Final body rates [deg/s]:", np.rad2deg(states[-1, 9:12]))

    plot_states(time, states, "Test 4: Roll Input")


def test_pitch():
    print("\n--- PITCH TEST ---")

    quad = QuadrotorDynamics()
    quad.reset()

    hover_rpm = np.sqrt(quad.g / (4.0 * quad.kw))
    quad.omega[:] = hover_rpm

    u = np.array([
        hover_rpm + 300,
        hover_rpm + 300,
        hover_rpm - 300,
        hover_rpm - 300
    ])

    time, states = run_simulation(quad, u, 0.5)

    print("Final attitude [deg]:", np.rad2deg(states[-1, 6:9]))
    print("Final body rates [deg/s]:", np.rad2deg(states[-1, 9:12]))

    plot_states(time, states, "Test 5: Pitch Input")


def test_yaw():
    print("\n--- YAW TEST ---")

    quad = QuadrotorDynamics()
    quad.reset()

    hover_rpm = np.sqrt(quad.g / (4.0 * quad.kw))
    quad.omega[:] = hover_rpm

    u = np.array([
        hover_rpm - 300,
        hover_rpm + 300,
        hover_rpm - 300,
        hover_rpm + 300
    ])

    time, states = run_simulation(quad, u, 0.5)

    print("Final attitude [deg]:", np.rad2deg(states[-1, 6:9]))
    print("Final body rates [deg/s]:", np.rad2deg(states[-1, 9:12]))

    plot_states(time, states, "Test 6: Yaw Input")


def test_motor_response():
    print("\n--- MOTOR STEP RESPONSE ---")

    quad = QuadrotorDynamics()
    quad.reset()

    def command(t):
        if t < 0.2:
            return np.full(4, 3000.0)
        return np.full(4, 7500.0)

    time, states = run_simulation(quad, command, 0.5)

    omega = states[:, 12:16]

    plt.figure(figsize=(9, 5))
    plt.plot(time, omega)
    plt.axvline(0.2, linestyle="--")
    plt.xlabel("Time [s]")
    plt.ylabel("Motor speed [RPM]")
    plt.title("Test 7: Motor Step Response")
    plt.legend(["Motor 1", "Motor 2", "Motor 3", "Motor 4"])
    plt.grid()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    test_rotation_matrix()
    test_hover_equilibrium()
    test_motor_dynamics()

    test_hover()
    test_minimum_rpm()
    test_climb()
    test_roll()
    test_pitch()
    test_yaw()
    test_motor_response()