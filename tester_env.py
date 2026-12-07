import numpy as np
from quad_env import QuadrotorRacingEnv


def print_result(name, passed):
    status = "PASS" if passed else "FAIL"
    print(f"{name}: {status}")
    assert passed, f"{name} failed"


def test_reset():
    print("\n--- RESET TEST ---")

    env = QuadrotorRacingEnv()
    obs, info = env.reset(seed=42)

    print("Observation shape:", obs.shape)
    print("Current gate:", env.current_gate)
    print("Position:", env.quad.p)
    print("Velocity:", env.quad.v)
    print("Motor RPM:", env.quad.omega)
    print("M_ext:", env.M_ext)
    print("F_ext:", env.F_ext)

    print_result("Observation dimension", obs.shape == (24,))
    print_result("Current gate reset", env.current_gate == 0)
    print_result(
        "RPM limits",
        np.all(env.quad.omega >= env.quad.omega_min)
        and np.all(env.quad.omega <= env.quad.omega_max)
    )
    print_result(
        "F_ext x/y zero",
        np.isclose(env.F_ext[0], 0.0)
        and np.isclose(env.F_ext[1], 0.0)
    )


def test_seed_reproducibility():
    print("\n--- SEED REPRODUCIBILITY TEST ---")

    env1 = QuadrotorRacingEnv()
    env2 = QuadrotorRacingEnv()

    obs1, _ = env1.reset(seed=123)
    obs2, _ = env2.reset(seed=123)

    print_result(
        "Same seed produces same observation",
        np.allclose(obs1, obs2)
    )


def test_gate_transform():
    print("\n--- GATE FRAME TRANSFORM TEST ---")

    env = QuadrotorRacingEnv()
    env.reset(seed=0)

    # Gate 0 is at [0, 0, -1.5] with yaw = 0
    test_position = np.array([-1.0, 0.0, -1.5])

    position_gate = env._position_in_gate_frame(
        test_position,
        0
    )

    print("Position in gate frame:", position_gate)

    expected = np.array([-1.0, 0.0, 0.0])

    print_result(
        "Gate-frame position",
        np.allclose(position_gate, expected)
    )

    # Gate 1 relative to Gate 0 should be 4 m ahead
    next_gate_position = env._position_in_gate_frame(
        env.gates[1, :3],
        0
    )

    print("Next gate relative position:", next_gate_position)

    print_result(
        "Next gate position",
        np.allclose(
            next_gate_position,
            np.array([4.0, 0.0, 0.0])
        )
    )


def test_observation_structure():
    print("\n--- OBSERVATION STRUCTURE TEST ---")

    env = QuadrotorRacingEnv()
    obs, _ = env.reset(seed=0)

    print("p_gate:       ", obs[0:3])
    print("v_gate:       ", obs[3:6])
    print("Euler_gate:   ", obs[6:9])
    print("Body rates:   ", obs[9:12])
    print("Motor RPM (normalized):", obs[12:16])
    print("M_ext:        ", obs[16:19])
    print("F_ext,z:      ", obs[19])
    print("Next gate pos:", obs[20:23])
    print("Next gate yaw:", obs[23])

    print_result(
        "Observation length",
        len(obs) == 24
    )

    expected_omega_normalized = (
        2.0 * (env.quad.omega - env.quad.omega_min)
        / (env.quad.omega_max - env.quad.omega_min)
        - 1.0
    )

    print_result(
        "Normalized RPM mapping",
        np.allclose(obs[12:16], expected_omega_normalized)
        and np.all(obs[12:16] >= -1.0)
        and np.all(obs[12:16] <= 1.0)
    )

    print_result(
        "M_ext mapping",
        np.allclose(obs[16:19], env.M_ext)
    )

    print_result(
        "F_ext,z mapping",
        np.isclose(obs[19], env.F_ext[2])
    )


def test_progress_reward():
    print("\n--- PROGRESS REWARD TEST ---")

    env = QuadrotorRacingEnv()
    env.reset(seed=0)

    env.current_gate = 0

    old_position = np.array([-2.0, 0.0, -1.5])
    env.quad.p = np.array([-1.5, 0.0, -1.5])

    reward = env._compute_reward(
        old_position,
        gate_passed=False,
        collision=False,
        gate_offset=0.0
    )

    print("Reward:", reward)

    # Distance reduced from 2.0 m to 1.5 m
    expected = 0.5

    print_result(
        "Progress reward",
        np.isclose(reward, expected)
    )


def test_gate_pass_reward():
    print("\n--- GATE PASS REWARD TEST ---")

    env = QuadrotorRacingEnv()
    env.reset(seed=0)

    old_position = np.array([-0.1, 0.0, -1.5])
    new_position = np.array([0.1, 0.0, -1.5])

    passed, collision, offset = env._check_gate_crossing(
        old_position,
        new_position
    )

    env.quad.p = new_position

    reward = env._compute_reward(
        old_position,
        passed,
        collision,
        offset
    )

    print("Gate passed:", passed)
    print("Collision:", collision)
    print("Gate offset:", offset)
    print("Reward:", reward)

    print_result("Gate detected", passed)
    print_result("No collision", not collision)
    print_result("Center crossing offset", np.isclose(offset, 0.0))
    print_result("Center gate reward", np.isclose(reward, 10.0))


def test_offcenter_gate_pass():
    print("\n--- OFF-CENTER GATE PASS TEST ---")

    env = QuadrotorRacingEnv()
    env.reset(seed=0)

    old_position = np.array([-0.1, 0.25, -1.5])
    new_position = np.array([0.1, 0.25, -1.5])

    passed, collision, offset = env._check_gate_crossing(
        old_position,
        new_position
    )

    env.quad.p = new_position

    reward = env._compute_reward(
        old_position,
        passed,
        collision,
        offset
    )

    print("Gate offset:", offset)
    print("Reward:", reward)

    print_result("Gate passed", passed)
    print_result("Offset", np.isclose(offset, 0.25))
    print_result("Offset reward", np.isclose(reward, 7.5))


def test_gate_collision():
    print("\n--- GATE COLLISION TEST ---")

    env = QuadrotorRacingEnv()
    env.reset(seed=0)

    # y = 0.75 lies outside the +/-0.5 m opening
    old_position = np.array([-0.1, 0.75, -1.5])
    new_position = np.array([0.1, 0.75, -1.5])

    passed, collision, offset = env._check_gate_crossing(
        old_position,
        new_position
    )

    env.quad.p = new_position

    reward = env._compute_reward(
        old_position,
        passed,
        collision,
        offset
    )

    print("Gate passed:", passed)
    print("Collision:", collision)
    print("Reward:", reward)

    print_result("Gate not passed", not passed)
    print_result("Gate collision detected", collision)
    print_result("Collision reward", np.isclose(reward, -10.0))


def test_ground_collision():
    print("\n--- GROUND COLLISION TEST ---")

    env = QuadrotorRacingEnv()
    env.reset(seed=0)

    env.quad.p = np.array([0.0, 0.0, 0.1])

    collision = env._check_ground_collision()

    print_result("Ground collision", collision)


def test_gate_switching():
    print("\n--- GATE SWITCHING TEST ---")

    env = QuadrotorRacingEnv()
    env.reset(seed=0)

    # Place vehicle just before Gate 0 with level attitude
    env.quad.p = np.array([-0.01, 0.0, -1.5])
    env.quad.v = np.array([2.0, 0.0, 0.0])
    env.quad.euler[:] = 0.0
    env.quad.rates[:] = 0.0

    hover_rpm = np.sqrt(env.quad.g / (4.0 * env.quad.kw))
    env.quad.omega[:] = hover_rpm

    # Remove disturbances for deterministic test
    env.F_ext[:] = 0.0
    env.M_ext[:] = 0.0

    hover_action = (
        2.0 * (hover_rpm - env.quad.omega_min)
        / (env.quad.omega_max - env.quad.omega_min)
        - 1.0
    )
    action = np.full(4, hover_action, dtype=np.float32)

    old_gate = env.current_gate

    obs, reward, terminated, truncated, info = env.step(action)

    print("Old gate:", old_gate)
    print("New gate:", env.current_gate)
    print("Gate passed:", info["gate_passed"])

    print_result("Gate pass detected", info["gate_passed"])
    print_result("Gate incremented", env.current_gate == 1)
    print_result("Episode continues", not terminated)


def test_episode_truncation():
    print("\n--- EPISODE TRUNCATION TEST ---")

    env = QuadrotorRacingEnv()
    env.reset(seed=0)

    # Avoid running 1200 dynamics steps
    env.current_step = env.max_steps - 1

    env.quad.p = np.array([-1.0, 0.0, -1.5])
    env.quad.v[:] = 0.0
    env.quad.euler[:] = 0.0
    env.quad.rates[:] = 0.0

    hover_rpm = np.sqrt(env.quad.g / (4.0 * env.quad.kw))
    env.quad.omega[:] = hover_rpm

    env.F_ext[:] = 0.0
    env.M_ext[:] = 0.0

    hover_action = (
        2.0 * (hover_rpm - env.quad.omega_min)
        / (env.quad.omega_max - env.quad.omega_min)
        - 1.0
    )
    action = np.full(4, hover_action, dtype=np.float32)

    _, _, terminated, truncated, _ = env.step(action)

    print("Current step:", env.current_step)
    print("Maximum steps:", env.max_steps)

    print_result("Time-limit truncation", truncated)
    print_result("Not collision terminated", not terminated)


def test_environment_dynamics():
    print("\n--- ENVIRONMENT + DYNAMICS TEST ---")

    env = QuadrotorRacingEnv()
    env.reset(seed=0)

    # Controlled level hover condition
    env.quad.p = np.array([-1.0, 0.0, -1.5])
    env.quad.v[:] = 0.0
    env.quad.euler[:] = 0.0
    env.quad.rates[:] = 0.0

    hover_rpm = np.sqrt(env.quad.g / (4.0 * env.quad.kw))
    env.quad.omega[:] = hover_rpm

    env.F_ext[:] = 0.0
    env.M_ext[:] = 0.0

    initial_position = env.quad.p.copy()

    hover_action = (
        2.0 * (hover_rpm - env.quad.omega_min)
        / (env.quad.omega_max - env.quad.omega_min)
        - 1.0
    )
    action = np.full(4, hover_action, dtype=np.float32)

    for _ in range(100):
        _, _, terminated, truncated, _ = env.step(action)

        if terminated or truncated:
            break

    print("Initial position:", initial_position)
    print("Final position:", env.quad.p)

    print_result(
        "Hover through environment",
        np.allclose(
            env.quad.p,
            initial_position,
            atol=1e-8
        )
    )


if __name__ == "__main__":
    print("=" * 60)
    print("QUADROTOR RACING ENVIRONMENT TESTS")
    print("=" * 60)

    test_reset()
    test_seed_reproducibility()
    test_gate_transform()
    test_observation_structure()
    test_progress_reward()
    test_gate_pass_reward()
    test_offcenter_gate_pass()
    test_gate_collision()
    test_ground_collision()
    test_gate_switching()
    test_episode_truncation()
    test_environment_dynamics()

    print("\n" + "=" * 60)
    print("ALL ENVIRONMENT TESTS PASSED")
    print("=" * 60)