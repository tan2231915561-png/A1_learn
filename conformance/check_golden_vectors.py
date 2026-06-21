#!/usr/bin/env python3
import argparse
import json
import math
import sys


LEG_ORDER = ["FR", "FL", "RR", "RL"]
SIDE_SIGN = {"FR": -1.0, "FL": 1.0, "RR": -1.0, "RL": 1.0}


def vec_sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def vec_add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def assert_close_vec(actual, expected, tol, name):
    for axis, av, ev in zip("xyz", actual, expected):
        if not math.isfinite(av) or abs(av - ev) > tol:
            raise AssertionError(
                f"{name}.{axis}: actual={av:.12g} expected={ev:.12g} tol={tol:.3g}"
            )


def assert_close(actual, expected, tol, name):
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        raise AssertionError(
            f"{name}: actual={actual:.12g} expected={expected:.12g} tol={tol:.3g}"
        )


def hip_position(golden, leg):
    return golden["geometry"]["hip_position_body"][leg]


def foot_position_hip(golden, leg, q):
    abad = golden["geometry"]["abad_link_length"]
    hip = golden["geometry"]["hip_link_length"]
    knee = golden["geometry"]["knee_link_length"]
    l1 = SIDE_SIGN[leg] * abad
    l2 = -hip
    l3 = -knee
    q1, q2, q3 = q
    s1, s2, s3 = math.sin(q1), math.sin(q2), math.sin(q3)
    c1, c2, c3 = math.cos(q1), math.cos(q2), math.cos(q3)
    c23 = c2 * c3 - s2 * s3
    s23 = s2 * c3 + c2 * s3
    return [
        l3 * s23 + l2 * s2,
        -l3 * s1 * c23 + l1 * c1 - l2 * c2 * s1,
        l3 * c1 * c23 + l1 * s1 + l2 * c1 * c2,
    ]


def foot_position_body(golden, leg, q):
    return vec_add(hip_position(golden, leg), foot_position_hip(golden, leg, q))


def clamp_unit(value):
    return max(-1.0, min(1.0, value))


def solve_leg_ik_body(golden, leg, foot_body):
    foot_hip = vec_sub(foot_body, hip_position(golden, leg))
    px, py, pz = foot_hip
    abad = golden["geometry"]["abad_link_length"]
    hip = golden["geometry"]["hip_link_length"]
    knee = golden["geometry"]["knee_link_length"]
    b2y = abad * SIDE_SIGN[leg]
    b3z = -hip
    b4z = -knee
    c2 = px * px + py * py + pz * pz
    shoulder_distance2 = c2 - abad * abad
    if shoulder_distance2 < -1e-12:
        raise AssertionError(f"{leg} IK shoulder distance unreachable")
    b = math.sqrt(max(0.0, shoulder_distance2))
    min_reach = abs(abs(b3z) - abs(b4z))
    max_reach = abs(b3z) + abs(b4z)
    if b < min_reach - 1e-9 or b > max_reach + 1e-9:
        raise AssertionError(f"{leg} IK reach unreachable")
    lateral_plane = py * py + pz * pz - b2y * b2y
    if lateral_plane < -1e-12:
        raise AssertionError(f"{leg} IK lateral plane unreachable")
    l = math.sqrt(max(0.0, lateral_plane))
    q1 = math.atan2(pz * b2y + py * l, py * b2y - pz * l)
    temp = clamp_unit((b3z * b3z + b4z * b4z - b * b) /
                      (2.0 * abs(b3z * b4z)))
    q3 = -(math.pi - math.acos(temp))
    a1 = py * math.sin(q1) - pz * math.cos(q1)
    a2 = px
    m1 = b4z * math.sin(q3)
    m2 = b3z + b4z * math.cos(q3)
    q2 = math.atan2(m1 * a1 + m2 * a2, m1 * a2 - m2 * a1)
    return [q1, q2, q3]


def det_j(golden, leg, q):
    abad = golden["geometry"]["abad_link_length"]
    hip = golden["geometry"]["hip_link_length"]
    knee = golden["geometry"]["knee_link_length"]
    l1 = abad * SIDE_SIGN[leg]
    l2 = -hip
    l3 = -knee
    q1, q2, q3 = q
    s1, s2, s3 = math.sin(q1), math.sin(q2), math.sin(q3)
    c1, c2, c3 = math.cos(q1), math.cos(q2), math.cos(q3)
    c23 = c2 * c3 - s2 * s3
    s23 = s2 * c3 + c2 * s3
    j00 = 0.0
    j01 = l3 * c23 + l2 * c2
    j02 = l3 * c23
    j10 = -l3 * c1 * c23 - l2 * c1 * c2 - l1 * s1
    j11 = l3 * s1 * s23 + l2 * s1 * s2
    j12 = l3 * s1 * s23
    j20 = -l3 * s1 * c23 - l2 * c2 * s1 + l1 * c1
    j21 = -l3 * c1 * s23 - l2 * c1 * s2
    j22 = -l3 * c1 * s23
    return (j00 * (j11 * j22 - j12 * j21)
            - j01 * (j10 * j22 - j12 * j20)
            + j02 * (j10 * j21 - j11 * j20))


def run_checks(golden):
    tol = golden["tolerances"]
    for leg in LEG_ORDER:
        assert_close_vec(
            foot_position_hip(golden, leg, golden["zero_pose"]["q_leg"]),
            golden["zero_pose"]["foot_hip"][leg],
            tol["fk_abs"],
            f"zero foot_hip {leg}",
        )
        assert_close_vec(
            foot_position_body(golden, leg, golden["zero_pose"]["q_leg"]),
            golden["zero_pose"]["foot_body"][leg],
            tol["fk_abs"],
            f"zero foot_body {leg}",
        )

    for item in golden["fk_oracles"]:
        leg = item["leg"]
        assert_close_vec(
            foot_position_body(golden, leg, item["q"]),
            item["foot_body"],
            tol["fk_abs"],
            f"fk oracle {leg}",
        )

    for leg in LEG_ORDER:
        expected_q = golden["normal_stand"]["q_by_leg"][leg]
        actual_q = solve_leg_ik_body(golden, leg, golden["normal_stand"]["foot_body"][leg])
        assert_close_vec(actual_q, expected_q, tol["ik_abs"], f"normal stand IK {leg}")
        assert_close_vec(
            foot_position_body(golden, leg, actual_q),
            golden["normal_stand"]["foot_body"][leg],
            tol["fk_abs"],
            f"normal stand FK round trip {leg}",
        )

    assert_close(
        det_j(golden, "FR", golden["normal_stand"]["q_by_leg"]["FR"]),
        golden["normal_stand"]["det_j_fr"],
        tol["det_j_abs"],
        "normal stand detJ FR",
    )


def main():
    parser = argparse.ArgumentParser(description="Check A1_Base golden vectors.")
    parser.add_argument("--golden", default="conformance/golden_vectors.json")
    args = parser.parse_args()
    with open(args.golden, "r", encoding="utf-8") as f:
        golden = json.load(f)
    run_checks(golden)
    print("A1_Base golden vectors passed")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        sys.exit(1)

