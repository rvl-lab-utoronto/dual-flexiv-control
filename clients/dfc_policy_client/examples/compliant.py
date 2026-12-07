"""Make the arm yield to a push or a twist: read the external wrench, stream joint targets.

An admittance loop on the joint-position interface. The arm holds still until
you push or twist the tool; it then moves the way you push at a speed
proportional to the force, turns the way you twist at a rate proportional to the
torque, and stays where you leave it::

    python compliant.py ~/dual-flexiv-control/runtime

Each cycle: external wrench at the tool (``<side>/wrench_world``) minus the bias
measured at the start -> deadbands -> tool velocity ``force / damping`` and
angular velocity ``torque / turn_damping`` -> joint velocity through the
Jacobian -> integrate into the next joint target.

Limits, all enforced here (the service adds its own jump guard and workspace
bounds): tool speed, distance from the starting point, turn rate, angle from the
starting orientation, joint speed, joint range, how far the target may lead the
measured arm, and a force above which the run ends. Do not touch the arm during
the first second: that is when the bias is measured.
"""

import argparse
import logging
import time

import numpy as np

import rizon4s_kinematics as kin


class Admittance:
    """Turns an external force and torque at the tool into the next joint target.

    Works in the robot's base frame. ``step`` is pure arithmetic on its
    arguments and the commanded joint state, so it can be tested without a robot.
    """

    def __init__(self, q0, *, tcp_offset=(0.0, 0.0, 0.0), damping=60.0, deadband=4.0,
                 max_speed=0.25, max_reach=0.25, max_joint_speed=1.0, max_lead=0.08,
                 joint_limits=None, limit_margin=0.1, filter_s=0.05,
                 turn_damping=10.0, turn_deadband=1.5, max_turn_speed=0.6, max_turn=0.5,
                 orientation_gain=2.0, posture_gain=0.5, dls=0.02):
        self.q = np.asarray(q0, dtype=np.float64).copy()   # commanded joints
        self.q0 = self.q.copy()
        self.tcp_offset = np.asarray(tcp_offset, dtype=np.float64)
        self.p0, self.r0 = kin.fk(self.q, self.tcp_offset)
        self.damping, self.deadband = float(damping), float(deadband)
        self.max_speed, self.max_reach = float(max_speed), float(max_reach)
        self.max_joint_speed, self.max_lead = float(max_joint_speed), float(max_lead)
        self.limits = None if joint_limits is None else (
            np.asarray(joint_limits[0], dtype=np.float64) + limit_margin,
            np.asarray(joint_limits[1], dtype=np.float64) - limit_margin,
        )
        self.filter_s = float(filter_s)
        self.orientation_gain, self.posture_gain, self.dls = orientation_gain, posture_gain, dls
        self.turn_damping, self.turn_deadband = float(turn_damping), float(turn_deadband)
        self.max_turn_speed, self.max_turn = float(max_turn_speed), float(max_turn)
        self.r_target = self.r0.copy()  # orientation being held; a twist moves it
        self.force = np.zeros(3)      # filtered, bias-free force [N]
        self.torque = np.zeros(3)     # filtered, bias-free torque [N m]
        self.velocity = np.zeros(3)   # tool velocity being commanded [m/s]
        self.turn_rate = np.zeros(3)  # tool angular velocity being commanded [rad/s]

    def tool_velocity(self, force) -> np.ndarray:
        """Force [N] -> tool velocity [m/s]: deadband, damping, speed and reach limits."""
        magnitude = float(np.linalg.norm(force))
        if magnitude <= self.deadband:
            return np.zeros(3)
        v = force * (magnitude - self.deadband) / magnitude / self.damping
        speed = float(np.linalg.norm(v))
        if speed > self.max_speed:
            v *= self.max_speed / speed
        # At the edge of the allowed sphere, keep only motion that does not leave it.
        offset = kin.fk(self.q, self.tcp_offset)[0] - self.p0
        distance = float(np.linalg.norm(offset))
        if distance >= self.max_reach:
            outward = offset / distance
            v -= max(0.0, float(v @ outward)) * outward
        return v

    def tool_turn_rate(self, torque) -> np.ndarray:
        """Torque [N m] -> angular velocity [rad/s]: deadband, damping, rate and angle limits."""
        magnitude = float(np.linalg.norm(torque))
        if magnitude <= self.turn_deadband:
            return np.zeros(3)
        w = torque * (magnitude - self.turn_deadband) / magnitude / self.turn_damping
        rate = float(np.linalg.norm(w))
        if rate > self.max_turn_speed:
            w *= self.max_turn_speed / rate
        # At the allowed angle from the start, keep only turning that does not add to it.
        turned = kin.rot_to_vec(self.r_target @ self.r0.T)
        angle = float(np.linalg.norm(turned))
        if angle >= self.max_turn:
            axis = turned / angle
            w -= max(0.0, float(w @ axis)) * axis
        return w

    def step(self, force, dt: float, q_measured=None, torque=None) -> np.ndarray:
        """Advance by ``dt`` under ``force`` and ``torque`` (base frame, bias removed).

        Returns the joint target. Without a torque the orientation is held.
        """
        alpha = 1.0 if self.filter_s <= 0 else min(1.0, dt / self.filter_s)
        self.force += alpha * (np.asarray(force, dtype=np.float64) - self.force)
        self.velocity = self.tool_velocity(self.force)
        applied = np.zeros(3) if torque is None else np.asarray(torque, dtype=np.float64)
        self.torque += alpha * (applied - self.torque)
        self.turn_rate = self.tool_turn_rate(self.torque)
        self.r_target = _exp(self.turn_rate * dt) @ self.r_target

        _, r = kin.fk(self.q, self.tcp_offset)
        # Follow the held orientation: the twist's rate plus what removes the error.
        omega = self.turn_rate + self.orientation_gain * kin.rot_to_vec(self.r_target @ r.T)
        jac = kin.jacobian(self.q, self.tcp_offset)
        # Damped least squares: well behaved near a singularity.
        pinv = jac.T @ np.linalg.inv(jac @ jac.T + self.dls**2 * np.eye(6))
        dq = pinv @ np.concatenate([self.velocity, omega])
        # The seventh degree of freedom drifts back to the starting posture.
        dq += (np.eye(kin.DOF) - pinv @ jac) @ (self.posture_gain * (self.q0 - self.q))
        fastest = float(np.abs(dq).max())
        if fastest > self.max_joint_speed:
            dq *= self.max_joint_speed / fastest

        target = self.q + dq * dt
        if self.limits is not None:
            target = np.clip(target, *self.limits)
        if q_measured is not None:  # never run ahead of an arm that is not following
            measured = np.asarray(q_measured, dtype=np.float64)
            target = measured + np.clip(target - measured, -self.max_lead, self.max_lead)
        self.q = target
        return target.copy()

    def displacement(self) -> np.ndarray:
        """Where the commanded tool point is relative to the start [m], base frame."""
        return kin.fk(self.q, self.tcp_offset)[0] - self.p0

    def turned(self) -> float:
        """Angle of the commanded tool orientation from the start [rad]."""
        return float(np.linalg.norm(kin.rot_to_vec(kin.fk(self.q, self.tcp_offset)[1] @ self.r0.T)))


def _exp(w) -> np.ndarray:
    """Rotation matrix of a rotation vector (axis * angle)."""
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(w) / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * kx @ kx


def measure_bias(episode, side: str, seconds: float, max_std: float, attempts: int = 5):
    """Mean external wrench [6] while nobody touches the arm; None if it never settles."""
    name = f"{side}/wrench_world"
    for _ in range(attempts):
        t_end = time.monotonic() + seconds
        samples = []
        while time.monotonic() < t_end and episode.active:
            samples.append(episode.latest(name).newest[:6].copy())
            time.sleep(0.005)
        if not episode.active or len(samples) < 20:
            return None
        samples = np.asarray(samples)
        if float(samples[:, :3].std(axis=0).max()) <= max_std:
            return samples.mean(axis=0)
    return None


def main() -> None:
    from dfc_policy_client import PolicyClient

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runtime_dir", nargs="?")
    parser.add_argument("--damping", type=float, default=60.0,
                        help="N per m/s: higher is heavier to push (default 60)")
    parser.add_argument("--deadband", type=float, default=4.0, help="force ignored [N]")
    parser.add_argument("--max-speed", type=float, default=0.25, help="tool speed limit [m/s]")
    parser.add_argument("--max-reach", type=float, default=0.25,
                        help="how far the tool may go from where it started [m]")
    parser.add_argument("--turn-damping", type=float, default=10.0,
                        help="N m per rad/s: higher is heavier to twist (default 10)")
    parser.add_argument("--turn-deadband", type=float, default=1.5, help="torque ignored [N m]")
    parser.add_argument("--max-turn-speed", type=float, default=0.6, help="turn rate limit [rad/s]")
    parser.add_argument("--max-turn", type=float, default=0.5,
                        help="how far the tool may turn from its starting orientation [rad]")
    parser.add_argument("--no-turn", action="store_true", help="ignore torque; hold orientation")
    parser.add_argument("--max-force", type=float, default=40.0,
                        help="end the run if the push exceeds this [N]")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="end after this many seconds (0: until the run's own limit)")
    parser.add_argument("--rate", type=float, default=100.0, help="command rate [Hz]")
    parser.add_argument("--fake-force", default="",
                        help="testing: 'fx,fy,fz,seconds' world-frame force added for the first seconds")
    parser.add_argument("--once", action="store_true", help="exit after the first run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger("compliant")
    if not (0 < args.max_speed <= 0.25 and 0 < args.max_reach <= 0.30 and args.damping >= 50):
        parser.error("limits: --max-speed <= 0.25 m/s, --max-reach <= 0.30 m, --damping >= 50")
    if not (0 < args.max_turn_speed <= 1.0 and 0 < args.max_turn <= 1.0 and args.turn_damping >= 4):
        parser.error("limits: --max-turn-speed <= 1 rad/s, --max-turn <= 1 rad, --turn-damping >= 4")
    fake = [float(x) for x in args.fake_force.split(",")] if args.fake_force else None

    client = PolicyClient(args.runtime_dir, name="compliant")
    for episode in client.episodes():
        side = episode.sides[0]
        if episode.dof(side) != kin.DOF:
            episode.done(success=False, note="this program only knows the 7-joint Rizon 4s")
            break
        q0 = episode.wait_q(side)
        flange = episode.latest(f"{side}/flange_pose").newest
        tcp = episode.latest(f"{side}/eef").newest
        # Calibrate from telemetry rather than configuration: how the base sits in
        # the world frame the forces are reported in, and where the tool point is.
        r_flange = kin.quat_to_rot(flange[3:])
        r_world_base = r_flange @ kin.fk(q0)[1].T
        tcp_offset = r_flange.T @ (tcp[:3] - flange[:3])
        if not np.isfinite(tcp_offset).all() or np.linalg.norm(tcp_offset) > 0.5:
            tcp_offset = np.zeros(3)
        limits = episode.latest(f"{side}/joint_limits")
        joint_limits = (limits.newest[:kin.DOF], limits.newest[kin.DOF:]) if limits.n else None

        log.info("%s: hands off — measuring the force and torque bias", side)
        episode.command(q={side: q0})
        bias = measure_bias(episode, side, seconds=1.0, max_std=1.0)
        if bias is None:
            note = "the force reading never settled; was the arm being touched?"
            log.error(note)
            episode.done(success=False, note=note)
            if args.once:
                break
            continue
        log.info("%s: bias %s N, %s N m; compliant now (%.0f N/(m/s), deadband %.0f N, "
                 "<= %.2f m/s, within %.2f m; turning %s)", side, np.round(bias[:3], 2),
                 np.round(bias[3:], 2), args.damping, args.deadband, args.max_speed, args.max_reach,
                 "off" if args.no_turn else f"{args.turn_damping:.0f} N m/(rad/s), deadband "
                 f"{args.turn_deadband:.1f} N m, <= {args.max_turn_speed:.1f} rad/s, within "
                 f"{args.max_turn:.1f} rad")

        arm = Admittance(q0, tcp_offset=tcp_offset, damping=args.damping, deadband=args.deadband,
                         max_speed=args.max_speed, max_reach=args.max_reach,
                         turn_damping=args.turn_damping, turn_deadband=args.turn_deadband,
                         max_turn_speed=args.max_turn_speed, max_turn=args.max_turn,
                         joint_limits=joint_limits)
        rate = episode.rate(args.rate)
        dt = 1.0 / args.rate
        t0 = time.monotonic()
        peak_force = peak_torque = travelled = turned = 0.0
        note, ok = "", True
        while episode.active:
            t = time.monotonic() - t0
            if args.duration and t >= args.duration:
                break
            wrench = episode.latest(f"{side}/wrench_world")
            if wrench.age_s() > 0.1:
                note, ok = f"force reading is {wrench.age_s():.2f}s old; stopping", False
                break
            force_world = wrench.newest[:3] - bias[:3]
            torque_world = None if args.no_turn else wrench.newest[3:6] - bias[3:]
            if fake and t < fake[3]:
                force_world = force_world + np.asarray(fake[:3])
            push = float(np.linalg.norm(force_world))
            peak_force = max(peak_force, push)
            if push > args.max_force:
                note, ok = f"push of {push:.0f} N is over the {args.max_force:.0f} N limit; stopping", False
                break
            if torque_world is not None:
                peak_torque = max(peak_torque, float(np.linalg.norm(torque_world)))
            target = arm.step(r_world_base.T @ force_world, dt, q_measured=episode.q(side),
                              torque=None if torque_world is None else r_world_base.T @ torque_world)
            episode.command(q={side: target})
            travelled = max(travelled, float(np.linalg.norm(arm.displacement())))
            turned = max(turned, arm.turned())
            rate.sleep()

        if episode.active:
            moved = r_world_base @ arm.displacement()
            summary = (f"peak push {peak_force:.1f} N, twist {peak_torque:.1f} N m; furthest "
                       f"{travelled * 100:.1f} cm, turned up to {np.degrees(turned):.0f} deg; "
                       f"ended {np.round(moved * 100, 1)} cm from the start (world x,y,z)")
            log.info(note or summary)
            log.info("run ended: %s", episode.done(success=ok, note=note or summary))
        log.info("targets rejected: %d, late: %d", episode.rejected, episode.late)
        if args.once:
            break


if __name__ == "__main__":
    main()
