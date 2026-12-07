"""Make the arm yield to a push: read the external force, stream joint targets.

An admittance loop on the joint-position interface. The arm holds still until
you push the tool; it then moves the way you push at a speed proportional to the
force, keeps the tool's orientation, and stays where you leave it::

    python compliant.py ~/dual-flexiv-control/runtime

Each cycle: external force at the tool (``<side>/wrench_world``) minus the bias
measured at the start -> deadband -> tool velocity ``force / damping`` -> joint
velocity through the Jacobian -> integrate into the next joint target.

Limits, all enforced here (the service adds its own jump guard and workspace
bounds): tool speed, distance from the starting point, joint speed, joint range,
how far the target may lead the measured arm, and a force above which the run
ends. Do not touch the arm during the first second: that is when the force bias
is measured.
"""

import argparse
import logging
import time

import numpy as np

import rizon4s_kinematics as kin


class Admittance:
    """Turns an external force at the tool into the next joint target.

    Works in the robot's base frame. ``step`` is pure arithmetic on its
    arguments and the commanded joint state, so it can be tested without a robot.
    """

    def __init__(self, q0, *, tcp_offset=(0.0, 0.0, 0.0), damping=150.0, deadband=4.0,
                 max_speed=0.10, max_reach=0.15, max_joint_speed=0.5, max_lead=0.08,
                 joint_limits=None, limit_margin=0.1, filter_s=0.05,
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
        self.force = np.zeros(3)      # filtered, bias-free force [N]
        self.velocity = np.zeros(3)   # tool velocity being commanded [m/s]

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

    def step(self, force, dt: float, q_measured=None) -> np.ndarray:
        """Advance by ``dt`` under ``force`` (base frame, bias removed); returns the joint target."""
        alpha = 1.0 if self.filter_s <= 0 else min(1.0, dt / self.filter_s)
        self.force += alpha * (np.asarray(force, dtype=np.float64) - self.force)
        self.velocity = self.tool_velocity(self.force)

        _, r = kin.fk(self.q, self.tcp_offset)
        # Hold the starting orientation: angular velocity that removes the error.
        omega = self.orientation_gain * kin.rot_to_vec(self.r0 @ r.T)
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


def measure_bias(episode, side: str, seconds: float, max_std: float, attempts: int = 5):
    """Mean external force while nobody touches the arm; None if it never settles."""
    name = f"{side}/wrench_world"
    for _ in range(attempts):
        t_end = time.monotonic() + seconds
        samples = []
        while time.monotonic() < t_end and episode.active:
            samples.append(episode.latest(name).newest[:3].copy())
            time.sleep(0.005)
        if not episode.active or len(samples) < 20:
            return None
        samples = np.asarray(samples)
        if float(samples.std(axis=0).max()) <= max_std:
            return samples.mean(axis=0)
    return None


def main() -> None:
    from dfc_policy_client import PolicyClient

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runtime_dir", nargs="?")
    parser.add_argument("--damping", type=float, default=150.0,
                        help="N per m/s: higher is heavier to push (default 150)")
    parser.add_argument("--deadband", type=float, default=4.0, help="force ignored [N]")
    parser.add_argument("--max-speed", type=float, default=0.10, help="tool speed limit [m/s]")
    parser.add_argument("--max-reach", type=float, default=0.15,
                        help="how far the tool may go from where it started [m]")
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

        log.info("%s: hands off — measuring the force bias", side)
        episode.command(q={side: q0})
        bias = measure_bias(episode, side, seconds=1.0, max_std=1.0)
        if bias is None:
            note = "the force reading never settled; was the arm being touched?"
            log.error(note)
            episode.done(success=False, note=note)
            if args.once:
                break
            continue
        log.info("%s: bias %s N; compliant now (%.0f N/(m/s), deadband %.0f N, <= %.2f m/s, "
                 "within %.2f m)", side, np.round(bias, 2), args.damping, args.deadband,
                 args.max_speed, args.max_reach)

        arm = Admittance(q0, tcp_offset=tcp_offset, damping=args.damping, deadband=args.deadband,
                         max_speed=args.max_speed, max_reach=args.max_reach,
                         joint_limits=joint_limits)
        rate = episode.rate(args.rate)
        dt = 1.0 / args.rate
        t0 = time.monotonic()
        peak_force = travelled = 0.0
        note, ok = "", True
        while episode.active:
            t = time.monotonic() - t0
            if args.duration and t >= args.duration:
                break
            wrench = episode.latest(f"{side}/wrench_world")
            if wrench.age_s() > 0.1:
                note, ok = f"force reading is {wrench.age_s():.2f}s old; stopping", False
                break
            force_world = wrench.newest[:3] - bias
            if fake and t < fake[3]:
                force_world = force_world + np.asarray(fake[:3])
            push = float(np.linalg.norm(force_world))
            peak_force = max(peak_force, push)
            if push > args.max_force:
                note, ok = f"push of {push:.0f} N is over the {args.max_force:.0f} N limit; stopping", False
                break
            target = arm.step(r_world_base.T @ force_world, dt, q_measured=episode.q(side))
            episode.command(q={side: target})
            travelled = max(travelled, float(np.linalg.norm(arm.displacement())))
            rate.sleep()

        if episode.active:
            moved = r_world_base @ arm.displacement()
            summary = (f"peak push {peak_force:.1f} N; furthest {travelled * 100:.1f} cm; "
                       f"ended {np.round(moved * 100, 1)} cm from the start (world x,y,z)")
            log.info(note or summary)
            log.info("run ended: %s", episode.done(success=ok, note=note or summary))
        log.info("targets rejected: %d, late: %d", episode.rejected, episode.late)
        if args.once:
            break


if __name__ == "__main__":
    main()
