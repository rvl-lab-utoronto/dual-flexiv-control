// Hardware-free exercise of the native controller used by test_dynamic_native.py.
#include "dynamic_control.hpp"
#include <atomic>
#include <cassert>
#include <limits>
#include <thread>

using namespace dynamic_control;

struct Robot
{
    enum class Mode { IDLE, NRT_JOINT_IMPEDANCE, NRT_CARTESIAN_MOTION_FORCE };
    Mode current = Mode::NRT_JOINT_IMPEDANCE;
    Pose tcp_pose{0.2, 0.3, 0.4, 1, 0, 0, 0};
    Pose hold{};
    Cartesian last_wrench{};
    std::vector<double> k, z;
    int switches = 0, gain_updates = 0, sends = 0;

    Mode mode() const { return current; }
    const Robot& states() const { return *this; }
    void Stop() { current = Mode::IDLE; }
    void SetPassiveForceControl(bool passive) { assert(current == Mode::IDLE && !passive); }
    void SwitchMode(Mode next)
    {
        if (next == Mode::NRT_JOINT_IMPEDANCE) {
            assert(last_wrench == Cartesian{});
        }
        ++switches;
        current = next;
        tcp_pose[0] += 0.001; // Detect a hold based on stale pre-transition state.
    }
    void SetForceControlFrame(int world) { assert(world == 1); }
    void SetMaxContactWrench(const Cartesian& limits) { assert(limits[2] == 8); }
    void SetForceControlAxis(const std::array<bool, 6>& axes,
        const std::array<double, 3>& max_vel)
    {
        assert(axes[2] && max_vel[2] == 0.02);
    }
    void SetJointImpedance(const std::vector<double>& gain, const std::vector<double>& ratio)
    {
        assert(current == Mode::NRT_JOINT_IMPEDANCE);
        ++gain_updates;
        k = gain;
        z = ratio;
    }
    void SetCartesianImpedance(const Cartesian& gain, const Cartesian& ratio)
    {
        assert(current == Mode::NRT_CARTESIAN_MOTION_FORCE);
        assert(gain[2] == 1000 && ratio[2] == 0.7);
        ++gain_updates;
    }
    void SendCartesianMotionForce(const Pose& pose, const Cartesian& wrench, const Cartesian& vel,
        double v, double w, double a, double alpha)
    {
        assert(current == Mode::NRT_CARTESIAN_MOTION_FORCE);
        assert(vel == Cartesian{} && v == 0.02 && w == 0.2 && a == 0.2 && alpha == 0.8);
        ++sends;
        hold = pose;
        last_wrench = wrench;
    }
};

template <class Func>
void Reject(Func f)
{
    try {
        f();
        assert(false);
    } catch (const std::exception&) {
    }
}

int main()
{
    using namespace std::chrono_literals;
    const auto owner = std::this_thread::get_id();
    std::atomic<int> samples = 0;
    StateClock clock;
    assert(clock.Observe({100, 0}, 10, 200));
    WithTelemetry(1ms, [&] {
        auto deadline = std::chrono::steady_clock::now() + 1s;
        while (samples < 2 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
    }, [&] {
        assert(owner == std::this_thread::get_id());
        const int n = ++samples;
        assert(clock.Observe({100, n}, 10 + n, 200));
        assert(!clock.Observe({100, n}, 11 + n, 200));
    });
    assert(samples >= 2);
    Reject([&] { clock.Observe(clock.timestamp, 211 + samples, 200); });
    Reject([&] { clock.Observe({99, 1}, 11 + samples, 200); });
    Reject([] {
        WithTelemetry(1ms, [] { throw std::runtime_error("switch failed"); }, [] {});
    });

    Limits limits;
    limits.contact[2] = 8;
    limits.linear_vel = 0.3;
    limits.angular_acc = 0.8;
    Robot robot;
    Controller arm(std::vector<double>(7, 500), {}, {1200, 2000, 2000, 200, 200, 200}, limits);
    std::vector<Applied> unloaded;
    auto update = [&](const std::vector<double>& row) {
        return arm.Update(robot, row, 1, [&](auto sample) { unloaded.push_back(sample); });
    };
    std::vector<double> joint(28);
    joint[0] = 1;
    std::fill_n(joint.begin() + 2, 7, 0.6);
    assert(update(joint));
    assert(!arm.force() && arm.applied()[2] == 300 && arm.applied()[9] == 0.7);
    assert(robot.k[6] == 300 && robot.z[6] == 0.7 && !robot.switches);
    assert(!update(joint) && robot.gain_updates == 1);
    std::vector<double> force{2, 1, 1000, 1000, 1000, 100, 100, 100, 0,
        0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    auto bad = [&](std::vector<double> v, int i, double x) {
        v.at(i) = x;
        Reject([&] { update(v); });
    };
    bad(joint, 2, 0.7); // Coefficients changed without incrementing the revision.
    bad(force, 0, 3);
    bad(force, 1, -1);
    bad(force, 2, 1500); // Beyond this robot's nominal stiffness.
    bad(force, 4, std::numeric_limits<double>::quiet_NaN());
    bad(force, 8, 0.1);
    bad(force, 9, 0.9);
    bad(force, 15, 0.1);
    bad(force, 18, 0.5);
    bad(force, 19, 1); // No moment axes with a contact cap.
    bad(force, 24, 3); // Entry must be unloaded.
    assert(!robot.switches && robot.gain_updates == 1);
    assert(update(force));
    const auto anchor = robot.tcp_pose;
    arm.SendForce(robot, anchor);
    assert(arm.applied()[28] == anchor[0] && robot.hold == anchor && robot.switches == 1);
    bad(force, 23, 5); // Unselected axis.
    bad(force, 24, 9); // Beyond contact limit.
    force[24] = 7;
    bad(force, 22, 8); // Norm > 10 N.
    assert(!update(force));
    arm.SendForce(robot, anchor);
    assert(robot.last_wrench[2] == 7 && robot.gain_updates == 2);
    robot.tcp_pose[0] += 0.01;
    force[0] = 3;
    force[2] = 900;
    Reject([&] { update(force); });
    force[24] = 0;
    assert(update(force) && robot.switches == 1 && robot.gain_updates == 3);
    assert(unloaded.size() == 1 && unloaded[0][0] == 2 && unloaded[0][24] == 0);
    arm.SendForce(robot, robot.tcp_pose);
    assert(robot.hold == anchor);
    auto pose = anchor;
    pose[3] = -1;
    arm.CheckTravel(pose);
    pose[0] += 0.035;
    Reject([&] { arm.SendForce(robot, pose); });
    pose = anchor;
    pose[3] = std::cos(0.08);
    pose[4] = std::sin(0.08);
    Reject([&] { arm.SendForce(robot, pose); });
    pose[3] = 0;
    Reject([&] { arm.SendForce(robot, pose); });
    force[24] = 4;
    assert(!update(force));
    arm.SendForce(robot, robot.tcp_pose);
    joint[0] = 4;
    bad(joint, 9, 0.6); // Only a complete zero vector means startup damping.
    bad(joint, 2, 1.1);
    assert(robot.last_wrench[2] == 4 && unloaded.size() == 1);
    std::fill_n(joint.begin() + 9, 7, 0.4);
    assert(update(joint) && !arm.force() && robot.switches == 2);
    assert(unloaded.size() == 2 && unloaded[1][0] == 3 && unloaded[1][24] == 0);
    assert(arm.applied()[28] == 0 && robot.k[0] == 300 && robot.z[0] == 0.4);
    CheckFresh(500, 450, 100);
    Reject([] { CheckFresh(500, 501, 100); });
    Reject([] { CheckFresh(500, 399, 100); });
}
