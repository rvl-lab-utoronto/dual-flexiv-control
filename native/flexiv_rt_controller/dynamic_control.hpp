#pragma once

// One instance per arm. The command and feedback layouts must match
// dual_flexiv_control.control.dynamic. The feedback is published by the caller
// only once the RDK has accepted the corresponding motion command.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dynamic_control {

constexpr std::size_t kK = 2, kZ = 9, kAxes = 16, kWrench = 22, kRequestSize = 28;
using Applied = std::array<double, kRequestSize + 7>;
using Pose = std::array<double, 7>;
using Cartesian = std::array<double, 6>;

struct Limits
{
    Cartesian contact{40, 40, 40, 12, 12, 12};
    double linear_vel = 0.02, angular_vel = 0.2, linear_acc = 0.2, angular_acc = 1.0;

    void Bound()
    {
        for (double x : contact) {
            if (!(std::isfinite(x) && x >= 0)) {
                throw std::invalid_argument("invalid maximum contact wrench");
            }
        }
        auto bound = [](double x, double cap) {
            if (!(std::isfinite(x) && x > 0)) {
                throw std::invalid_argument("invalid Cartesian motion limit");
            }
            return std::min(x, cap);
        };
        const Limits caps;
        linear_vel = bound(linear_vel, caps.linear_vel);
        angular_vel = bound(angular_vel, caps.angular_vel);
        linear_acc = bound(linear_acc, caps.linear_acc);
        angular_acc = bound(angular_acc, caps.angular_acc);
        if (linear_vel < 0.005) {
            throw std::invalid_argument("linear velocity below RDK force-axis minimum");
        }
    }
};

inline void CheckFresh(std::int64_t now, std::int64_t stamp, std::int64_t timeout)
{
    if (stamp <= 0 || stamp > now || now - stamp > timeout) {
        throw std::runtime_error("dynamic controller input stale or invalid");
    }
}

// The control loop remains the only telemetry writer. During a blocking mode
// or gain change, the worker owns controller state up to the join in get().
// RDK 1.8 permits concurrent Robot::states() copies during these operations.
// https://github.com/flexivrobotics/flexiv_rdk/issues/198
template <class Configure, class Poll>
void WithTelemetry(std::chrono::nanoseconds period, Configure configure, Poll poll)
{
    auto worker = std::async(std::launch::async, configure);
    while (worker.wait_for(period) == std::future_status::timeout) {
        poll();
    }
    worker.get();
}

// Re-reading the same cached RDK state must not refresh the host's watchdog.
struct StateClock
{
    std::pair<int, int> timestamp{};
    std::int64_t received_ns = 0;

    bool Observe(std::pair<int, int> stamp, std::int64_t now, std::int64_t timeout)
    {
        if (stamp < timestamp) {
            throw std::runtime_error("robot state timestamp regressed");
        }
        if (stamp == timestamp) {
            CheckFresh(now, received_ns, timeout);
            return false;
        }
        timestamp = stamp;
        received_ns = now;
        return true;
    }
};

class Controller
{
public:
    Controller(const std::vector<double>& joint_k, const std::vector<double>& joint_z,
        const Cartesian& nominal_x, Limits limits)
    : joint_k_(joint_k)
    , joint_z_(joint_z.empty() ? std::vector<double>(7, 0.7) : joint_z)
    , nominal_x_(nominal_x)
    , limits_(limits)
    {
        if (joint_k_.size() != 7 || joint_z_.size() != 7) {
            throw std::invalid_argument("dynamic control requires seven joints");
        }
        limits_.Bound();
    }

    const Applied& applied() const { return applied_; }
    bool force() const { return applied_[1] == 1; }
    double revision() const { return applied_[0]; }

    // Only the wrench can vary between samples of a single revision.
    // Validate the whole packet before calling any blocking setter.
    template <class Robot, class CoordType, class Publish>
    bool Update(Robot& robot, const std::vector<double>& row, CoordType world,
        Publish&& publish)
    {
        using Mode = decltype(robot.mode());
        if (row.size() != kRequestSize
            || !std::all_of(row.begin(), row.end(), [](double x) { return std::isfinite(x); })
            || (row[1] != 0 && row[1] != 1)) {
            throw std::invalid_argument("invalid controller request");
        }
        const bool changing = row[0] != revision();
        if (row[0] < 1 || row[0] >= 0x1p53
            || (changing && row[0] != revision() + 1)
            || (!changing && !std::equal(row.begin(), row.begin() + kWrench, profile_.begin()))) {
            throw std::invalid_argument("out of sequence controller revision");
        }
        const bool want_force = row[1] == 1;
        Cartesian wrench{};
        std::copy_n(row.begin() + kWrench, 6, wrench.begin());
        for (std::size_t i = 0; i < 6; ++i) {
            const double axis = row[kAxes + i];
            // RDK 1.8 does not allow a contact cap with moment control.
            if ((axis != 0 && !(axis == 1 && want_force && i < 3))
                || ((changing || !axis) && wrench[i] != 0)
                || std::abs(wrench[i]) > limits_.contact[i]) {
                throw std::invalid_argument("invalid axis or wrench for controller revision");
            }
        }
        if (std::hypot(wrench[0], wrench[1], wrench[2]) > 10) {
            throw std::invalid_argument("force command exceeds 10 N");
        }
        if (changing) {
            if (want_force) {
                Cartesian k{}, z{};
                std::array<bool, 6> axes{};
                for (std::size_t i = 0; i < 6; ++i) {
                    k[i] = row[kK + i];
                    z[i] = row[kZ + i];
                    axes[i] = row[kAxes + i] == 1;
                    if (!(k[i] > 0 && k[i] <= (i < 3 ? 2000 : 200) && k[i] <= nominal_x_[i]
                            && z[i] >= 0.3 && z[i] <= 0.8)) {
                        throw std::invalid_argument("invalid Cartesian impedance");
                    }
                }
                if ((!axes[0] && !axes[1] && !axes[2]) || row[kK + 6] || row[kZ + 6]) {
                    throw std::invalid_argument("invalid force axes or Cartesian padding");
                }
                if (!force()) {
                    // SetPassiveForceControl is IDLE-only. Explicitly select
                    // active force control for the axis speed limits to apply.
                    robot.Stop();
                    robot.SetPassiveForceControl(false);
                    robot.SwitchMode(Mode::NRT_CARTESIAN_MOTION_FORCE);
                    robot.SetForceControlFrame(world);
                    robot.SetMaxContactWrench(limits_.contact);
                } else {
                    Unload(robot, publish);
                }
                robot.SetCartesianImpedance(k, z);
                const double v = limits_.linear_vel;
                robot.SetForceControlAxis(axes, {v, v, v});
                if (!force()) {
                    anchor_ = robot.states().tcp_pose;
                    CheckTravel(anchor_);
                }
                std::copy(row.begin(), row.end(), applied_.begin());
                std::copy(anchor_.begin(), anchor_.end(), applied_.begin() + kRequestSize);
            } else {
                std::vector<double> k(7), z(7);
                const bool default_z = std::all_of(row.begin() + kZ, row.begin() + kAxes,
                    [](double x) { return x == 0; });
                for (std::size_t i = 0; i < 7; ++i) {
                    const double scale = row[kK + i];
                    k[i] = joint_k_[i] * scale;
                    z[i] = default_z ? joint_z_[i] : row[kZ + i];
                    if (!(scale > 0 && scale <= 1 && z[i] >= 0.3 && z[i] <= 0.8)) {
                        throw std::invalid_argument("invalid dynamic joint impedance");
                    }
                }
                if (force()) {
                    Unload(robot, publish);
                    robot.SwitchMode(Mode::NRT_JOINT_IMPEDANCE);
                }
                robot.SetJointImpedance(k, z);
                applied_.fill(0);
                applied_[0] = row[0];
                std::copy(k.begin(), k.end(), applied_.begin() + kK);
                std::copy(z.begin(), z.end(), applied_.begin() + kZ);
            }
            std::copy_n(row.begin(), kWrench, profile_.begin());
        }
        std::copy(wrench.begin(), wrench.end(), applied_.begin() + kWrench);
        return changing;
    }

    void CheckTravel(const Pose& pose) const
    {
        const double displacement = std::hypot(pose[0] - anchor_[0], pose[1] - anchor_[1],
            pose[2] - anchor_[2]);
        double a = 0, b = 0, dot = 0;
        for (std::size_t i = 3; i < 7; ++i) {
            a += pose[i] * pose[i];
            b += anchor_[i] * anchor_[i];
            dot += pose[i] * anchor_[i];
        }
        // Opposite quaternion signs describe the same orientation.
        if (!(displacement <= 0.03 && std::abs(std::sqrt(a) - 1) <= 1e-3
                && std::abs(std::sqrt(b) - 1) <= 1e-3
                && std::abs(dot) / std::sqrt(a * b) >= std::cos(0.15 / 2))) {
            throw std::runtime_error("Cartesian force travel exceeded or invalid TCP pose");
        }
    }

    template <class Robot>
    void SendForce(Robot& robot, const Pose& pose) const
    {
        CheckTravel(pose);
        Cartesian wrench;
        std::copy_n(applied_.begin() + kWrench, 6, wrench.begin());
        Send(robot, wrench);
    }

private:
    // Record the release under the old revision before blocking on either
    // a gain change or a switch back to joint control.
    template <class Robot, class Publish>
    void Unload(Robot& robot, Publish& publish)
    {
        if (std::any_of(applied_.begin() + kWrench, applied_.begin() + kRequestSize,
                [](double v) { return v != 0; })) {
            Send(robot, {});
            std::fill_n(applied_.begin() + kWrench, 6, 0);
            publish(applied_);
        }
    }

    template <class Robot>
    void Send(Robot& robot, const Cartesian& wrench) const
    {
        robot.SendCartesianMotionForce(anchor_, wrench, {}, limits_.linear_vel,
            limits_.angular_vel, limits_.linear_acc, limits_.angular_acc);
    }

    std::vector<double> joint_k_, joint_z_;
    Cartesian nominal_x_;
    Limits limits_;
    Pose anchor_{};
    std::array<double, kWrench> profile_{};
    Applied applied_{};
};

} // namespace dynamic_control
