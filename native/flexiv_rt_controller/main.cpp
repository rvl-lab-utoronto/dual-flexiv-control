#include <flexiv/rdk/gripper.hpp>
#include <flexiv/rdk/model.hpp>
#include <flexiv/rdk/robot.hpp>
#include <flexiv/rdk/tool.hpp>

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "control_report.hpp"
#include "dynamic_control.hpp"
#include "model_queries.hpp"

namespace {

constexpr std::int64_t kRingMagic = 0x4446425252494e47LL & 0x7fffffffffffffffLL;
constexpr std::int64_t kRingVersion = 1;
constexpr std::size_t kHeaderLength = 8;
constexpr std::size_t kWriteCountIndex = 5;
constexpr std::int64_t kFloat64Code = 1;
constexpr int kStopCommand = 2;

std::atomic<bool> g_stop{false};

void SignalHandler(int)
{
    g_stop.store(true, std::memory_order_relaxed);
}

std::int64_t MonotonicNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

class Ring
{
public:
    explicit Ring(std::string name)
    : name_(std::move(name))
    {
        std::string posix_name = name_;
        if (posix_name.empty() || posix_name.front() != '/') {
            posix_name.insert(posix_name.begin(), '/');
        }
        fd_ = shm_open(posix_name.c_str(), O_RDWR, 0);
        if (fd_ < 0) {
            throw std::runtime_error("shm_open(" + posix_name + "): " + std::strerror(errno));
        }
        struct stat st {};
        if (fstat(fd_, &st) != 0) {
            throw std::runtime_error("fstat(" + posix_name + "): " + std::strerror(errno));
        }
        size_ = static_cast<std::size_t>(st.st_size);
        mapping_ = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (mapping_ == MAP_FAILED) {
            mapping_ = nullptr;
            throw std::runtime_error("mmap(" + posix_name + "): " + std::strerror(errno));
        }
        header_ = static_cast<std::int64_t*>(mapping_);
        if (header_[0] != kRingMagic || header_[1] != kRingVersion) {
            throw std::runtime_error(name_ + " is not a DFC ring v1");
        }
        capacity_ = static_cast<std::size_t>(header_[2]);
        dim_ = static_cast<std::size_t>(header_[3]);
        if (header_[4] != kFloat64Code) {
            throw std::runtime_error(name_ + " must have float64 payloads");
        }
        seq_ = header_ + kHeaderLength;
        timestamps_ = seq_ + capacity_;
        data_ = reinterpret_cast<double*>(timestamps_ + capacity_);
        const auto required = (kHeaderLength + 2 * capacity_) * sizeof(std::int64_t)
            + capacity_ * dim_ * sizeof(double);
        if (required > size_) {
            throw std::runtime_error(name_ + " has a truncated payload");
        }
    }

    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;

    ~Ring()
    {
        if (mapping_ != nullptr) {
            munmap(mapping_, size_);
        }
        if (fd_ >= 0) {
            close(fd_);
        }
    }

    std::size_t dim() const { return dim_; }
    std::size_t capacity() const { return capacity_; }

    std::int64_t write_count() const
    {
        return std::atomic_ref<std::int64_t>(header_[kWriteCountIndex])
            .load(std::memory_order_acquire);
    }

    bool ReadAt(std::int64_t index, std::vector<double>& out, std::int64_t* timestamp = nullptr) const
    {
        if (index < 0) {
            return false;
        }
        const auto slot = static_cast<std::size_t>(index) % capacity_;
        const auto first = std::atomic_ref<std::int64_t>(seq_[slot])
                               .load(std::memory_order_acquire);
        if (first != index) {
            return false;
        }
        out.resize(dim_);
        std::copy_n(data_ + slot * dim_, dim_, out.begin());
        const auto ts = timestamps_[slot];
        const auto second = std::atomic_ref<std::int64_t>(seq_[slot])
                                .load(std::memory_order_acquire);
        if (second != index) {
            return false;
        }
        if (timestamp != nullptr) {
            *timestamp = ts;
        }
        return true;
    }

    bool Latest(std::vector<double>& out, std::int64_t& timestamp) const
    {
        for (int retry = 0; retry < 4; ++retry) {
            const auto count = write_count();
            if (count <= 0) {
                return false;
            }
            if (ReadAt(count - 1, out, &timestamp)) {
                return true;
            }
        }
        return false;
    }

    void Append(const double* values, std::size_t count, std::int64_t timestamp)
    {
        if (count != dim_) {
            throw std::runtime_error(name_ + " write dimension mismatch");
        }
        auto write_count_ref = std::atomic_ref<std::int64_t>(header_[kWriteCountIndex]);
        const auto index = write_count_ref.load(std::memory_order_relaxed);
        const auto slot = static_cast<std::size_t>(index) % capacity_;
        auto seq_ref = std::atomic_ref<std::int64_t>(seq_[slot]);
        seq_ref.store(-1, std::memory_order_release);
        std::copy_n(values, count, data_ + slot * dim_);
        timestamps_[slot] = timestamp;
        seq_ref.store(index, std::memory_order_release);
        write_count_ref.store(index + 1, std::memory_order_release);
    }

    template <typename Container>
    void Append(const Container& values, std::int64_t timestamp)
    {
        Append(values.data(), values.size(), timestamp);
    }

private:
    std::string name_;
    int fd_{-1};
    std::size_t size_{0};
    void* mapping_{nullptr};
    std::int64_t* header_{nullptr};
    std::int64_t* seq_{nullptr};
    std::int64_t* timestamps_{nullptr};
    double* data_{nullptr};
    std::size_t capacity_{0};
    std::size_t dim_{0};
};

struct Args
{
    std::map<std::string, std::string> values;

    explicit Args(int argc, char** argv)
    {
        for (int i = 1; i < argc; ++i) {
            const std::string key(argv[i]);
            if (!key.starts_with("--")) {
                throw std::invalid_argument("unexpected positional argument: " + key);
            }
            if (i + 1 >= argc || std::string(argv[i + 1]).starts_with("--")) {
                values[key] = "1";
            } else {
                values[key] = argv[++i];
            }
        }
    }

    bool has(const std::string& key) const { return values.contains(key); }

    std::string get(const std::string& key) const
    {
        const auto it = values.find(key);
        if (it == values.end()) {
            throw std::invalid_argument("missing required argument " + key);
        }
        return it->second;
    }

    std::string get(const std::string& key, const std::string& fallback) const
    {
        const auto it = values.find(key);
        return it == values.end() ? fallback : it->second;
    }

    double number(const std::string& key, double fallback) const
    {
        const auto it = values.find(key);
        return it == values.end() ? fallback : std::stod(it->second);
    }

    std::vector<double> numbers(const std::string& key) const
    {
        const auto value = get(key);
        std::vector<double> result;
        std::stringstream stream(value);
        std::string token;
        while (std::getline(stream, token, ',')) {
            if (!token.empty()) {
                result.push_back(std::stod(token));
            }
        }
        return result;
    }

    bool boolean(const std::string& key, bool fallback = false) const
    {
        const auto it = values.find(key);
        if (it == values.end()) {
            return fallback;
        }
        return it->second == "1" || it->second == "true" || it->second == "yes";
    }
};

struct Telemetry
{
    Ring robot_timestamp;
    Ring q;
    Ring theta;
    Ring dq;
    Ring dtheta;
    Ring tau;
    Ring tau_des;
    Ring tau_dot;
    Ring tau_ext;
    Ring tau_interact;
    Ring temperature;
    Ring flange_pose;
    Ring ft_sensor_raw;
    Ring wrench_tcp;
    Ring wrench_world;
    Ring wrench_tcp_raw;
    Ring wrench_world_raw;
    Ring wrench;
    Ring eef;
    Ring eef_vel;
    Ring status;
    bool world_wrench;

    explicit Telemetry(const Args& args)
    : robot_timestamp(args.get("--robot-timestamp-shm"))
    , q(args.get("--q-shm"))
    , theta(args.get("--theta-shm"))
    , dq(args.get("--dq-shm"))
    , dtheta(args.get("--dtheta-shm"))
    , tau(args.get("--tau-shm"))
    , tau_des(args.get("--tau-des-shm"))
    , tau_dot(args.get("--tau-dot-shm"))
    , tau_ext(args.get("--tau-ext-shm"))
    , tau_interact(args.get("--tau-interact-shm"))
    , temperature(args.get("--temperature-shm"))
    , flange_pose(args.get("--flange-pose-shm"))
    , ft_sensor_raw(args.get("--ft-sensor-raw-shm"))
    , wrench_tcp(args.get("--wrench-tcp-shm"))
    , wrench_world(args.get("--wrench-world-shm"))
    , wrench_tcp_raw(args.get("--wrench-tcp-raw-shm"))
    , wrench_world_raw(args.get("--wrench-world-raw-shm"))
    , wrench(args.get("--wrench-shm"))
    , eef(args.get("--eef-shm"))
    , eef_vel(args.get("--eef-vel-shm"))
    , status(args.get("--status-shm"))
    , world_wrench(args.get("--wrench-frame", "local") == "world")
    {
    }

    void Publish(const flexiv::rdk::RobotStates& states, flexiv::rdk::Robot& robot,
        std::int64_t now_ns, bool publish_status)
    {
        const std::array<double, 2> controller_time{
            static_cast<double>(states.timestamp.first),
            static_cast<double>(states.timestamp.second),
        };
        robot_timestamp.Append(controller_time, now_ns);
        q.Append(states.q, now_ns);
        theta.Append(states.theta, now_ns);
        dq.Append(states.dq, now_ns);
        dtheta.Append(states.dtheta, now_ns);
        tau.Append(states.tau, now_ns);
        tau_des.Append(states.tau_des, now_ns);
        tau_dot.Append(states.tau_dot, now_ns);
        tau_ext.Append(states.tau_ext, now_ns);
        tau_interact.Append(states.tau_interact, now_ns);
        temperature.Append(states.temperature, now_ns);
        flange_pose.Append(states.flange_pose, now_ns);
        ft_sensor_raw.Append(states.ft_sensor_raw, now_ns);
        wrench_tcp.Append(states.ext_wrench_in_tcp, now_ns);
        wrench_world.Append(states.ext_wrench_in_world, now_ns);
        wrench_tcp_raw.Append(states.ext_wrench_in_tcp_raw, now_ns);
        wrench_world_raw.Append(states.ext_wrench_in_world_raw, now_ns);
        wrench.Append(world_wrench ? states.ext_wrench_in_world : states.ext_wrench_in_tcp, now_ns);
        eef.Append(states.tcp_pose, now_ns);
        eef_vel.Append(states.tcp_vel, now_ns);
        if (publish_status) {
            const std::array<double, 5> value{
                static_cast<double>(robot.operational_status()),
                robot.estop_released() ? 0.0 : 1.0,
                1.0,
                robot.operational() ? 1.0 : 0.0,
                static_cast<double>(robot.mode()),
            };
            status.Append(value, now_ns);
        }
    }
};

// Dedicated rings keep the existing joint setpoint protocol and its deadman
// intact. Each arm has a separate native owner, handshake and motion envelope.
struct ControllerChannels
{
    Ring requests;
    Ring applied;
    dynamic_control::Limits limits;

    ControllerChannels(const Args& args, std::size_t dof)
    : requests(args.get("--controller-shm"))
    , applied(args.get("--controller-applied-shm"))
    {
        if (dof != 7 || requests.dim() != dynamic_control::kRequestSize
            || applied.dim() != dynamic_control::Applied{}.size()) {
            throw std::invalid_argument("dynamic controller ring dimension mismatch");
        }
        if (args.has("--max-contact-wrench")) {
            const auto contact = args.numbers("--max-contact-wrench");
            if (contact.size() != limits.contact.size()) {
                throw std::invalid_argument("max contact wrench requires six values");
            }
            std::copy(contact.begin(), contact.end(), limits.contact.begin());
        }
        limits.linear_vel = args.number("--max-linear-vel", limits.linear_vel);
        limits.angular_vel = args.number("--max-angular-vel", limits.angular_vel);
        limits.linear_acc = args.number("--max-linear-acc", limits.linear_acc);
        limits.angular_acc = args.number("--max-angular-acc", limits.angular_acc);
        limits.Bound();
    }
};

std::vector<double> ResolveAndClipJointTarget(const std::vector<double>& desired_q,
    const std::vector<double>& reference_q, const std::vector<double>& q_min,
    const std::vector<double>& q_max);

class CommandEefPublisher
{
public:
    CommandEefPublisher(flexiv::rdk::Robot& robot, const Args& args, std::size_t dof)
    : dof_(dof)
    {
        const auto has_factr = args.has("--factr-shm");
        const auto has_output = args.has("--command-eef-shm");
        if (has_factr != has_output) {
            throw std::invalid_argument(
                "--factr-shm and --command-eef-shm must be provided together");
        }
        if (!has_factr) {
            return;
        }
        factr_ = std::make_unique<Ring>(args.get("--factr-shm"));
        output_ = std::make_unique<Ring>(args.get("--command-eef-shm"));
        if (factr_->dim() < dof_) {
            throw std::runtime_error("FACTR command ring is narrower than robot DoF");
        }
        if (output_->dim() != flexiv::rdk::kPoseSize) {
            throw std::runtime_error("commanded EEF ring must have pose dimension 7");
        }
        model_ = std::make_unique<flexiv::rdk::Model>(robot);
        const auto info = robot.info();
        q_min_ = info.q_min;
        q_max_ = info.q_max;
        reference_q_ = robot.states().q;
        const auto links = model_->link_names();
        link_ = std::find(links.begin(), links.end(), "tool") != links.end()
            ? "tool"
            : "flange";
        zero_velocity_.assign(dof_, 0.0);
        std::cout << "commanded EEF FK uses RDK link '" << link_ << "'\n";
    }

    void PublishLatest()
    {
        if (!model_) {
            return;
        }
        const auto write_count = factr_->write_count();
        if (write_count <= 0 || write_count == last_write_count_) {
            return;
        }
        std::vector<double> command;
        std::int64_t timestamp = 0;
        if (!factr_->Latest(command, timestamp)) {
            return;
        }
        if (command.size() < dof_) {
            throw std::runtime_error("FACTR command sample is narrower than robot DoF");
        }
        command.resize(dof_); // trailing calibrated gripper value is not part of FK
        if (!std::all_of(command.begin(), command.end(),
                [](double value) { return std::isfinite(value); })) {
            throw std::runtime_error("FACTR command sample contains a non-finite joint");
        }
        command = ResolveAndClipJointTarget(
            command, reference_q_, q_min_, q_max_);
        reference_q_ = command;
        model_->Update(command, zero_velocity_);
        const auto transform = model_->T(link_);
        const Eigen::Quaterniond quaternion(transform.rotation());
        const std::array<double, flexiv::rdk::kPoseSize> pose{
            transform.translation().x(),
            transform.translation().y(),
            transform.translation().z(),
            quaternion.w(),
            quaternion.x(),
            quaternion.y(),
            quaternion.z(),
        };
        output_->Append(pose, timestamp);
        last_write_count_ = write_count;
    }

private:
    std::size_t dof_;
    std::unique_ptr<Ring> factr_;
    std::unique_ptr<Ring> output_;
    std::unique_ptr<flexiv::rdk::Model> model_;
    std::vector<double> zero_velocity_;
    std::vector<double> q_min_;
    std::vector<double> q_max_;
    std::vector<double> reference_q_;
    std::string link_;
    std::int64_t last_write_count_{-1};
};

class GripperWorker
{
public:
    GripperWorker(flexiv::rdk::Robot& robot, const Args& args)
    {
        if (!args.has("--gripper-shm") || args.get("--gripper-name", "").empty()) {
            return;
        }
        ring_ = std::make_unique<Ring>(args.get("--gripper-shm"));
        if (args.has("--gripper-state-shm")) {
            state_ring_ = std::make_unique<Ring>(args.get("--gripper-state-shm"));
        }
        gripper_ = std::make_unique<flexiv::rdk::Gripper>(robot);
        gripper_->Enable(args.get("--gripper-name"));
        if (args.boolean("--gripper-init", false)) {
            gripper_->Init();
        }
        const auto params = gripper_->params();
        open_width_ = args.has("--gripper-open-width")
            ? args.number("--gripper-open-width", params.max_width)
            : params.max_width;
        closed_width_ = args.has("--gripper-closed-width")
            ? args.number("--gripper-closed-width", params.min_width)
            : params.min_width;
        velocity_ = std::clamp(args.number("--gripper-velocity", 0.1), params.min_vel, params.max_vel);
        force_ = std::clamp(args.number("--gripper-force", 20.0), params.min_force, params.max_force);
        deadband_ = args.number("--gripper-deadband", 0.02);
        const auto rate = std::max(0.001, args.number("--gripper-rate", 15.0));
        min_period_ns_ = static_cast<std::int64_t>(1e9 / rate);
        const auto state_rate = std::max(
            0.001, args.number("--gripper-state-rate", 20.0));
        state_period_ns_ = static_cast<std::int64_t>(1e9 / state_rate);
        thread_ = std::thread([this] { Run(); });
    }

    GripperWorker(const GripperWorker&) = delete;
    GripperWorker& operator=(const GripperWorker&) = delete;

    ~GripperWorker() { Stop(); }

    void Stop()
    {
        local_stop_.store(true, std::memory_order_relaxed);
        if (thread_.joinable()) {
            thread_.join();
        }
        if (gripper_) {
            try {
                gripper_->Stop();
            } catch (...) {
            }
        }
    }

private:
    void Run()
    {
        while (!g_stop.load(std::memory_order_relaxed)
            && !local_stop_.load(std::memory_order_relaxed)) {
            std::vector<double> sample;
            std::int64_t sample_time = 0;
            const auto now = MonotonicNs();
            if (ring_->Latest(sample, sample_time) && !sample.empty()
                && now - last_send_ns_ >= min_period_ns_) {
                const auto value = std::clamp(sample[0], 0.0, 1.0);
                if (!last_value_ || std::abs(value - *last_value_) >= deadband_) {
                    const auto width = open_width_ + value * (closed_width_ - open_width_);
                    try {
                        gripper_->Move(width, velocity_, force_);
                        last_value_ = value;
                        last_send_ns_ = now;
                    } catch (const std::exception& error) {
                        std::cerr << "gripper disabled: " << error.what() << '\n';
                        return;
                    }
                }
            }
            if (state_ring_ && now - last_state_ns_ >= state_period_ns_) {
                try {
                    const auto state = gripper_->states();
                    const std::array<double, 3> value{
                        state.width,
                        state.force,
                        state.is_moving ? 1.0 : 0.0,
                    };
                    state_ring_->Append(value, now);
                    last_state_ns_ = now;
                } catch (const std::exception& error) {
                    std::cerr << "gripper state unavailable: " << error.what() << '\n';
                    last_state_ns_ = now;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    std::unique_ptr<Ring> ring_;
    std::unique_ptr<Ring> state_ring_;
    std::unique_ptr<flexiv::rdk::Gripper> gripper_;
    std::thread thread_;
    std::atomic<bool> local_stop_{false};
    double open_width_{0};
    double closed_width_{0};
    double velocity_{0};
    double force_{0};
    double deadband_{0};
    std::int64_t min_period_ns_{0};
    std::int64_t state_period_ns_{0};
    std::int64_t last_send_ns_{0};
    std::int64_t last_state_ns_{0};
    std::optional<double> last_value_;
};

class RobotStopGuard
{
public:
    explicit RobotStopGuard(flexiv::rdk::Robot& robot)
    : robot_(robot)
    {
    }

    ~RobotStopGuard()
    {
        if (armed_) {
            try {
                robot_.Stop();
            } catch (...) {
            }
        }
    }

    void Disarm() { armed_ = false; }

private:
    flexiv::rdk::Robot& robot_;
    bool armed_{true};
};

template <typename Container>
std::string ValuesString(const Container& values)
{
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << values[i];
    }
    out << ']';
    return out.str();
}

void EnsureConfiguredTool(flexiv::rdk::Robot& robot, const Args& args)
{
    const auto requested = args.get("--tool-name", "");
    if (requested.empty()) {
        return;
    }

    flexiv::rdk::Tool tool(robot);
    if (robot.mode() != flexiv::rdk::Mode::IDLE) {
        std::cout << "entering IDLE before tool verification\n";
        robot.SwitchMode(flexiv::rdk::Mode::IDLE);
    }
    const auto previous = tool.name();
    auto active = previous;
    if (previous != requested) {
        if (!tool.exist(requested)) {
            throw std::runtime_error("configured tool '" + requested
                + "' does not exist; available tools: " + ValuesString(tool.list()));
        }
        std::cout << "switching active tool '" << previous << "' -> '" << requested << "'\n";
        tool.Switch(requested);
        active = tool.name();
    }
    if (active != requested) {
        throw std::runtime_error("tool verification failed: requested '" + requested
            + "', robot reports '" + active + "'");
    }

    const auto params = tool.params();
    const auto finite = [](const auto& values) {
        return std::all_of(values.begin(), values.end(),
            [](double value) { return std::isfinite(value); });
    };
    if (!std::isfinite(params.mass) || params.mass < 0.0 || !finite(params.CoM)
        || !finite(params.inertia) || !finite(params.tcp_location)) {
        throw std::runtime_error(
            "active tool '" + requested + "' has invalid payload/TCP parameters");
    }
    std::cout << "active tool '" << active << "' verified ("
              << (previous == requested ? "unchanged" : "switched")
              << "; mass=" << params.mass << " kg, CoM=" << ValuesString(params.CoM)
              << ", inertia=" << ValuesString(params.inertia)
              << ", TCP=" << ValuesString(params.tcp_location) << ")\n";
}

bool StopCommandPending(Ring& commands, std::int64_t& cursor)
{
    const auto count = commands.write_count();
    if (count - cursor > static_cast<std::int64_t>(commands.capacity())) {
        cursor = count - static_cast<std::int64_t>(commands.capacity());
    }
    std::vector<double> row;
    while (cursor < count) {
        if (!commands.ReadAt(cursor, row)) {
            return false; // torn read: retry this reliable command next tick
        }
        ++cursor;
        if (!row.empty() && static_cast<int>(std::llround(row[0])) == kStopCommand) {
            return true;
        }
    }
    return false;
}

bool ReachedTarget(flexiv::rdk::Robot& robot)
{
    const auto states = robot.primitive_states();
    const auto it = states.find("reachedTarget");
    return it != states.end() && std::holds_alternative<int>(it->second)
        && std::get<int>(it->second) == 1;
}

std::vector<double> ResolveAndClipJointTarget(const std::vector<double>& desired_q,
    const std::vector<double>& reference_q, const std::vector<double>& q_min,
    const std::vector<double>& q_max)
{
    if (desired_q.size() != reference_q.size() || desired_q.size() != q_min.size()
        || desired_q.size() != q_max.size()) {
        throw std::invalid_argument("joint target, reference, and limit sizes must match");
    }
    std::vector<double> resolved(desired_q.size());
    constexpr double two_pi = 2.0 * M_PI;
    for (std::size_t i = 0; i < desired_q.size(); ++i) {
        if (!std::isfinite(desired_q[i]) || !std::isfinite(reference_q[i])
            || !std::isfinite(q_min[i]) || !std::isfinite(q_max[i])) {
            throw std::invalid_argument("joint target, reference, and limits must be finite");
        }
        if (q_min[i] > q_max[i]) {
            throw std::invalid_argument("joint lower limit exceeds upper limit");
        }
        auto canonical = std::fmod(desired_q[i] + M_PI, two_pi);
        if (canonical < 0.0) {
            canonical += two_pi;
        }
        canonical -= M_PI;
        // Preserve the sign of an exact positive half turn; modulo otherwise maps
        // both +pi and -pi to -pi and makes the fallback direction arbitrary.
        if (std::abs(canonical + M_PI) <= 8.0 * std::numeric_limits<double>::epsilon()
            && desired_q[i] > 0.0) {
            canonical = M_PI;
        }
        const auto turn_delta = (reference_q[i] - canonical) / two_pi;
        // Pick the strictly nearer branch, keeping the canonical branch on an exact tie.
        const auto turns = std::copysign(std::ceil(std::abs(turn_delta) - 0.5), turn_delta);
        // Preserve continuity before enforcing limits. Searching for a different
        // equivalent branch just because it lies inside the limits can turn a
        // small outward motion at +q_max into a nearly 2*pi jump toward -q_max.
        const auto nearest_branch = canonical + turns * two_pi;
        resolved[i] = std::clamp(nearest_branch, q_min[i], q_max[i]);
    }
    return resolved;
}

int ValidateJointClipping()
{
    const std::vector<double> q_min{-3.0543};
    const std::vector<double> q_max{3.0543};
    const auto positive_limit = ResolveAndClipJointTarget(
        {-3.08636934522591}, {2.9137985706329346}, q_min, q_max);
    const auto negative_limit = ResolveAndClipJointTarget(
        {3.08636934522591}, {-2.9137985706329346}, q_min, q_max);
    const auto direct_clip = ResolveAndClipJointTarget({4.0}, {0.0}, q_min, q_max);
    const auto half_turn = ResolveAndClipJointTarget({M_PI}, {0.0}, q_min, q_max);
    const auto clipped_nearest = ResolveAndClipJointTarget(
        {2.63062143}, {-2.967263}, {-2.9673}, {2.9673});
    // Episode 18 (2026-09-01): J7 crossed the value where its negative equivalent
    // first entered the limits. It must remain saturated at +q_max, not jump by
    // almost 2*pi to the negative branch.
    const auto positive_limit_crossing = ResolveAndClipJointTarget(
        {3.3195345401763916}, {2.965831995010376},
        {-2.9670567512512207}, {2.9670567512512207});
    const auto incident = ResolveAndClipJointTarget(
        {-18.984375 * M_PI / 180.0, 316.044921875 * M_PI / 180.0,
            364.130859375 * M_PI / 180.0, 31.162109375 * M_PI / 180.0,
            5.2734375 * M_PI / 180.0, 401.30859375 * M_PI / 180.0,
            440.33203125 * M_PI / 180.0},
        {-18.984375 * M_PI / 180.0, -43.955078125 * M_PI / 180.0,
            4.130859375 * M_PI / 180.0, 31.162109375 * M_PI / 180.0,
            5.2734375 * M_PI / 180.0, 41.30859375 * M_PI / 180.0,
            80.33203125 * M_PI / 180.0},
        {-2.8798, -2.3562, -3.0543, -1.9548, -3.0543, -1.4835, -3.0543},
        {2.8798, 2.3562, 3.0543, 2.7751, 3.0543, 4.6251, 3.0543});
    const std::vector<double> incident_expected{
        -18.984375 * M_PI / 180.0, -43.955078125 * M_PI / 180.0,
        4.130859375 * M_PI / 180.0, 31.162109375 * M_PI / 180.0,
        5.2734375 * M_PI / 180.0, 41.30859375 * M_PI / 180.0,
        80.33203125 * M_PI / 180.0};
    auto incident_error = 0.0;
    for (std::size_t i = 0; i < incident.size(); ++i) {
        incident_error = std::max(
            incident_error, std::abs(incident[i] - incident_expected[i]));
    }
    if (std::abs(positive_limit[0] - q_max[0]) > 1e-12
        || std::abs(negative_limit[0] - q_min[0]) > 1e-12
        || std::abs(direct_clip[0] - (4.0 - 2.0 * M_PI)) > 1e-12
        || std::abs(half_turn[0] - q_max[0]) > 1e-12
        || std::abs(clipped_nearest[0] - (-2.9673)) > 1e-12
        || std::abs(positive_limit_crossing[0] - 2.9670567512512207) > 1e-12
        || incident_error > 1e-12) {
        throw std::runtime_error("joint clipping self-test selected the wrong branch");
    }
    std::cout << "ok joint clipping\n";
    return 0;
}

int ValidateRing(const Args& args)
{
    Ring ring(args.get("--validate-ring"));
    const auto expected = static_cast<std::size_t>(std::stoul(args.get("--expected-dim")));
    if (ring.dim() != expected) {
        throw std::runtime_error("ring dimension does not match --expected-dim");
    }
    std::vector<double> latest;
    std::int64_t timestamp = 0;
    if (!ring.Latest(latest, timestamp)) {
        throw std::runtime_error("ring has no readable sample");
    }
    if (args.boolean("--roundtrip", false)) {
        ring.Append(latest, timestamp + 1);
    }
    std::cout << "ok dim=" << ring.dim() << " count=" << ring.write_count()
              << " timestamp=" << timestamp << '\n';
    return 0;
}

int Run(const Args& args)
{
    Ring setpoints(args.get("--setpoint-shm"));
    Ring commands(args.get("--command-shm"));
    Telemetry telemetry(args);
    const auto dof = static_cast<std::size_t>(std::stoul(args.get("--dof", "7")));
    if (setpoints.dim() < dof) {
        throw std::runtime_error("setpoint ring is narrower than robot DoF");
    }
    std::optional<ControllerChannels> channels;
    if (args.has("--controller-shm") || args.has("--controller-applied-shm")) {
        channels.emplace(args, dof);
    }
    std::unique_ptr<Ring> command_q;
    if (args.has("--command-q-shm")) {
        command_q = std::make_unique<Ring>(args.get("--command-q-shm"));
        if (command_q->dim() != dof) {
            throw std::runtime_error("commanded-joint ring dimension does not match robot DoF");
        }
    }

    flexiv::rdk::Robot robot(args.get("--serial"), {}, args.boolean("--verbose", false));
    // Stop the robot before joining any model work, then release the connection.
    std::jthread model_worker;
    std::unique_ptr<GripperWorker> gripper;
    RobotStopGuard stop_guard(robot);
    const auto robot_info = robot.info();
    if (robot_info.DoF != dof) {
        throw std::runtime_error("configured DoF does not match connected robot");
    }
    if (robot_info.q_min.size() != dof || robot_info.q_max.size() != dof) {
        throw std::runtime_error("connected robot reported invalid joint-limit dimensions");
    }
    if (robot.fault() && !robot.ClearFault()) {
        throw std::runtime_error("failed to clear robot fault");
    }
    robot.Enable();
    const auto connect_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!robot.operational()) {
        if (g_stop.load(std::memory_order_relaxed)) {
            return 0;
        }
        if (std::chrono::steady_clock::now() > connect_deadline) {
            throw std::runtime_error("robot did not become operational within 30 seconds");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Deterministic payload/TCP selection happens once, while stationary in
    // IDLE, before reading the first target or issuing any motion command.
    EnsureConfiguredTool(robot, args);
    if (args.has("--model-fd") && dof == model_queries::kDof) {
        try {
            const int fd = std::stoi(args.get("--model-fd"));
            model_worker = std::jthread([fd, &robot](std::stop_token stop) {
                try {
                    model_queries::Serve(stop, fd, [&robot] {
                        return std::make_unique<flexiv::rdk::Model>(robot);
                    });
                } catch (...) {
                    // This optional service must never terminate the control process.
                }
                ::close(fd);
            });
        } catch (const std::exception& e) {
            std::cerr << "Flexiv model service unavailable: " << e.what() << '\n';
        }
    }
    CommandEefPublisher command_eef(robot, args, dof);

    std::vector<double> setpoint;
    std::int64_t setpoint_time = 0;
    if (!setpoints.Latest(setpoint, setpoint_time)) {
        throw std::runtime_error("no initial setpoint");
    }
    setpoint.resize(dof);
    auto measured = robot.states();
    setpoint = ResolveAndClipJointTarget(
        setpoint, measured.q, robot_info.q_min, robot_info.q_max);
    if (args.boolean("--bootstrap-safety-check", true)) {
        double worst = 0;
        for (std::size_t i = 0; i < dof; ++i) {
            worst = std::max(worst, std::abs(setpoint[i] - measured.q.at(i)));
        }
        const auto tolerance = args.number("--tolerance", 0.5);
        if (worst > tolerance) {
            throw std::runtime_error("initial joint error exceeds safety tolerance");
        }
    }

    const auto control_rate = args.number("--control-rate", 200.0);
    if (control_rate <= 0.0) {
        throw std::invalid_argument("control rate must be positive");
    }
    const auto loop_period =
        std::chrono::nanoseconds(static_cast<std::int64_t>(1e9 / control_rate));

    robot.SwitchMode(flexiv::rdk::Mode::NRT_PRIMITIVE_EXECUTION);
    std::array<double, flexiv::rdk::kSerialJointDoF> target_deg {};
    for (std::size_t i = 0; i < std::min(dof, target_deg.size()); ++i) {
        target_deg[i] = setpoint[i] * 180.0 / M_PI;
    }
    robot.ExecutePrimitive("MoveJ", {{"target", flexiv::rdk::JPos(target_deg)}}, true);
    std::int64_t command_cursor = 0;
    auto next_bootstrap_tick = std::chrono::steady_clock::now();
    while (!ReachedTarget(robot)) {
        next_bootstrap_tick += loop_period;
        const auto now = MonotonicNs();
        telemetry.Publish(robot.states(), robot, now, true);
        if (g_stop.load(std::memory_order_relaxed)
            || StopCommandPending(commands, command_cursor)) {
            robot.Stop();
            stop_guard.Disarm();
            return 0;
        }
        std::this_thread::sleep_until(next_bootstrap_tick);
        if (std::chrono::steady_clock::now() - next_bootstrap_tick
            > std::chrono::milliseconds(10)) {
            next_bootstrap_tick = std::chrono::steady_clock::now();
        }
    }

    try {
        gripper = std::make_unique<GripperWorker>(robot, args);
    } catch (const std::exception& error) {
        std::cerr << "gripper disabled: " << error.what() << '\n';
    }

    const auto control_mode = args.get("--control-mode", "NRT_JOINT_IMPEDANCE");
    if (control_mode != "NRT_JOINT_IMPEDANCE") {
        throw std::invalid_argument(
            "joint controller requires NRT_JOINT_IMPEDANCE, got " + control_mode);
    }
    robot.SwitchMode(flexiv::rdk::Mode::NRT_JOINT_IMPEDANCE);
    const auto stiffness_scale = args.number("--joint-stiffness-scale", 1.0);
    if (stiffness_scale <= 0.0 || stiffness_scale > 1.0) {
        throw std::invalid_argument("joint stiffness scale must be in (0, 1]");
    }
    std::vector<double> stiffness;
    if (args.has("--joint-k-fraction")) {
        const auto fraction = args.number("--joint-k-fraction", 1.0);
        if (fraction < 0.0 || fraction > 1.0) {
            throw std::invalid_argument("joint stiffness fraction must be in [0, 1]");
        }
        stiffness.reserve(dof);
        for (const auto nominal : robot_info.K_q_nom) {
            stiffness.push_back(stiffness_scale * fraction * nominal);
        }
    } else {
        stiffness = args.numbers("--joint-k");
        for (auto& value : stiffness) {
            value *= stiffness_scale;
        }
    }
    const auto damping = args.numbers("--joint-z");
    if (stiffness.size() != dof || (!damping.empty() && damping.size() != dof)) {
        throw std::invalid_argument("joint impedance vectors do not match robot DoF");
    }
    robot.SetJointImpedance(stiffness, damping);
    std::optional<dynamic_control::Controller> controller;
    if (channels) {
        controller.emplace(stiffness, damping, robot_info.K_x_nom, channels->limits);
    }
    // Deliberately publish nothing until MoveJ has reached the configured home
    // target. Collection treats the first commanded-EEF sample as proof that the
    // follower bootstrap completed before evaluating leader/home alignment.
    command_eef.PublishLatest();
    if (command_q) {
        command_q->Append(setpoint, MonotonicNs());
    }
    std::vector<double> desired_q = setpoint;
    std::vector<double> target_q = setpoint;
    std::vector<double> target_dq(dof, 0.0);
    const auto soft_deadman_ns = static_cast<std::int64_t>(args.number("--deadman-ms", 100.0) * 1e6);
    const auto hard_deadman_ns = static_cast<std::int64_t>(args.number("--deadman-hard-ms", 500.0) * 1e6);
    const auto safety_check = args.boolean("--safety-check", true);
    const auto tolerance = args.number("--tolerance", 0.5);
    const auto max_joint_vel = args.number("--max-joint-vel", 2.0);
    const auto max_joint_acc = args.number("--max-joint-acc", 3.0);
    if (max_joint_vel <= 0.0 || max_joint_acc <= 0.0) {
        throw std::invalid_argument("joint velocity/acceleration limits must be positive");
    }
    if (args.has("--control-report")) {
        WriteControlReport(args.get("--control-report"), MonotonicNs(), robot_info.K_q_nom,
            stiffness, damping, max_joint_vel, max_joint_acc);
    }
    const std::vector<double> max_joint_velocities(dof, max_joint_vel);
    const std::vector<double> max_joint_accelerations(dof, max_joint_acc);
    auto next_tick = std::chrono::steady_clock::now();
    std::uint64_t loop_count = 0;
    auto last_setpoint_time = setpoint_time;
    dynamic_control::StateClock state_clock;
    constexpr std::int64_t state_timeout_ns = 200'000'000; // Stream measured-q deadline.
    while (!g_stop.load(std::memory_order_relaxed)) {
        next_tick += loop_period;
        const auto now = MonotonicNs();
        const bool dynamic = channels && channels->requests.write_count() > 0;
        auto states = robot.states();
        if (!dynamic || state_clock.Observe(states.timestamp, now, state_timeout_ns)) {
            telemetry.Publish(states, robot, now, loop_count % 100 == 0);
        }
        command_eef.PublishLatest();
        if (robot.fault() || StopCommandPending(commands, command_cursor)) {
            break;
        }

        std::vector<double> newest;
        std::int64_t newest_time = 0;
        if (setpoints.Latest(newest, newest_time)) {
            last_setpoint_time = newest_time;
        }
        const auto age = now - last_setpoint_time;
        if (age > hard_deadman_ns) {
            std::cerr << "hard deadman: setpoint stale for " << age / 1e6 << " ms\n";
            break;
        }
        bool returning_to_joint = false;
        auto publish = [&](const dynamic_control::Applied& row) {
            channels->applied.Append(row, MonotonicNs());
        };
        if (dynamic) {
            std::vector<double> request;
            std::int64_t request_time = 0;
            if (!channels->requests.Latest(request, request_time)) {
                throw std::runtime_error("cannot read dynamic controller request");
            }
            dynamic_control::CheckFresh(MonotonicNs(), request_time, soft_deadman_ns);
            dynamic_control::CheckFresh(MonotonicNs(), last_setpoint_time, soft_deadman_ns);
            const bool was_force = controller->force();
            auto update = [&] {
                controller->Update(robot, request, flexiv::rdk::CoordType::WORLD, publish);
            };
            if (request[0] == controller->revision()) {
                update();
            } else {
                if (was_force) {
                    controller->CheckTravel(states.tcp_pose);
                }
                auto refresh = [&](bool status) {
                    states = robot.states();
                    const auto stamp = MonotonicNs();
                    if (state_clock.Observe(states.timestamp, stamp, state_timeout_ns)) {
                        telemetry.Publish(states, robot, stamp, status);
                    }
                };
                dynamic_control::WithTelemetry(loop_period, update, [&] { refresh(false); });
                // SDK gain setters and SwitchMode block. A pending stop or
                // stale input must take precedence over a new motion command.
                if (g_stop.load(std::memory_order_relaxed) || robot.fault()
                    || StopCommandPending(commands, command_cursor)) {
                    break;
                }
                std::vector<double> confirmed;
                if (!channels->requests.Latest(confirmed, request_time) || confirmed != request
                    || !setpoints.Latest(newest, last_setpoint_time)) {
                    throw std::runtime_error("controller changed before acknowledgement");
                }
                dynamic_control::CheckFresh(MonotonicNs(), request_time, soft_deadman_ns);
                dynamic_control::CheckFresh(MonotonicNs(), last_setpoint_time, soft_deadman_ns);
                refresh(true);
                returning_to_joint = was_force && !controller->force();
            }
        }
        const bool force = dynamic && controller->force();
        if (force) {
            controller->SendForce(robot, states.tcp_pose);
        } else {
            if (returning_to_joint) {
                // Never reuse a joint waypoint that predates Cartesian contact.
                desired_q = ResolveAndClipJointTarget(
                    states.q, states.q, robot_info.q_min, robot_info.q_max);
            } else if (age <= soft_deadman_ns && newest.size() >= dof) {
                newest.resize(dof);
                desired_q = ResolveAndClipJointTarget(
                    newest, target_q, robot_info.q_min, robot_info.q_max);
            }
            // RDK's NRT motion generator enforces velocity and acceleration.
            target_q = desired_q;
            if (safety_check) {
                double worst = 0;
                for (std::size_t i = 0; i < dof; ++i) {
                    worst = std::max(worst, std::abs(target_q[i] - states.q.at(i)));
                }
                if (worst > tolerance) {
                    std::cerr << "safety halt: joint error " << worst << " rad\n";
                    break;
                }
            }
            robot.SendJointPosition(target_q, target_dq,
                max_joint_velocities, max_joint_accelerations);
        }
        // Join the accepted joint target and its applied gains by timestamp.
        const auto sent = dynamic ? MonotonicNs() : now;
        if (!force && command_q) {
            command_q->Append(target_q, sent);
        }
        if (dynamic) {
            channels->applied.Append(controller->applied(), sent);
        }
        ++loop_count;
        std::this_thread::sleep_until(next_tick);
        if (std::chrono::steady_clock::now() - next_tick > std::chrono::milliseconds(10)) {
            next_tick = std::chrono::steady_clock::now();
        }
    }

    if (controller && controller->force()) {
        // Do not wait for a gripper worker while force is applied.
        robot.Stop();
        stop_guard.Disarm();
        return 0;
    }
    if (gripper) {
        gripper->Stop();
    }
    robot.Stop();
    stop_guard.Disarm();
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    std::signal(SIGINT, SignalHandler);
    std::signal(SIGTERM, SignalHandler);
    try {
        const Args args(argc, argv);
        if (args.has("--controller-protocol")) {
            std::cout << "dfc-dynamic-controller-v1\n";
            return 0;
        }
        if (args.has("--validate-joint-clipping")) {
            return ValidateJointClipping();
        }
        if (args.has("--validate-ring")) {
            return ValidateRing(args);
        }
        return Run(args);
    } catch (const std::exception& error) {
        std::cerr << "dfc-flexiv-rt-controller: " << error.what() << '\n';
        return 1;
    }
}
