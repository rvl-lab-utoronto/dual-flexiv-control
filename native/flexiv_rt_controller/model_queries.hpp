#pragma once

// One private, inherited SOCK_SEQPACKET channel to the arm process. Only the
// local kinematics and dynamics calls are supported here. No robot commands,
// file operations, model reloads, or blocking controller-side IK requests.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <sys/socket.h>
#include <vector>

namespace model_queries {

constexpr int kDof = 7;

template <typename Matrix>
void Append(std::ostream& out, const Matrix& m, int rows, int cols)
{
    if (m.rows() != rows || m.cols() != cols || !m.allFinite()) {
        throw std::runtime_error("invalid RDK model result");
    }
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            out << ' ' << m(r, c);
        }
    }
}

template <typename Model>
std::string Evaluate(Model& model, std::istringstream& in)
{
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<double>::max_digits10) << "OK";
    std::string op, link;
    in >> op;
    if (op == "link_names" && !(in >> link)) {
        for (const auto& name : model.link_names()) {
            out << ' ' << name;
        }
        return out.str();
    }
    if (op != "evaluate" || !(in >> link) || link.size() > 64) {
        throw std::invalid_argument("invalid model request");
    }
    std::vector<double> q(kDof), dq(kDof);
    for (auto* values : {&q, &dq}) {
        for (auto& x : *values) {
            if (!(in >> x) || !std::isfinite(x)) {
                throw std::invalid_argument("invalid joint vector");
            }
        }
    }
    const auto links = model.link_names();
    std::vector<std::string> fields;
    for (std::string field; in >> field;) {
        if (field == "J" || field == "dJ" || field == "T") {
            if (std::find(links.begin(), links.end(), link) == links.end()) {
                throw std::invalid_argument("unknown Flexiv model link");
            }
        } else if (field != "M" && field != "C" && field != "c" && field != "g") {
            throw std::invalid_argument("unknown Flexiv model field");
        }
        if (std::find(fields.begin(), fields.end(), field) != fields.end()) {
            throw std::invalid_argument("duplicate Flexiv model field");
        }
        fields.push_back(field);
    }
    if (fields.empty()) {
        throw std::invalid_argument("no Flexiv model fields requested");
    }
    model.Update(q, dq);
    for (const auto& field : fields) {
        if (field == "M") {
            Append(out, model.M(), kDof, kDof);
        } else if (field == "C") {
            Append(out, model.C(), kDof, kDof);
        } else if (field == "c") {
            Append(out, model.c(), kDof, 1);
        } else if (field == "g") {
            Append(out, model.g(), kDof, 1);
        } else if (field == "J") {
            Append(out, model.J(link), 6, kDof);
        } else if (field == "dJ") {
            Append(out, model.dJ(link), 6, kDof);
        } else if (field == "T") {
            Append(out, model.T(link).matrix(), 4, 4);
        }
    }
    return out.str();
}

// The model belongs to this thread and is never shared with the control loop.
// Echo the request number so a late answer can be discarded by NativeModels.
template <typename Factory>
void Serve(std::stop_token stop, int fd, Factory create)
{
    decltype(create()) model;
    std::string unavailable;
    std::array<char, 1024> buffer;
    while (!stop.stop_requested()) {
        pollfd channel{fd, POLLIN, 0};
        const int ready = ::poll(&channel, 1, 25);
        if (!ready || (ready < 0 && errno == EINTR)) {
            continue;
        }
        if (ready < 0 || !(channel.revents & POLLIN)) {
            return;
        }
        const auto n = ::recv(fd, buffer.data(), buffer.size(), MSG_DONTWAIT | MSG_TRUNC);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
            continue;
        }
        if (n <= 0) {
            return;
        }
        if (static_cast<std::size_t>(n) > buffer.size()) {
            continue;
        }
        std::istringstream in(std::string(buffer.data(), n));
        std::uint64_t seq;
        if (!(in >> seq)) {
            continue;
        }
        std::string result;
        try {
            if (!model && unavailable.empty()) {
                try {
                    model = create();
                } catch (const std::exception& e) {
                    unavailable = std::string("Flexiv model unavailable: ") + e.what();
                }
            }
            result = model ? Evaluate(*model, in) : "ERROR " + unavailable;
        } catch (const std::exception& e) {
            result = std::string("ERROR ") + e.what();
        }
        const auto response = std::to_string(seq) + ' ' + result;
        if (::send(fd, response.data(), response.size(), MSG_NOSIGNAL | MSG_DONTWAIT) < 0
            && errno != EAGAIN && errno != EINTR) {
            return;
        }
    }
}

} // namespace model_queries
