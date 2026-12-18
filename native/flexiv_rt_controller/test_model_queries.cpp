// Hardware-free peer for tests/test_flexiv_models.py. Exercise the real socket
// server with deterministic, non-symmetric matrices to catch layout errors.
#include "model_queries.hpp"
#include <Eigen/Geometry>
#include <memory>

struct Model
{
    Eigen::VectorXd q, dq;

    std::vector<std::string> link_names() const { return {"flange", "tool"}; }

    void Update(const std::vector<double>& positions, const std::vector<double>& velocities)
    {
        q = Eigen::Map<const Eigen::VectorXd>(positions.data(), 7);
        dq = Eigen::Map<const Eigen::VectorXd>(velocities.data(), 7);
    }

    Eigen::VectorXd g() const { return q; }
    Eigen::VectorXd c() const { return dq; }
    Eigen::MatrixXd M() const { return q.asDiagonal(); }
    Eigen::MatrixXd C() const { return q * dq.transpose(); }
    Eigen::MatrixXd J(const std::string&) const { return C().topRows(6); }
    Eigen::MatrixXd dJ(const std::string&) const { return -C().topRows(6); }
    Eigen::Isometry3d T(const std::string& link) const
    {
        auto pose = Eigen::Isometry3d::Identity();
        pose.translation() = link == "tool" ? dq.head<3>() : q.head<3>();
        return pose;
    }
};

int main(int argc, char** argv)
{
    model_queries::Serve({}, std::stoi(argv[1]), [argc] {
        if (argc > 2) {
            throw std::runtime_error("missing test license");
        }
        return std::make_unique<Model>();
    });
}
