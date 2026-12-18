#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

// Match run_reports.write_report. Publish one snapshot of the actual RDK
// arguments before the control loop, with enough digits to round-trip doubles.
inline void WriteControlReport(const std::string& path, std::int64_t timestamp_ns,
    const std::vector<double>& nominal, const std::vector<double>& stiffness,
    const std::vector<double>& damping, double max_joint_vel, double max_joint_acc)
{
    const auto tmp = path + ".tmp";
    bool opened = false;
    try {
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.imbue(std::locale::classic());
        out.open(tmp);
        opened = true;
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        const auto number = [&](double value) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("non-finite controller coefficient");
            }
            out << value;
        };
        const auto vector = [&](const char* key, const std::vector<double>& values) {
            out << ",\"" << key << "\":[";
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (i) {
                    out << ',';
                }
                number(values[i]);
            }
            out << ']';
        };
        out << "{\"backend\":\"native\",\"ts\":" << std::chrono::duration<double>(now).count()
            << ",\"timestamp_ns\":" << timestamp_ns;
        vector("K_q_nom", nominal);
        vector("K_q", stiffness);
        vector("Z_q", damping);
        out << ",\"max_joint_vel\":";
        number(max_joint_vel);
        out << ",\"max_joint_acc\":";
        number(max_joint_acc);
        out << "}\n";
        out.close();
        std::filesystem::rename(tmp, path);
    } catch (const std::exception& error) {
        if (opened) {
            std::error_code ignored;
            std::filesystem::remove(tmp, ignored);
        }
        std::cerr << "Cannot save control report " << path << ": " << error.what() << '\n';
    }
}
