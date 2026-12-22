// Leapfrog simulation of a star (mass 1, G=1) with two planets in a plane.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <cmath>

// state: x, y, vx, vy for star, planet 1, planet 2
bool is_stable(std::array<double, 12> s, double m1, double m2, int orbits) {
    const double m[3] = {1.0, m1, m2}, dt = 0.01;
    const double hill = std::cbrt((m1 + m2) / 3.0);
    auto kick = [&](double h) {
        for (int i = 0; i < 3; ++i)
            for (int j = i + 1; j < 3; ++j) {
                double dx = s[4*j] - s[4*i], dy = s[4*j+1] - s[4*i+1];
                double r2 = dx*dx + dy*dy, f = h / (r2 * std::sqrt(r2));
                s[4*i+2] += f*m[j]*dx;  s[4*i+3] += f*m[j]*dy;
                s[4*j+2] -= f*m[i]*dx;  s[4*j+3] -= f*m[i]*dy;
            }
    };
    long steps = static_cast<long>(orbits * 6.283185307 / dt);
    for (long n = 0; n < steps; ++n) {
        kick(dt / 2);
        for (int i = 0; i < 3; ++i) { s[4*i] += dt*s[4*i+2]; s[4*i+1] += dt*s[4*i+3]; }
        kick(dt / 2);
        double r1 = std::hypot(s[4]-s[0], s[5]-s[1]), r2 = std::hypot(s[8]-s[0], s[9]-s[1]);
        double sep = std::hypot(s[8]-s[4], s[9]-s[5]);
        if (sep < hill * (r1 + r2) / 2 || r1 > 3 || r2 > 5 || r1 < 0.2) return false;
    }
    return true;
}

PYBIND11_MODULE(orbitsim, mod) { mod.def("is_stable", &is_stable); }
