#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

/*
* geometry.h holds the shared math, ray, triangle and AABB code, the OBJ loader
and the RayStats counters (steps, box tests, triangle tests).
Other structures should be built on this same header so the comparison is fair.
*/

constexpr float kInf = std::numeric_limits<float>::infinity();

struct Vec3 {
    float x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    float operator[](int i) const { return (&x)[i]; }
    float& operator[](int i) { return (&x)[i]; }
};
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(const Vec3& a) { return a * (1.0f / length(a)); }
inline Vec3 vmin(const Vec3& a, const Vec3& b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline Vec3 vmax(const Vec3& a, const Vec3& b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

struct AABB {
    Vec3 bmin{kInf, kInf, kInf};
    Vec3 bmax{-kInf, -kInf, -kInf};
    void grow(const Vec3& p) { bmin = vmin(bmin, p); bmax = vmax(bmax, p); }
    void grow(const AABB& b) { bmin = vmin(bmin, b.bmin); bmax = vmax(bmax, b.bmax); }
    float area() const {
        if (bmax.x < bmin.x) return 0.0f;  // empty box
        Vec3 e = bmax - bmin;
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
};

struct Tri {
    Vec3 v0, v1, v2;
    AABB bounds() const { AABB b; b.grow(v0); b.grow(v1); b.grow(v2); return b; }
    Vec3 centroid() const { return (v0 + v1 + v2) * (1.0f / 3.0f); }
};

struct Ray {
    Vec3 o, d, invD;
    Ray() {}
    Ray(const Vec3& o_, const Vec3& d_) : o(o_), d(d_), invD(1.0f / d_.x, 1.0f / d_.y, 1.0f / d_.z) {}
};

struct Hit {
    float t = kInf;
    float u = 0, v = 0;
    int tri = -1;
};

// Per-ray counters. Reuse this struct for every acceleration structure so the
// comparison is fair:
//   steps     = nodes/cells visited during traversal
//   boxTests  = ray-AABB tests
//   triTests  = ray-triangle tests
struct RayStats {
    uint32_t steps = 0;
    uint32_t boxTests = 0;
    uint32_t triTests = 0;
};

// Slab test. Returns entry distance, or kInf on miss / if the box is farther than tmax.
inline float intersectAABB(const Ray& r, const AABB& b, float tmax) {
    float t1 = (b.bmin.x - r.o.x) * r.invD.x, t2 = (b.bmax.x - r.o.x) * r.invD.x;
    float tmin = std::min(t1, t2), tmx = std::max(t1, t2);
    t1 = (b.bmin.y - r.o.y) * r.invD.y; t2 = (b.bmax.y - r.o.y) * r.invD.y;
    tmin = std::max(tmin, std::min(t1, t2)); tmx = std::min(tmx, std::max(t1, t2));
    t1 = (b.bmin.z - r.o.z) * r.invD.z; t2 = (b.bmax.z - r.o.z) * r.invD.z;
    tmin = std::max(tmin, std::min(t1, t2)); tmx = std::min(tmx, std::max(t1, t2));
    return (tmx >= tmin && tmx > 0.0f && tmin < tmax) ? tmin : kInf;
}

// Moller-Trumbore. Updates hit if closer than hit.t.
inline bool intersectTri(const Ray& r, const Tri& tri, Hit& h, int triIndex) {
    Vec3 e1 = tri.v1 - tri.v0, e2 = tri.v2 - tri.v0;
    Vec3 p = cross(r.d, e2);
    float det = dot(e1, p);
    if (std::fabs(det) < 1e-12f) return false;
    float inv = 1.0f / det;
    Vec3 s = r.o - tri.v0;
    float u = dot(s, p) * inv;
    if (u < 0.0f || u > 1.0f) return false;
    Vec3 q = cross(s, e1);
    float v = dot(r.d, q) * inv;
    if (v < 0.0f || u + v > 1.0f) return false;
    float t = dot(e2, q) * inv;
    if (t > 1e-4f && t < h.t) { h.t = t; h.u = u; h.v = v; h.tri = triIndex; return true; }
    return false;
}

// Minimal OBJ loader: reads "v" and "f" lines, fan-triangulates polygons.
inline bool loadOBJ(const std::string& path, std::vector<Tri>& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::vector<Vec3> v;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "v") {
            Vec3 p;
            ss >> p.x >> p.y >> p.z;
            v.push_back(p);
        } else if (tag == "f") {
            std::vector<int> ids;
            std::string tok;
            while (ss >> tok) {
                int i = std::stoi(tok);  // stops at '/'
                ids.push_back(i < 0 ? (int)v.size() + i : i - 1);
            }
            for (size_t k = 1; k + 1 < ids.size(); ++k)
                out.push_back({v[ids[0]], v[ids[k]], v[ids[k + 1]]});
        }
    }
    return !out.empty();
}
