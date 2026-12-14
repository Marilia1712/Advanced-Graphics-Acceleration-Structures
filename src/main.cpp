#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "bvh.h"
#include "kd-tree.h"
#include "grid.h"
#include "octree.h"

/*
main.cpp builds a BVH and a k-d tree over the same triangles, then renders
4 viewpoints (front, side, top, inside) with each, one after the other.
For each it prints avg/min/max for steps, box tests and triangle tests,
plus hit rate and Mrays/s, and it checks the structure against brute force.
*/

struct Camera {
    const char* name;
    Vec3 pos, target;
    float fovDeg;
};

struct Agg {
    double sum = 0;
    uint32_t mn = UINT32_MAX, mx = 0;
    uint64_t n = 0;
    void add(uint32_t v) { sum += v; mn = std::min(mn, v); mx = std::max(mx, v); ++n; }
    double avg() const { return n ? sum / (double)n : 0.0; }
};

using Clock = std::chrono::high_resolution_clock;

static std::vector<Ray> makeRays(const Camera& c, int W, int H) {
    Vec3 fwd = normalize(c.target - c.pos);
    Vec3 up(0, 1, 0);
    if (std::fabs(dot(fwd, up)) > 0.99f) up = Vec3(0, 0, 1);
    Vec3 right = normalize(cross(fwd, up));
    Vec3 upv = cross(right, fwd);
    float half = std::tan(c.fovDeg * 0.5f * 3.14159265f / 180.0f);
    std::vector<Ray> rays;
    rays.reserve((size_t)W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float px = (2.0f * (x + 0.5f) / W - 1.0f) * half;
            float py = (1.0f - 2.0f * (y + 0.5f) / H) * half;
            rays.emplace_back(c.pos, normalize(fwd + right * px + upv * py));
        }
    return rays;
}

// Default test scene: triangle soup in a few dense clusters (non-uniform on purpose).
static std::vector<Tri> makeClusteredScene(int n) {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::normal_distribution<float> N(0.0f, 0.12f);
    std::vector<Vec3> centers;
    for (int i = 0; i < 10; ++i) centers.emplace_back(U(rng), U(rng), U(rng));
    std::vector<Tri> t;
    t.reserve(n);
    for (int i = 0; i < n; ++i) {
        Vec3 c = centers[rng() % centers.size()] + Vec3(N(rng), N(rng), N(rng));
        auto j = [&]() { return Vec3(U(rng), U(rng), U(rng)) * 0.03f; };
        t.push_back({ c + j(), c + j(), c + j() });
    }
    return t;
}

// Runs the full benchmark for any structure exposing intersect<bool>(ray, hit, stats).
template <class Accel>
static void runBenchmark(const char* label, const Accel& accel, const std::vector<Tri>& tris,
    const std::vector<Camera>& cams, int res) {
    std::printf("\n=== %s ===\n", label);
    std::printf("%-8s | %-24s | %-24s | %-24s | %6s | %8s\n", "view",
        "steps avg/min/max", "box tests avg/min/max", "tri tests avg/min/max", "hit%", "Mrays/s");

    for (const Camera& cam : cams) {
        std::vector<Ray> rays = makeRays(cam, res, res);

        // Pass 1: instrumented traversal.
        Agg steps, boxes, trisT;
        size_t hits = 0;
        for (const Ray& r : rays) {
            RayStats st;
            Hit h;
            if (accel.template intersect<true>(r, h, &st)) ++hits;
            steps.add(st.steps); boxes.add(st.boxTests); trisT.add(st.triTests);
        }

        // Pass 2: timing with counters compiled out.
        auto s = Clock::now();
        size_t hits2 = 0;
        for (const Ray& r : rays) {
            Hit h;
            if (accel.template intersect<false>(r, h)) ++hits2;
        }
        double sec = std::chrono::duration<double>(Clock::now() - s).count();

        // Correctness: compare against brute force on every 64th ray.
        size_t bad = 0;
        for (size_t i = 0; i < rays.size(); i += 64) {
            Hit a, b;
            accel.template intersect<false>(rays[i], a);
            for (size_t k = 0; k < tris.size(); ++k) intersectTri(rays[i], tris[k], b, (int)k);
            if (a.tri != b.tri && std::fabs(a.t - b.t) > 1e-4f * std::max(1.0f, b.t)) ++bad;
        }

        char c1[40], c2[40], c3[40];
        std::snprintf(c1, sizeof c1, "%.1f / %u / %u", steps.avg(), steps.mn, steps.mx);
        std::snprintf(c2, sizeof c2, "%.1f / %u / %u", boxes.avg(), boxes.mn, boxes.mx);
        std::snprintf(c3, sizeof c3, "%.1f / %u / %u", trisT.avg(), trisT.mn, trisT.mx);
        std::printf("%-8s | %-24s | %-24s | %-24s | %5.1f%% | %8.2f%s\n", cam.name, c1, c2, c3,
            100.0 * hits / rays.size(), rays.size() / sec / 1e6,
            (bad || hits != hits2) ? "  <-- MISMATCH" : "");
    }
}

int main(int argc, char** argv) {
    std::vector<Tri> tris;
    int res = 256;
    if (argc > 1) {
        if (!loadOBJ(argv[1], tris)) { std::printf("Could not load %s\n", argv[1]); return 1; }
        std::printf("Loaded %s\n", argv[1]);
    }
    else {
        tris = makeClusteredScene(100000);
        std::printf("No OBJ given, using generated clustered scene\n");
    }
    if (argc > 2) res = std::max(8, std::atoi(argv[2]));

    AABB sb;
    for (const Tri& t : tris) sb.grow(t.bounds());
    Vec3 center = (sb.bmin + sb.bmax) * 0.5f;
    float radius = length(sb.bmax - sb.bmin) * 0.5f;

    // Build both structures from the same triangle vector.
    auto t0 = Clock::now();
    BVH bvh;
    bvh.build(tris);
    double bvhMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    t0 = Clock::now();
    KDTree kd;
    kd.build(tris);
    double kdMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    t0 = Clock::now();
    Grid grid;
    grid.build(tris);
    double gridMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    t0 = Clock::now();
    Octree octree;
    octree.build(tris);
    double octreeMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    std::printf("Triangles: %zu | rays/view: %dx%d\n", tris.size(), res, res);
    std::printf("BVH:     %zu nodes | build: %.1f ms\n", bvh.nodes.size(), bvhMs);
    std::printf("KD-tree: %zu nodes, %zu refs (%.2fx duplication) | build: %.1f ms\n",
        kd.nodes.size(), kd.refs.size(),
        tris.empty() ? 0.0 : (double)kd.refs.size() / tris.size(), kdMs);
    std::printf("Grid:    %dx%dx%d = %zu cells, %zu refs (%.2fx duplication) | build: %.1f ms\n",
        grid.dim[0], grid.dim[1], grid.dim[2], grid.cellStart.size() - 1, grid.refs.size(),
        tris.empty() ? 0.0 : (double)grid.refs.size() / tris.size(), gridMs);
    std::printf("Octree:  %zu nodes, %u leaves, %zu refs (%.2fx duplication), depth %u | build: %.1f ms\n",
        octree.nodes.size(), octree.leafCount, octree.refs.size(),
        tris.empty() ? 0.0 : (double)octree.refs.size() / tris.size(), octree.deepestLevel, octreeMs);

    std::vector<Camera> cams = {
        { "front",  center + Vec3(0, 0, 2.2f) * radius,                    center, 45.0f },
        { "side",   center + Vec3(2.2f, 0, 0) * radius,                    center, 45.0f },
        { "top",    center + Vec3(0, 2.2f, 0) * radius,                    center, 45.0f },
        { "inside", center + Vec3(0.25f, 0.1f, 0.3f) * radius,             center + Vec3(-1.0f, 0.0f, -0.5f) * radius, 70.0f },
    };

    // Same triangles, same cameras, same rays: run one after the other.
    runBenchmark("BVH", bvh, tris, cams, res);
    runBenchmark("KD-tree", kd, tris, cams, res);
    runBenchmark("Grid", grid, tris, cams, res);
    runBenchmark("Octree", octree, tris, cams, res);
    std::printf("\nUse a Release build for the Mrays/s column.\n");
    return 0;
}