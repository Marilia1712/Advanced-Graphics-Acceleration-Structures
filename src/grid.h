#pragma once
#include "geometry.h"

// Uniform grid (Amanatides & Woo 3D-DDA) with mailboxing.
// Same public interface as BVH / KDTree so runBenchmark() works unchanged.
class Grid {
public:
    int dim[3] = { 1, 1, 1 };
    std::vector<uint32_t> cellStart;  // CSR layout: refs of cell c are refs[cellStart[c] .. cellStart[c+1])
    std::vector<uint32_t> refs;       // triangle indices; a triangle may appear in several cells
    AABB sceneBox;
    float density = 4.0f;             // target cells per triangle (Cleary & Wyvill style heuristic)

    void build(const std::vector<Tri>& triangles) {
        tris = &triangles;
        refs.clear(); cellStart.clear(); sceneBox = AABB();
        const uint32_t n = (uint32_t)triangles.size();
        mailbox.assign(n, 0);
        rayCounter = 0;
        if (n == 0) return;

        std::vector<AABB> tbox(n);
        for (uint32_t i = 0; i < n; ++i) { tbox[i] = triangles[i].bounds(); sceneBox.grow(tbox[i]); }

        // Pad degenerate (flat) axes so the volume and cell size are never zero.
        Vec3 ext = sceneBox.bmax - sceneBox.bmin;
        float maxE = std::max({ ext.x, ext.y, ext.z, 1e-6f });
        for (int a = 0; a < 3; ++a)
            if (ext[a] < maxE * 1e-4f) { sceneBox.bmax[a] = sceneBox.bmin[a] + maxE * 1e-4f; ext[a] = maxE * 1e-4f; }

        // Resolution: about density*n cells in total, with roughly cubic cells.
        float m = std::cbrt(density * (float)n / (ext.x * ext.y * ext.z));
        for (int a = 0; a < 3; ++a) {
            dim[a] = std::clamp((int)std::ceil(ext[a] * m), 1, MAXDIM);
            cs[a] = ext[a] / dim[a];
            invCs[a] = 1.0f / cs[a];
        }
        const size_t cells = (size_t)dim[0] * dim[1] * dim[2];

        // Pass 1: count references per cell. Pass 2: fill them.
        cellStart.assign(cells + 1, 0);
        for (uint32_t t = 0; t < n; ++t) forEachCell(tbox[t], [&](size_t c) { cellStart[c + 1]++; });
        for (size_t c = 0; c < cells; ++c) cellStart[c + 1] += cellStart[c];
        refs.resize(cellStart[cells]);
        std::vector<uint32_t> fill(cellStart.begin(), cellStart.end() - 1);
        for (uint32_t t = 0; t < n; ++t) forEachCell(tbox[t], [&](size_t c) { refs[fill[c]++] = t; });
    }

    // steps = cells visited, boxTests = 1 (scene box only), triTests = unique triangle tests
    // (mailboxing skips triangles this ray has already tested in an earlier cell).
    template <bool Count = false>
    bool intersect(const Ray& ray, Hit& hit, RayStats* st = nullptr) const {
        if (refs.empty()) return false;
        if constexpr (Count) st->boxTests++;

        // Entry/exit of the scene box.
        float tmin = 0.0f, tmax = hit.t;
        for (int a = 0; a < 3; ++a) {
            float t1 = (sceneBox.bmin[a] - ray.o[a]) * ray.invD[a];
            float t2 = (sceneBox.bmax[a] - ray.o[a]) * ray.invD[a];
            if (t1 > t2) std::swap(t1, t2);
            tmin = std::max(tmin, t1);
            tmax = std::min(tmax, t2);
            if (tmin > tmax) return false;
        }

        // Set up the DDA at the entry point.
        int cell[3], step[3];
        float tNext[3], tDelta[3];
        for (int a = 0; a < 3; ++a) {
            float p = ray.o[a] + ray.d[a] * tmin;
            cell[a] = std::clamp((int)((p - sceneBox.bmin[a]) * invCs[a]), 0, dim[a] - 1);
            if (ray.d[a] > 0.0f) {
                step[a] = 1;
                tNext[a] = (sceneBox.bmin[a] + (cell[a] + 1) * cs[a] - ray.o[a]) * ray.invD[a];
                tDelta[a] = cs[a] * ray.invD[a];
            }
            else if (ray.d[a] < 0.0f) {
                step[a] = -1;
                tNext[a] = (sceneBox.bmin[a] + cell[a] * cs[a] - ray.o[a]) * ray.invD[a];
                tDelta[a] = -cs[a] * ray.invD[a];
            }
            else {
                step[a] = 0; tNext[a] = kInf; tDelta[a] = kInf;
            }
        }

        const uint32_t id = ++rayCounter;
        bool found = false;

        while (true) {
            if constexpr (Count) st->steps++;
            const size_t c = (size_t)cell[0] + (size_t)dim[0] * ((size_t)cell[1] + (size_t)dim[1] * cell[2]);
            for (uint32_t i = cellStart[c]; i < cellStart[c + 1]; ++i) {
                uint32_t ti = refs[i];
                if (mailbox[ti] == id) continue;  // already tested for this ray
                mailbox[ti] = id;
                if constexpr (Count) st->triTests++;
                if (intersectTri(ray, (*tris)[ti], hit, (int)ti)) found = true;
            }

            // Advance along the axis whose cell boundary is crossed first.
            int a = (tNext[0] < tNext[1]) ? (tNext[0] < tNext[2] ? 0 : 2)
                : (tNext[1] < tNext[2] ? 1 : 2);
            // Done if the closest hit lies inside this cell (a hit beyond it could be
            // a duplicated triangle that also overlaps a later, nearer-hitting cell).
            if (hit.t <= tNext[a]) break;
            if (tNext[a] > tmax) break;
            cell[a] += step[a];
            if (cell[a] < 0 || cell[a] >= dim[a]) break;
            tNext[a] += tDelta[a];
        }
        return found;
    }

private:
    static constexpr int MAXDIM = 128;
    const std::vector<Tri>* tris = nullptr;
    Vec3 cs, invCs;
    mutable std::vector<uint32_t> mailbox;  // per-triangle "last ray id that tested me"
    mutable uint32_t rayCounter = 0;

    template <class F>
    void forEachCell(const AABB& b, F&& f) const {
        int lo[3], hi[3];
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::clamp((int)((b.bmin[a] - sceneBox.bmin[a]) * invCs[a]), 0, dim[a] - 1);
            hi[a] = std::clamp((int)((b.bmax[a] - sceneBox.bmin[a]) * invCs[a]), 0, dim[a] - 1);
        }
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x)
                    f((size_t)x + (size_t)dim[0] * ((size_t)y + (size_t)dim[1] * z));
    }
};