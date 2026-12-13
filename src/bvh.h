#pragma once
#include "geometry.h"

struct BVHNode {
    AABB box;
    uint32_t leftFirst = 0;  // leaf: first index into idx; inner: left child (right child = leftFirst + 1)
    uint32_t count = 0;      // > 0 means leaf
    bool isLeaf() const { return count > 0; }
};

// Binned-SAH BVH. The triangle vector passed to build() must outlive the BVH.
class BVH {
public:
    std::vector<BVHNode> nodes;
    std::vector<uint32_t> idx;  // triangle indices, reordered by the build

    void build(const std::vector<Tri>& triangles) {
        tris = &triangles;
        const uint32_t n = (uint32_t)triangles.size();
        nodes.clear();
        idx.resize(n);
        for (uint32_t i = 0; i < n; ++i) idx[i] = i;
        if (n == 0) return;
        tbox.resize(n);
        cen.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            tbox[i] = triangles[i].bounds();
            cen[i] = triangles[i].centroid();
        }
        nodes.reserve(2 * n);
        nodes.emplace_back();
        subdivide(0, 0, n);
        tbox.clear(); tbox.shrink_to_fit();
        cen.clear(); cen.shrink_to_fit();
    }

    // Count = true records per-ray statistics into *st (pass a valid pointer).
    // Count = false compiles the counters out, so use it for timing.
    template <bool Count = false>
    bool intersect(const Ray& ray, Hit& hit, RayStats* st = nullptr) const {
        if (nodes.empty()) return false;
        if constexpr (Count) st->boxTests++;
        if (intersectAABB(ray, nodes[0].box, hit.t) == kInf) return false;

        struct Entry { uint32_t node; float t; };
        Entry stack[128];
        int sp = 0;
        uint32_t cur = 0;
        bool found = false;

        while (true) {
            const BVHNode& n = nodes[cur];
            if constexpr (Count) st->steps++;
            if (n.isLeaf()) {
                for (uint32_t i = 0; i < n.count; ++i) {
                    uint32_t ti = idx[n.leftFirst + i];
                    if constexpr (Count) st->triTests++;
                    if (intersectTri(ray, (*tris)[ti], hit, (int)ti)) found = true;
                }
            } else {
                uint32_t l = n.leftFirst, r = l + 1;
                float dl = intersectAABB(ray, nodes[l].box, hit.t);
                float dr = intersectAABB(ray, nodes[r].box, hit.t);
                if constexpr (Count) st->boxTests += 2;
                if (dl > dr) { std::swap(dl, dr); std::swap(l, r); }
                if (dl != kInf) {
                    if (dr != kInf) stack[sp++] = {r, dr};
                    cur = l;
                    continue;
                }
            }
            while (sp > 0 && stack[sp - 1].t >= hit.t) --sp;  // drop boxes behind the current hit
            if (sp == 0) break;
            cur = stack[--sp].node;
        }
        return found;
    }

private:
    static constexpr int BINS = 16;
    const std::vector<Tri>* tris = nullptr;
    std::vector<AABB> tbox;
    std::vector<Vec3> cen;

    void subdivide(uint32_t nodeIdx, uint32_t first, uint32_t count) {
        AABB box, cb;
        for (uint32_t i = first; i < first + count; ++i) {
            box.grow(tbox[idx[i]]);
            cb.grow(cen[idx[i]]);
        }
        nodes[nodeIdx].box = box;

        auto makeLeaf = [&]() { nodes[nodeIdx].leftFirst = first; nodes[nodeIdx].count = count; };
        if (count <= 1) { makeLeaf(); return; }

        // Binned SAH over all three axes.
        float bestCost = kInf, bestLo = 0, bestScale = 0;
        int bestAxis = -1, bestBin = 0;
        for (int a = 0; a < 3; ++a) {
            float lo = cb.bmin[a], hi = cb.bmax[a];
            if (!(hi > lo)) continue;
            float scale = BINS / (hi - lo);
            AABB binBox[BINS];
            uint32_t binCnt[BINS] = {};
            for (uint32_t i = first; i < first + count; ++i) {
                uint32_t t = idx[i];
                int b = std::min(BINS - 1, (int)((cen[t][a] - lo) * scale));
                binCnt[b]++;
                binBox[b].grow(tbox[t]);
            }
            float lArea[BINS - 1];
            uint32_t lCnt[BINS - 1];
            AABB acc;
            uint32_t c = 0;
            for (int b = 0; b < BINS - 1; ++b) {
                acc.grow(binBox[b]);
                c += binCnt[b];
                lArea[b] = acc.area();
                lCnt[b] = c;
            }
            acc = AABB();
            c = 0;
            for (int b = BINS - 1; b >= 1; --b) {
                acc.grow(binBox[b]);
                c += binCnt[b];
                if (c == 0 || lCnt[b - 1] == 0) continue;
                float cost = lCnt[b - 1] * lArea[b - 1] + c * acc.area();
                if (cost < bestCost) {
                    bestCost = cost; bestAxis = a; bestBin = b; bestLo = lo; bestScale = scale;
                }
            }
        }

        // Cost model: traversal = 1, triangle test = 1.
        float splitCost = 1.0f + bestCost / std::max(box.area(), 1e-20f);
        if (bestAxis < 0 || count <= 2 || (count <= 16 && splitCost >= (float)count)) {
            makeLeaf();
            return;
        }

        uint32_t* base = idx.data() + first;
        uint32_t* midp = std::partition(base, base + count, [&](uint32_t t) {
            int b = std::min(BINS - 1, (int)((cen[t][bestAxis] - bestLo) * bestScale));
            return b < bestBin;
        });
        uint32_t mid = first + (uint32_t)(midp - base);
        if (mid == first || mid == first + count) {  // safety net: median split
            mid = first + count / 2;
            std::nth_element(base, base + count / 2, base + count, [&](uint32_t x, uint32_t y) {
                return cen[x][bestAxis] < cen[y][bestAxis];
            });
        }

        uint32_t left = (uint32_t)nodes.size();
        nodes.emplace_back();
        nodes.emplace_back();
        nodes[nodeIdx].leftFirst = left;
        nodes[nodeIdx].count = 0;
        subdivide(left, first, mid - first);
        subdivide(left + 1, mid, first + count - mid);
    }
};
