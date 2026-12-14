#pragma once
#include "geometry.h"

struct KDNode {
    float split = 0;
    uint32_t info = 3;   // low 2 bits: axis (0-2) or 3 = leaf; upper 30 bits: right child (inner) / count (leaf)
    uint32_t first = 0;  // leaf: offset into refs
    bool isLeaf() const { return (info & 3) == 3; }
    int axis() const { return info & 3; }
    uint32_t right() const { return info >> 2; }
    uint32_t count() const { return info >> 2; }
};

class KDTree {
public:
    std::vector<KDNode> nodes;
    std::vector<uint32_t> refs;  // triangle indices; a triangle may appear in several leaves
    AABB sceneBox;

    void build(const std::vector<Tri>& triangles) {
        tris = &triangles;
        nodes.clear(); refs.clear(); sceneBox = AABB();
        const uint32_t n = (uint32_t)triangles.size();
        if (n == 0) return;
        tbox.resize(n);
        std::vector<uint32_t> all(n);
        for (uint32_t i = 0; i < n; ++i) {
            tbox[i] = triangles[i].bounds();
            sceneBox.grow(tbox[i]);
            all[i] = i;
        }
        maxDepth = (int)(8 + 1.3 * std::log2((double)n));
        buildNode(all, sceneBox, 0);
        tbox.clear(); tbox.shrink_to_fit();
    }

    template <bool Count = false>
    bool intersect(const Ray& ray, Hit& hit, RayStats* st = nullptr) const {
        if (nodes.empty()) return false;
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

        struct Todo { uint32_t node; float tmin, tmax; };
        Todo stack[64];
        int sp = 0;
        uint32_t cur = 0;
        bool found = false;

        while (true) {
            if (hit.t < tmin) break;  // everything left is behind the current hit
            const KDNode& n = nodes[cur];
            if constexpr (Count) st->steps++;

            if (!n.isLeaf()) {
                int a = n.axis();
                float tp = (n.split - ray.o[a]) * ray.invD[a];
                if (tp != tp) tp = kInf;  // 0 * inf when ray lies in the plane
                bool below = ray.o[a] < n.split || (ray.o[a] == n.split && ray.d[a] <= 0);
                uint32_t nearC = below ? cur + 1 : n.right();
                uint32_t farC = below ? n.right() : cur + 1;
                if (tp > tmax || tp <= 0) cur = nearC;
                else if (tp < tmin)       cur = farC;
                else {
                    stack[sp++] = { farC, tp, tmax };
                    cur = nearC;
                    tmax = tp;
                }
                continue;
            }

            for (uint32_t i = 0; i < n.count(); ++i) {
                uint32_t ti = refs[n.first + i];
                if constexpr (Count) st->triTests++;
                if (intersectTri(ray, (*tris)[ti], hit, (int)ti)) found = true;
            }
            if (hit.t <= tmax) break;  // hit lies inside this leaf's interval: it's the closest
            if (sp == 0) break;
            Todo t = stack[--sp];
            cur = t.node; tmin = t.tmin; tmax = t.tmax;
        }
        return found;
    }

private:
    static constexpr int BINS = 32;
    const std::vector<Tri>* tris = nullptr;
    std::vector<AABB> tbox;
    int maxDepth = 0;

    static float area(const Vec3& lo, const Vec3& hi) {
        Vec3 e = hi - lo;
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }

    void makeLeaf(uint32_t nodeIdx, const std::vector<uint32_t>& list) {
        nodes[nodeIdx].info = (uint32_t)list.size() << 2 | 3;
        nodes[nodeIdx].first = (uint32_t)refs.size();
        refs.insert(refs.end(), list.begin(), list.end());
    }

    void buildNode(const std::vector<uint32_t>& list, const AABB& box, int depth) {
        uint32_t nodeIdx = (uint32_t)nodes.size();
        nodes.emplace_back();
        const uint32_t n = (uint32_t)list.size();
        if (n <= 2 || depth >= maxDepth) { makeLeaf(nodeIdx, list); return; }

        // Binned SAH over planes at uniform positions inside the box.
        const float rootArea = std::max(area(box.bmin, box.bmax), 1e-20f);
        float bestCost = (float)n;  // leaf cost; a split must beat it
        int bestAxis = -1; float bestPlane = 0;
        for (int a = 0; a < 3; ++a) {
            float lo = box.bmin[a], hi = box.bmax[a];
            if (!(hi > lo)) continue;
            float scale = BINS / (hi - lo);
            uint32_t minCnt[BINS] = {}, maxCnt[BINS] = {};
            for (uint32_t t : list) {
                int bl = std::clamp((int)((tbox[t].bmin[a] - lo) * scale), 0, BINS - 1);
                int bh = std::clamp((int)((tbox[t].bmax[a] - lo) * scale), 0, BINS - 1);
                minCnt[bl]++; maxCnt[bh]++;
            }
            // nL(k) = tris starting before plane k, nR(k) = tris ending after it (approx. by bin).
            uint32_t nL = 0, nR = n;
            for (int k = 1; k < BINS; ++k) {
                nL += minCnt[k - 1];
                nR -= maxCnt[k - 1];
                float p = lo + (hi - lo) * k / BINS;
                Vec3 lmax = box.bmax, rmin = box.bmin;
                lmax[a] = p; rmin[a] = p;
                float cost = 1.0f + (area(box.bmin, lmax) * nL + area(rmin, box.bmax) * nR) / rootArea;
                if (nL == 0 || nR == 0) cost = 1.0f + (cost - 1.0f) * 0.8f;  // empty-space bonus
                if (cost < bestCost) { bestCost = cost; bestAxis = a; bestPlane = p; }
            }
        }
        if (bestAxis < 0) { makeLeaf(nodeIdx, list); return; }

        // Distribute with exact comparisons (the bins above were only for the estimate).
        std::vector<uint32_t> L, R;
        for (uint32_t t : list) {
            bool l = tbox[t].bmin[bestAxis] < bestPlane;
            bool r = tbox[t].bmax[bestAxis] > bestPlane;
            if (l || (!l && !r)) L.push_back(t);  // flat triangle exactly on the plane: keep it
            if (r || (!l && !r)) R.push_back(t);  // ...on both sides to be safe
        }
        if (L.size() == n && R.size() == n) { makeLeaf(nodeIdx, list); return; }  // no progress

        AABB lb = box, rb = box;
        lb.bmax[bestAxis] = bestPlane;
        rb.bmin[bestAxis] = bestPlane;
        nodes[nodeIdx].split = bestPlane;
        buildNode(L, lb, depth + 1);                                     // left child = nodeIdx + 1
        nodes[nodeIdx].info = (uint32_t)nodes.size() << 2 | bestAxis;   // right child index
        buildNode(R, rb, depth + 1);
    }
};