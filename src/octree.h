#pragma once
#include "geometry.h"

#include <array>
#include <cstdint>
#include <utility>

// A spatial octree. Each internal node partitions its box into eight equal
// octants. Triangle AABBs that cross an octant boundary are referenced by
// every overlapped child; per-ray mailboxing ensures each triangle is tested
// at most once during a traversal.
struct OctreeNode {
    static constexpr uint32_t Invalid = UINT32_MAX;

    AABB box;
    std::array<uint32_t, 8> child;
    uint32_t first = 0; // leaf: first index into Octree::refs
    uint32_t count = 0; // > 0 means leaf

    OctreeNode() { child.fill(Invalid); }
    bool isLeaf() const { return count > 0; }
};

class Octree {
public:
    std::vector<OctreeNode> nodes;
    std::vector<uint32_t> refs; // triangle indices; triangles may be duplicated across leaves
    AABB sceneBox;
    uint32_t leafCount = 0;
    uint32_t deepestLevel = 0;

    void build(const std::vector<Tri>& triangles) {
        tris = &triangles;
        nodes.clear();
        refs.clear();
        sceneBox = AABB();
        leafCount = 0;
        deepestLevel = 0;

        const uint32_t n = (uint32_t)triangles.size();
        mailbox.assign(n, 0);
        rayCounter = 0;
        if (n == 0) return;

        std::vector<AABB> triangleBoxes(n);
        std::vector<uint32_t> all(n);
        for (uint32_t i = 0; i < n; ++i) {
            triangleBoxes[i] = triangles[i].bounds();
            sceneBox.grow(triangleBoxes[i]);
            all[i] = i;
        }

        // Pad zero / very thin dimensions. This keeps all eight octants
        // well-defined for planar meshes and nearly planar scenes.
        Vec3 ext = sceneBox.bmax - sceneBox.bmin;
        const float maxExtent = std::max({ ext.x, ext.y, ext.z, 1e-6f });
        const float minExtent = maxExtent * 1e-5f;
        for (int a = 0; a < 3; ++a) {
            if (ext[a] < minExtent) {
                const float pad = (minExtent - ext[a]) * 0.5f;
                sceneBox.bmin[a] -= pad;
                sceneBox.bmax[a] += pad;
            }
        }

        triangleBoxesForBuild = std::move(triangleBoxes);
        nodes.reserve(std::min<size_t>((size_t)n * 2, 1u << 20));
        buildNode(all, sceneBox, 0);
        triangleBoxesForBuild.clear();
        triangleBoxesForBuild.shrink_to_fit();
    }

    // Count=true records per-ray statistics into *st (which must be non-null).
    // Count=false compiles counter updates out, matching the other structures.
    template <bool Count = false>
    bool intersect(const Ray& ray, Hit& hit, RayStats* st = nullptr) const {
        if (nodes.empty()) return false;

        float rootEnter, rootExit;
        if constexpr (Count) st->boxTests++;
        if (!intersectBoxInterval(ray, nodes[0].box, hit.t, rootEnter, rootExit)) return false;

        struct Entry { uint32_t node; float enter; };
        // At most seven deferred siblings per level are pending during
        // depth-first traversal. At most seven siblings are deferred per level.
        Entry stack[8 * MAX_DEPTH + 8];
        int stackSize = 0;
        stack[stackSize++] = { 0, rootEnter };

        // Stamp-based mailboxing avoids allocating/clearing an N-element array
        // for every ray. This follows the same single-threaded model as Grid.
        uint32_t rayId = ++rayCounter;
        if (rayId == 0) {
            std::fill(mailbox.begin(), mailbox.end(), 0);
            rayCounter = rayId = 1;
        }

        bool found = false;
        while (stackSize > 0) {
            const Entry entry = stack[--stackSize];
            if (entry.enter >= hit.t) continue;

            const OctreeNode& node = nodes[entry.node];
            if constexpr (Count) st->steps++;

            if (node.isLeaf()) {
                for (uint32_t i = 0; i < node.count; ++i) {
                    const uint32_t ti = refs[node.first + i];
                    if (mailbox[ti] == rayId) continue;
                    mailbox[ti] = rayId;
                    if constexpr (Count) st->triTests++;
                    if (intersectTri(ray, (*tris)[ti], hit, (int)ti)) found = true;
                }
                continue;
            }

            struct ChildEntry { uint32_t node; float enter; };
            ChildEntry candidates[8];
            int candidateCount = 0;
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t childIndex = node.child[c];
                if (childIndex == OctreeNode::Invalid) continue;
                float childEnter, childExit;
                if constexpr (Count) st->boxTests++;
                if (intersectBoxInterval(ray, nodes[childIndex].box, hit.t,
                    childEnter, childExit)) {
                    // Insertion sort keeps the small (<= 8) set in near-to-far order.
                    int at = candidateCount++;
                    while (at > 0 && candidates[at - 1].enter > childEnter) {
                        candidates[at] = candidates[at - 1];
                        --at;
                    }
                    candidates[at] = { childIndex, childEnter };
                }
            }

            // LIFO stack: push far-to-near so the nearest child is visited first.
            for (int i = candidateCount - 1; i >= 0; --i) {
                // The fixed stack is sized from the maximum build depth.
                stack[stackSize++] = { candidates[i].node, candidates[i].enter };
            }
        }
        return found;
    }

private:
    static constexpr uint32_t LEAF_SIZE = 8;
    static constexpr int MAX_DEPTH = 8;

    const std::vector<Tri>* tris = nullptr;
    std::vector<AABB> triangleBoxesForBuild;
    mutable std::vector<uint32_t> mailbox;
    mutable uint32_t rayCounter = 0;

    // Robust slab test. In particular, it handles zero direction components
    // without producing NaNs from 0 * infinity in the shared invD field.
    static bool intersectBoxInterval(const Ray& ray, const AABB& box, float tMax,
        float& tEnter, float& tExit) {
        float nearT = 0.0f;
        float farT = tMax;
        for (int a = 0; a < 3; ++a) {
            const float origin = ray.o[a];
            const float direction = ray.d[a];
            if (direction == 0.0f) {
                if (origin < box.bmin[a] || origin > box.bmax[a]) return false;
                continue;
            }
            float t0 = (box.bmin[a] - origin) / direction;
            float t1 = (box.bmax[a] - origin) / direction;
            if (t0 > t1) std::swap(t0, t1);
            nearT = std::max(nearT, t0);
            farT = std::min(farT, t1);
            if (nearT > farT) return false;
        }
        if (farT <= 0.0f || nearT >= tMax) return false;
        tEnter = nearT;
        tExit = farT;
        return true;
    }

    void makeLeaf(uint32_t nodeIndex, const std::vector<uint32_t>& list, int depth) {
        OctreeNode& node = nodes[nodeIndex];
        node.first = (uint32_t)refs.size();
        node.count = (uint32_t)list.size();
        refs.insert(refs.end(), list.begin(), list.end());
        ++leafCount;
        deepestLevel = std::max(deepestLevel, (uint32_t)depth);
    }

    void buildNode(const std::vector<uint32_t>& list, const AABB& box, int depth) {
        const uint32_t nodeIndex = (uint32_t)nodes.size();
        nodes.emplace_back();
        nodes[nodeIndex].box = box;

        const uint32_t n = (uint32_t)list.size();
        if (n <= LEAF_SIZE || depth >= MAX_DEPTH) {
            makeLeaf(nodeIndex, list, depth);
            return;
        }

        const Vec3 mid = (box.bmin + box.bmax) * 0.5f;
        std::array<AABB, 8> childBoxes;
        for (uint32_t c = 0; c < 8; ++c) {
            AABB childBox;
            for (int a = 0; a < 3; ++a) {
                const bool upper = (c & (1u << a)) != 0;
                childBox.bmin[a] = upper ? mid[a] : box.bmin[a];
                childBox.bmax[a] = upper ? box.bmax[a] : mid[a];
            }
            childBoxes[c] = childBox;
        }

        std::array<std::vector<uint32_t>, 8> childLists;
        for (uint32_t ti : list) {
            const AABB& tb = triangleBoxesForBuild[ti];
            // A triangle box wholly on one side goes to one side. A box that
            // crosses a split plane is duplicated to both sides on that axis.
            bool side[3][2];
            for (int a = 0; a < 3; ++a) {
                if (tb.bmax[a] <= mid[a]) {
                    side[a][0] = true; side[a][1] = false;
                }
                else if (tb.bmin[a] >= mid[a]) {
                    side[a][0] = false; side[a][1] = true;
                }
                else {
                    side[a][0] = side[a][1] = true;
                }
            }
            for (uint32_t c = 0; c < 8; ++c) {
                const bool x = (c & 1u) != 0;
                const bool y = (c & 2u) != 0;
                const bool z = (c & 4u) != 0;
                if (side[0][x] && side[1][y] && side[2][z])
                    childLists[c].push_back(ti);
            }
        }

        uint32_t nonEmptyChildren = 0;
        uint32_t largestChild = 0;
        size_t totalChildRefs = 0;
        for (const auto& childList : childLists) {
            if (!childList.empty()) ++nonEmptyChildren;
            largestChild = std::max(largestChild, (uint32_t)childList.size());
            totalChildRefs += childList.size();
        }

        // Avoid unproductive splits (e.g. all triangles spanning every
        // octant) and runaway reference duplication.
        if (nonEmptyChildren < 2 || largestChild >= n ||
            totalChildRefs >(size_t)n * 2u) {
            makeLeaf(nodeIndex, list, depth);
            return;
        }

        for (uint32_t c = 0; c < 8; ++c) {
            if (childLists[c].empty()) continue;
            const uint32_t childIndex = (uint32_t)nodes.size();
            nodes[nodeIndex].child[c] = childIndex;
            buildNode(childLists[c], childBoxes[c], depth + 1);
        }
    }
};
