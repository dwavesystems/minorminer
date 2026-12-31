/*
Copyright 2026 D-Wave Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/
#pragma once


#include<vector>
#include<algorithm>
#include<numeric>
#include<cstdint>
#include<cmath>
#include<stdexcept>
#include<chrono>

#include"graph.hpp"

namespace pssa_embedding {

// How far a phase of the run has got through its cooling schedule, in [0, 1].  A phase is limited by a
// step count, a time limit, or both; its progress is the larger of the fraction of the steps taken and
// the fraction of the time used.  A phase whose steps do not fit in its time therefore cools faster and
// ends cold at the deadline.
struct phase_budget {
    uint64_t steps = 0;                     // 0: no step limit
    double seconds = 0;                     // <= 0: no time limit

    double progress(uint64_t step, double used) const {
        double f = 0;
        if (steps) f = step / (double)steps;
        if (seconds > 0) f = std::max(f, used / seconds);
        return f;
    }
};

struct pssa_parameters {
    bool degree_weighted = true;

    // Annealing budget: `steps` steps, or steps_per_node * |V(T)| when `steps` is zero.  When both are
    // zero there is no step limit and the schedule is stretched over `timeout`.  `timeout` limits the
    // whole run (see below); when it is set along with a step count, the schedule follows whichever
    // of the two is further along.
    uint64_t steps = 0;
    uint64_t steps_per_node = 500;
    double p_any0 = 0.095;
    double p_any1 = 0.487;
    double p_swap0 = 0.25;
    double p_swap1 = 0.5;

    // Annealing temperature, in units of edges: a move that loses d >= 1 source edges is accepted with
    // probability exp(-d / temperature).  The temperature falls geometrically from t0 at the start of
    // the schedule to t1 at its end.  Above about 1 nearly every move is accepted; below about 0.08
    // only moves that lose nothing matter.  0 < t1 <= t0.
    double t0 = 1.0;
    double t1 = 0.05;
    bool terminal_search = true;
    uint64_t seed = 1;
    std::vector<std::vector<int>> target_partition;
    bool forest_guide = false;

    // Deadline and cancellation, checked every `check_every` steps (never inside a step, so the
    // state is a valid embedding-in-progress whenever a phase stops).  The clock is read at the same
    // times, so check_every is also the granularity with which a schedule follows the clock.
    double timeout = 0;                     // seconds from the start of run(); <= 0 means no limit
    uint64_t check_every = 4096;
    bool (*cancelled)() = nullptr;          // polled with the deadline; true stops the run

    // shrink phase: shrink_steps_per_node * |V(T)| steps, of which no more than what is left of `steps`
    // (none if `steps` is set and shrink_steps_per_node is zero), and the time left of `timeout`.  With
    // neither limit on the steps (shrink_steps_per_node and `steps` both zero) the schedule is stretched
    // over the time left.
    bool shrink_phase = true;
    uint64_t shrink_steps_per_node = 100;
    double shrink_t0 = 160;
    double shrink_t1 = 2;
    double shrink_p_release = 0.3;

    // Shortest-path moves.  Plain shifts only ever claim free target nodes, so there are few for
    // anything to work with; `retract` frees nodes, `expand` and `steiner` consume them.  Each
    // p_* is the probability that a step is that move, linear in progress from *0 to *1; what
    // is left goes to swaps and shifts.  All three zero turns the moves off.
    //   retract: free the nodes of a random chain that no realized edge needs (never loses an
    //            edge), only while the free fraction of T is below pool0 -> pool1;
    //   expand:  join the chains of a random unrealized edge through at most path_depth free nodes;
    //   steiner: rebuild a random chain from its own and free nodes as the smallest of
    //            steiner_roots shortest-path trees touching its source neighbors.
    // path_gate: the moves are only tried while the unrealized edges are at most this fraction
    // of all source edges, which keeps them for the end game.
    double p_retract0 = 0.05, p_retract1 = 0.05;
    double p_expand0 = 0.05, p_expand1 = 0.05;
    double p_steiner0 = 0.02, p_steiner1 = 0.02;
    double pool0 = 0.15, pool1 = 0.15;
    int path_depth = 4;
    int steiner_roots = 3;
    double path_gate = 0.02;
};

struct pssa_result {
    bool success = false;
    std::vector<std::vector<int>> chain;
    int embedded = 0, target = 0;
    int anneal_best = 0;
    uint64_t steps_run = 0;
    uint64_t accepted = 0;
    int stopped = 0;                        // why the run ended early: 0 not, 1 timeout, 2 cancelled
    double annealing_time = 0;              // annealing time in seconds
    double final_temperature = 0;           // temperature of the last annealing step
    double shrink_time = 0;
    uint64_t accepted_shrink = 0;
    uint64_t shrink_steps_run = 0;
    uint64_t path_tried[3] = {0, 0, 0};     // path moves proposed, in the order retract, expand, steiner
    uint64_t path_accepted[3] = {0, 0, 0};  // ... and accepted
};

struct xorisho256 {  // xoshiro256**
    uint64_t s[4];
    explicit xorisho256(uint64_t seed) {
        for (auto& x : s) {  // splitmix64
            uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            x = z ^ (z >> 31);
        }
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() {
        uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    double uniform() { return (next() >> 11) * 0x1.0p-53; }
    int below(int n) { return (int)(((next() >> 32) * (uint64_t)n) >> 32); }  // n < 2^31
    template<typename X>
    const X &pick(const std::span<X> &obj) { return obj[below(obj.size())]; }
    template<typename X>
    const X &pick(const std::vector<X> &obj) { return obj[below(obj.size())]; }
};

class embedder {
    xorisho256 rng;
    std::vector<uint32_t> time;             // scratch BFS stamps, by target node
    const pssa_parameters &params;
    std::vector<int> queue, parent;
    uint32_t now = 0;
    const graph &S, &T, guide;

    std::vector<int> owner, pos;            // target node -> source node (-1 free), index in chain
    std::vector<std::vector<int>> chain;    // source node -> target nodes
    std::vector<int> hits;                  // source edge -> #target edges between its chains
    int energy = 0;                         // #source edges with hits > 0
    std::vector<int> hit_u, hits_u, hit_w, hits_w;  // scratch

    // shortest-path moves
    bool path_on = false;
    int nfree;                               // #unowned target nodes
    uint64_t path_tried[3] = {0, 0, 0}, path_accepted[3] = {0, 0, 0};
    std::vector<int> depth;                      // scratch for grow_tree
    std::vector<int> missing;                    // bad cache for unrealized source edges
    int missing_age = 0;

    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();   // of run(); `timeout` counts from here

public:
    embedder(const graph& S, const graph& T, const pssa_parameters &p) : 
        rng(p.seed), time(T.n, 0), params(p), parent(T.n, -1),
        S(S), T(T), guide(T.n, params.forest_guide?guide_forest_edges():guide_edges()),
        owner(T.n, -1), pos(T.n, 0),
        chain(S.n), hits(S.edges.size(), 0),
        hits_u(S.n, 0), hits_w(S.n, 0), nfree(T.n), depth(T.n) {
        for (size_t q = T.n; q--;)
            if (T.degree(q) == 0) throw std::invalid_argument("target graph has isolated nodes");
        if (S.n > T.n) throw std::invalid_argument("source graph larger than target graph");
        if (guide.edges.empty() && (params.p_any0 < 1 || params.p_any1 < 1))
            throw std::invalid_argument("guide graph has no edges and p_any < 1");
        if (params.steps_per_node == 0 && params.steps == 0 && params.timeout <= 0)
            throw std::invalid_argument("need a time or step limit");
        if (!(params.t1 > 0) || !(params.t0 >= params.t1) || !std::isfinite(params.t0))
            throw std::invalid_argument("temperatures must satisfy 0 < t1 <= t0");
        if (params.shrink_phase && params.shrink_steps_per_node == 0 && params.steps == 0 && params.timeout <= 0)
            throw std::invalid_argument("need a time or step limit for shrink phase");
        auto prob = [](double x) { return x >= 0 && x <= 1; };  // false for NaN
        if (!prob(params.p_retract0) || !prob(params.p_retract1) || !prob(params.p_expand0) ||
            !prob(params.p_expand1) || !prob(params.p_steiner0) || !prob(params.p_steiner1) ||
            !prob(params.pool0) || !prob(params.pool1))
            throw std::invalid_argument("pool move probabilities and pool sizes must be in [0, 1]");
        if (params.p_retract0 + params.p_expand0 + params.p_steiner0 > 1 ||
            params.p_retract1 + params.p_expand1 + params.p_steiner1 > 1)
            throw std::invalid_argument("pool move probabilities must sum to at most 1");
        path_on = (params.p_retract0 > 0 || params.p_retract1 > 0 || params.p_expand0 > 0 ||
                       params.p_expand1 > 0 || params.p_steiner0 > 0 || params.p_steiner1 > 0);
        if (path_on) {
            if (params.path_depth < 1) throw std::invalid_argument("path_depth must be positive");
            if (params.steiner_roots < 1) throw std::invalid_argument("steiner_roots must be positive");
            if (!(params.path_gate >= 0)) throw std::invalid_argument("path_gate must be nonnegative");
        }
    }

    pssa_result run() {
        pssa_result result;
        result.target = (int) S.edges.size();
        start = std::chrono::steady_clock::now();
        place();
        anneal(result);
        result.anneal_best = energy;
        for (int m = 0; m < 3; m++) result.path_tried[m] = path_tried[m], result.path_accepted[m] = path_accepted[m];
        if (params.terminal_search && result.stopped != 2) {  // a timeout still gets its cleanup, a cancel does not
            for (int round = 0; round < 3; round++) {
                cleanup();
                if (energy == result.target) break;
                relink();
            }
            cleanup();
        }
        if (params.shrink_phase && result.stopped == 0 && energy == result.target)
            shrink(result);
        result.embedded = energy;
        result.success = energy == result.target;
        result.chain = chain;
        return result;
    };

private:
    // inc/decrement the count of realized edges between u and v
    void bump(int u, int v, int d) {
        int e = S.edge_id(u, v);
        if (e < 0) return;
        energy += int(hits[e]+d > 0) - int(hits[e] > 0);
        hits[e] += d;
    }

    // add qubit q to the chain for v
    void assign(int q, int v) {
        for (int p : T.nbrs(q)) if (int u = owner[p]; u >= 0 && u != v) bump(u, v, +1);
        owner[q] = v;
        pos[q] = (int)chain[v].size();
        chain[v].push_back(q);
        --nfree;
    }
 
    // remove the qubit q from its chain
    void unassign(int q) {
        int v = owner[q];
        for (int p : T.nbrs(q)) if (int u = owner[p]; u >= 0 && u != v) bump(u, v, -1);
        auto &c = chain[v];
        int p = c.back();
        c[pos[q]] = p;
        pos[p] = pos[q];
        c.pop_back();
        owner[q] = -1;
        ++nfree;
    }
    
    // move qubit q into the chain of v
    void move(int q, int v) {
        if (owner[q] >= 0) unassign(q);
        if (v >= 0) assign(q, v);
    }

    // energy change if source edge (u, v) is bumped by d
    int pair_delta(int u, int v, int d) {
        int e;
        if (d == 0 || (e = S.edge_id(u, v)) < 0) return 0;
        return int(hits[e] + d > 0) - int(hits[e] > 0);
    }
    
    // energy change if qubit q is moved from its current owner to v
    int delta_move(int q, int v) {
        int u = owner[q];
        for (int p: T.nbrs(q))
            if (int w = owner[p]; w >= 0 && ++hits_u[w] == 1) hit_u.push_back(w);
        int d = 0;
        for (int r : hit_u) {
            int &t = hits_u[r];
            if (r != u && r != v) {
                if (u >= 0) d += pair_delta(u, r, -t);
                if (v >= 0) d += pair_delta(v, r,  t);
                t = 0;
            }
        }
        
        if (u >= 0 && v >= 0) d += pair_delta(u, v, hits_u[u]-hits_u[v]);
        for (int w: hit_u) hits_u[w] = 0;
        hit_u.clear();
        return d;
    }

    // can q be evicted from its chain without emptying or disconnecting it
    bool removable(int q) {
        int v = owner[q];
        if (chain[v].size() <= 1) return false;
        int deg = -1, root = -1;
        ++now;
        for (int p: T.nbrs(q)) if (owner[p] == v) time[p] = now, deg++, root=p;
        // next line is AI-written and sus: it feels like we're holding on to an
        // isolated node and it's fair to say yes this thing is removable
        if (deg <= 0) return deg == 0;
        // otherwise, we have a non-leaf and we need reach all the neighbors of q through a bfs
        ++now;
        time[q] = time[root] = now;
        queue.assign(1, root);
        for (size_t i = 0; i < queue.size(); i++) {
            for (int p: T.nbrs(queue[i])) {
                if (owner[p] != v || time[p] == now) continue;
                if (time[p] == now-1) if (--deg == 0) return true;
                time[p] = now;
                queue.push_back(p);
            }
        }
        return false;
    }

    // pick up all the edges in the guide partition
    std::vector<std::pair<int, int>> guide_edges() {
        std::vector<std::pair<int, int>> edges;
        int seen=0; auto t0 = now;
        for (auto &part: params.target_partition) {
            now++;
            for (int q: part) {
                if (q < 0 || q >= (int)T.n || time[q] > t0) goto fault;
                ++seen, time[q]=now;
                for (int p: T.nbrs(q)) if (time[p] == now) edges.emplace_back(p, q);
            }
        }
        if (seen != (int)T.n) fault: throw std::invalid_argument("partition is invalid");
        return edges;
    }

    // do a randomized Kruskal to make a moderately-random spanning forest
    std::vector<std::pair<int, int>> guide_forest_edges() {
        std::vector<std::pair<int, int>> edges = guide_edges();
        std::vector<int> size(T.n, 1), root(T.n);
        std::iota(root.begin(), root.end(), 0);
        for (size_t i = edges.size(); i-->0;) {
            std::swap(edges[i], edges[rng.below((int)i+1)]);
            auto [x, y] = edges[i];
            while (root[x] != x) root[x] = root[root[x]], x=root[x];
            while (root[y] != y) root[y] = root[root[y]], y=root[y];
            if (x == y) edges[i] = edges.back(), edges.pop_back();
            else {
                if (size[x] < size[y]) std::swap(x, y);
                root[y] = x, size[x] += size[y];
            }
        }
        return edges;
    }

    void place() {
        std::vector<int> label(T.n);
        std::iota(label.begin(), label.end(), 0);
        std::vector<std::vector<int>> front(S.n);
        for (size_t i = 0; i < S.n; i++) {
            auto &q = label[T.n-i-1];
            std::swap(q, label[rng.below((int)(T.n-i))]);
            assign(q, (int)i);
            for (int p: guide.nbrs(q)) if (owner[p] == -1) front[i].push_back(p);
        }

        auto expand = [&](int w) {
            auto &f = front[w];
            for (int i = (int)f.size(); i-->0;) {
                if (owner[f[i]] >= 0) f[i] = f.back(), f.pop_back();
            }
            if (f.empty()) return false;
            int i = rng.below((int)f.size());
            int q = f[i];
            assign(q, w);
            f[i] = f.back(), f.pop_back();
            for (int p: guide.nbrs(q)) if (owner[p] == -1) f.push_back(p);
            return f.size() > 0;
        };

        std::vector<std::pair<int, int>> edges(S.edges);
        while (edges.size()) {
            for (int i = (int)edges.size(); i--;) {
                int j = rng.below(i+1);
                std::swap(edges[i], edges[j]);
                auto [u, v] = edges[i];
                if (!(expand(u) | expand(v))) {
                    std::swap(edges[i], edges[edges.size()-1]);
                    edges.pop_back();
                }
            }
        }
    }

    // Annealing temperature at progress `frac` in [0, 1] through the schedule
    double temperature(double frac) const {
        return params.t0 * std::pow(params.t1 / params.t0, frac);
    }

    bool accept(int delta, double temp) {
        return delta >= 0 || rng.uniform() < std::exp(delta / temp); 
    }

    // Shift: pick a qubit q to steal into a neigborizng variable u
    bool shift_step(double temp, double p_any) {
        int q = rng.below(T.n), p;
        if (rng.uniform() < p_any) {
            p = rng.pick(T.nbrs(q));
        } else {
            p = (guide.degree(q) == 0)?-1:rng.pick(guide.nbrs(q));
        }
        int v = owner[q], u;
        if (p < 0 || (u=owner[p]) < 0 || u == v) return false;
        if (v >= 0) {
            if (params.degree_weighted) {
                double du = chain[u].size() / std::max(1.0, (double)S.degree(u));
                double dv = chain[v].size() / std::max(1.0, (double)S.degree(v));
                if (rng.uniform() >= dv / (du + dv)) std::swap(u, v), std::swap(p, q);
            }
            if (!removable(q)) return false;
        }
        if (!accept(delta_move(q, u), temp)) return false;
        move(q, u);
        return true;
    }

    // Swap: swap chains u and w to realize source edge u ~ v
    bool swap_step(double temp) {
        auto [u, v] = rng.pick(S.edges);
        if (rng.below(2)) std::swap(u, v);
        int q = rng.pick(chain[v]);
        int w = owner[rng.pick(T.nbrs(q))];
        if (w < 0 || w == u || w == v) return false;
        int delta = 0;
        for (const int &x: S.nbrs(u)) if (x != w) delta -= hits[S.e(x)] > 0, hits_u[x] = 1;
        for (const int &x: S.nbrs(w)) if (x != u) delta -= hits[S.e(x)] > 0, hits_w[x] = 1;
        auto new_edges = [&](int x, std::vector<int>&hits_x) {
            for (int p: chain[x])
                for (int r: T.nbrs(p))
                    if (int y = owner[r]; y >= 0 && y != x && hits_x[y] > 0)
                        delta += ++hits_x[y] == 2;
        };
        new_edges(w, hits_u);
        new_edges(u, hits_w);
        bool go = accept(delta, temp);
        if (go) {
            for (const int &x: S.nbrs(u)) if (x != w) hits[S.e(x)] = hits_u[x]-1, hits_u[x]=0;
            for (const int &x: S.nbrs(w)) if (x != u) hits[S.e(x)] = hits_w[x]-1, hits_w[x]=0;
            energy += delta;
            std::swap(chain[u], chain[w]);
            for (int q: chain[u]) owner[q] = u;
            for (int q: chain[w]) owner[q] = w;
        } else {
            for (int x: S.nbrs(u)) hits_u[x] = 0;
            for (int x: S.nbrs(w)) hits_w[x] = 0;
        }
        return go;
    }

    // shortest-path moves

    // collect (already-connected or all) S-neighbors of v
    int mark_terminals(int v, bool all_terminals) {
        int n = 0;
        for (const int &u: S.nbrs(v)) {
            bool connect = all_terminals || hits[S.e(u)] > 0;
            hits_u[u] = connect?1:-1;
            n += connect;
        }
        return n;
    }

    // shortest-path tree for chain v, grown from root through the chain of v
    // and if use_free, through free nodes (up to cap free nodes per terminal)
    int grow_tree(int v, int root, bool use_free, int cap, int nterm) {
        ++now, queue.assign(1, root);
        time[root] = now, parent[root] = -1, depth[root] = owner[root] < 0;
        int reached = 0;
        for (size_t i = 0; i < queue.size() && reached < nterm; i++) {
            int q = queue[i];
            auto nb = T.nbrs(q);
            bool hit = false;
            for (int p: nb)
                if (int u = owner[p]; u >= 0 && u != v && hits_u[u] == 1)
                    hits_u[u] = 0, ++reached, hit = true;
            if (hit) hit_u.push_back(q);
            if (reached >= nterm) continue;
            int d = (int)nb.size(), j0 = rng.below(d);  // random rotation, so ties break at random
            for (int j = 0; j < d; j++) {
                int p = nb[(j0 + j) % d];
                if (time[p] == now) continue;
                if (owner[p] == v) depth[p] = depth[q];
                else if (use_free && owner[p] < 0 && depth[q] < cap) depth[p] = depth[q] + 1;
                else continue;
                time[p] = now, parent[p] = q, queue.push_back(p);
            }
        }
        queue.clear();
        if (hit_u.empty()) time[root] = ++now, queue.push_back(root);
        else {
            // fill up queue with the ancestry of each branch, taking care with the ancestry
            // of the first (using special timestamp t0) so that we can trim off a vestigal root
            auto t0 = (now += 2) - 1;
            int top = hit_u[0], taildepth = 0;
            time[top] = now, queue.push_back(top), depth[top] = 0;
            for (int q = parent[top]; q >= 0; q = parent[q]) time[q] = t0, depth[q] = ++taildepth;
            taildepth = 0;
            for (int j = hit_u.size(); j-->1;) {
                int q = hit_u[j];
                for (; q >= 0 && time[q] < t0; q = parent[q])
                    time[q] = now, queue.push_back(q);
                if (q >= 0 && time[q] == t0) taildepth = std::max(depth[q], taildepth);
            }
            for (int q = parent[top]; q >= 0 && depth[q] <= taildepth; q = parent[q])
                time[q] = now, queue.push_back(q);
            hit_u.clear();
        }
        for (const int u: S.nbrs(v)) hits_u[u] = 0;
        return reached;
    }

    // A random source edge that is not realized, or -1.  The list is rebuilt when it runs dry and
    // every 256 calls; entries realized since are dropped as they are drawn.
    int pick_missing() {
        if (++missing_age >= 256) missing.clear(), missing_age = 0;
        for (int pass = 0; pass < 2; pass++) {
            while (!missing.empty()) {
                int i = rng.below((int)missing.size()), e = missing[i];
                if (hits[e] == 0) return e;
                missing[i] = missing.back(), missing.pop_back();
            }
            for (int e = 0; e < (int)S.edges.size(); e++) if (hits[e] == 0) missing.push_back(e);
            if (missing.empty()) return -1;
        }
        return -1;
    }

    // Retract: free the nodes of a random chain that no realized edge needs.  Never loses an edge.
    bool retract_step(double pool) {
        if (nfree >= pool * T.n || S.n == 0) return false;
        int v = rng.below((int)S.n);
        auto &c = chain[v];
        size_t before = c.size();
        if (before <= 1) return false;
        grow_tree(v, rng.pick(c), false, 0, mark_terminals(v, false));
        for (size_t i = before; i--;) if (int q = c[i]; time[q] != now) unassign(q);
        return c.size() < before;
    }

    bool expand_step() { return link_edge<true>(pick_missing()); }

    // tear-up and replace a single chain, taking the best of a small number of candidates
    // built by collecting shortest-paths from neighboring chains to a random root.  The root
    // may be a node of the chain, or a free neighbor thereof -- this approach is largely
    // the minorminer.find_embedding chainlength improvement strategy
    bool steiner_step(double temp) {
        int v = rng.below((int)S.n);
        int old_reached = 0;
        for (const int &w: S.nbrs(v)) old_reached += hits[S.e(w)] > 0;
        size_t old_size = chain[v].size();
        std::vector<int> best;
        int best_reached = -1;
        for (int r = 0; r < params.steiner_roots; r++) {
            int root = rng.pick(chain[v]);
            if (rng.below(2)) {
                auto nb = T.nbrs(root);
                int d = (int)nb.size(), j0 = rng.below(d);
                for (int j = 0; j < d; j++)
                    if (int p = nb[(j0 + j) % d]; owner[p] < 0) { root = p; break; }
            }
            int reached = grow_tree(v, root, true, params.path_depth, mark_terminals(v, true));
            if (reached > best_reached || (reached == best_reached && queue.size() < best.size()))
                best_reached = reached, best = queue;
        }
        int delta = best_reached - old_reached;  // exact: the tree touches best_reached neighbors, no others
        if (delta == 0 ? best.size() > old_size : !accept(delta, temp)) return false;
        ++now;
        for (int q: best) time[q] = now;
        if (best.size() == old_size && std::all_of(best.begin(), best.end(), [&](int q) { return owner[q] == v; }))
            return false;  // the same chain again
        for (size_t i = chain[v].size(); i--;) if (int q = chain[v][i]; time[q] != now) unassign(q);
        for (int q: best) if (owner[q] != v) assign(q, v);
        return true;
    }

    // restore an ownership mapping from a past state
    void load(const std::vector<int> &state) {
        for (auto &c: chain) c.clear();
        std::fill(hits.begin(), hits.end(), 0);
        energy = 0;
        nfree = 0;
        for (int q = 0; q < (int)T.n; q++) {
            nfree += (owner[q] = state[q]) < 0;
            if (owner[q] >= 0)
                pos[q] = (int)chain[state[q]].size(), chain[state[q]].push_back(q);
        }
        for (auto [p, q]: T.edges)
            if (int u = state[p], v = state[q]; u >= 0 && v >= 0 && u != v)
                if (int i = S.edge_id(u, v); i >= 0) energy += (++hits[i])==1;
    }

    static double elapsed(std::chrono::steady_clock::time_point begin) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }

    static double lin(double a, double b, double frac) { return a + (b - a) * frac; }

    void anneal(pssa_result& result) {
        const int target = (int) S.edges.size();
        const phase_budget budget{params.steps ? params.steps : (uint64_t)(params.steps_per_node * T.n), params.timeout};
        int best = energy;
        std::vector<int> best_state = owner;
        uint64_t step = 0;
        //poll for interrupts `check_every` steps if we have an interrupt handler or a timeout
        //otherwise zero it and let it underflow on the first step
        uint64_t check_interrupt = (params.cancelled || params.timeout)?params.check_every:0;
        const double began = elapsed(start);
        double used = began;                    // seconds into the run, as of the last poll
        double frac = 0, temp = temperature(0);
        for (; best < target; step++) {
            frac = budget.progress(step, used);
            if (frac >= 1) break;
            temp = temperature(frac);
            double p_any = lin(params.p_any0, params.p_any1, frac);
            double p_swap = lin(params.p_swap0, params.p_swap1, frac);
            int m = -1;  // path move: 0 retract, 1 expand, 2 steiner, -1 none
            if (path_on) {
                double ps = lin(params.p_steiner0, params.p_steiner1, frac),
                       pe = lin(params.p_expand0, params.p_expand1, frac),
                       pr = lin(params.p_retract0, params.p_retract1, frac), x = rng.uniform();
                m = x < ps ? 2 : x < ps + pe ? 1 : x < ps + pe + pr ? 0 : -1;
                if (target - energy > params.path_gate * target) m = -1;  // too far from a solution
            }
            bool accepted;

            if (m == 2) accepted = steiner_step(temp);
            else if (m == 1) accepted = expand_step();
            else if (m == 0) accepted = retract_step(lin(params.pool0, params.pool1, frac));
            else accepted = rng.uniform() < p_swap ? swap_step(temp) : shift_step(temp, p_any);
            if (m >= 0) ++path_tried[m], path_accepted[m] += accepted;

            if (accepted) {
                ++ result.accepted;
                if (energy > best) best = energy, best_state = owner;            
            }
            if (--check_interrupt == 0) {
                if (params.cancelled && params.cancelled()) { result.stopped = 2; ++step; break; }
                used = elapsed(start);
                if (params.timeout > 0 && used >= params.timeout) { result.stopped = 1; ++step; break; }
                check_interrupt = params.check_every;
            }
        }
        // a schedule that the clock brought to its end ran out of time
        if (!result.stopped && params.timeout > 0 && used >= params.timeout) result.stopped = 1;
        result.annealing_time = elapsed(start) - began;
        result.steps_run = step;
        result.final_temperature = temp;
        if (energy < best) load(best_state);
    }

    
    
    bool shrink_step(int &penalty, double temp) {
        int q = rng.below(T.n), u = owner[q], v = -1;
        if (u < 0 or rng.uniform() >= params.shrink_p_release) {
            v = owner[rng.pick(T.nbrs(q))];
            if (v < 0 or u == v) return false;
        }
        int delta = 0;
        if (u >= 0) delta += 1 - 2*(int)chain[u].size();
        if (v >= 0) delta += 1 + 2*(int)chain[v].size();
        if (delta > 0 && rng.uniform() >= std::exp(-delta / temp)) return false;
        if (u >= 0 && !removable(q)) return false;
        if (delta_move(q, v) < 0) return false;
        move(q, v);
        penalty += delta;
        return true;    
    }
    
    void shrink(pssa_result &result) {
        uint64_t steps = (uint64_t)(params.shrink_steps_per_node * T.n);
        if (params.steps) {
            if (params.steps <= result.steps_run || steps == 0) return;
            steps = std::min(steps, params.steps - result.steps_run);
        }
        const double began = elapsed(start);
        if (params.timeout > 0 && began >= params.timeout) return;      // no time left
        const phase_budget budget{steps, params.timeout > 0 ? params.timeout - began : 0};
        int penalty = 0, best_penalty, optimal_penalty=(int)S.n;
        for (auto c: chain) penalty += (int)(c.size()*c.size());
        best_penalty = penalty;
        std::vector<int> best_state = owner;
        uint64_t step = 0;
        uint64_t check_interrupt = (params.cancelled || params.timeout)?params.check_every:0;
        double used = 0;                        // seconds into this phase, as of the last poll
        const double log_ratio = std::log(params.shrink_t1 / params.shrink_t0);

        for (; penalty > optimal_penalty; step++) {
            double frac = budget.progress(step, used);
            if (frac >= 1) break;
            double temp = params.shrink_t0 * std::exp(log_ratio*frac);
            if (shrink_step(penalty, temp)) {
                ++result.accepted_shrink;
                if (penalty < best_penalty) best_penalty = penalty, best_state = owner;
            }
            if (--check_interrupt == 0) {
                if (params.cancelled && params.cancelled()) { result.stopped = 2; ++step; break; }
                used = elapsed(start) - began;
                if (budget.seconds > 0 && used >= budget.seconds) { result.stopped = 1; ++step; break; }
                check_interrupt = params.check_every;
            }
        }
        if (!result.stopped && budget.seconds > 0 && used >= budget.seconds) result.stopped = 1;
        result.shrink_time = elapsed(start) - began;
        result.shrink_steps_run = step;
        if (penalty > best_penalty) load(best_state);
    }

    void cleanup() {
        for (bool changed = true; changed;) {
            changed = false;
            for (int q=0; q < (int)T.n; q++) {
                if (owner[q] >= 0 && removable(q) && delta_move(q, -1) == 0)
                    unassign(q), changed=true;
            }
        }
    }
    
    template<bool bounded>
    bool link_edge (int e) {
        if (hits[e] > 0) return false;
        auto [u, v] = S.edges[e];
        ++now;
        queue.clear();
        for (int q: chain[u])
        	time[q] = now, parent[q] = -1, queue.push_back(q), depth[q] = 0;
        int hit = -1;
        for (size_t i = 0; i < queue.size() && hit < 0; i++) {
            int q = queue[i];
            for (int p: T.nbrs(q)) {
                if (owner[p] == v) { hit = q; break; }
                if (owner[p] < 0 && time[p] != now) {
                    time[p] = now, parent[p] = q, depth[p] = depth[q] + 1;
                    if (!bounded || depth[p] <= params.path_depth)
                        queue.push_back(p);
                }
            }
        }
        if (hit < 0) return false;
        int length = (depth[hit] + rng.below(2))/2;
        for (int q = hit; q >= 0 && owner[q] < 0; q = parent[q]) assign(q, (length-->0)?v:u);
        return true;
    }

    void relink() { for (int e = 0; e < (int)S.edges.size(); e++) link_edge<false>(e); }
};

}//namespace pssa_embedding

