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

#include<span>
#include<functional>


namespace pssa_embedding {

class graph {
  public:
    const size_t n = 0;
    const std::vector<std::pair<int, int>> edges;
  private:
    std::vector<int> adj, eid;
    std::vector<int *> off;
    bool dense;
   
    static std::vector<std::pair<int, int>> normalize(std::vector<std::pair<int, int>> e) {
        //ensure input graph is simple
        std::erase_if(e, [](auto& p) { return p.first == p.second; });
        for (auto &[u, v]: e) if (u > v) std::swap(u, v);
        std::sort(e.begin(), e.end());
        e.erase(std::unique(e.begin(), e.end()), e.end());
        return e;
    }

 public:
    graph(graph &) = delete;
    graph(graph &&g) : n(g.n), edges(std::move(g.edges)), adj(std::move(g.adj)), eid(std::move(g.eid)), off(std::move(g.off)), dense(g.dense) {}
    graph(int n_, const std::vector<std::pair<int, int>> &e) : n(static_cast<size_t>(n_)), edges(std::move(normalize(e))) {
        //compute offset endpoints
        adj.resize(2*edges.size());
        int *zero = adj.data();
        off.assign(n + 1, zero);
        for (auto [u, v] : edges) ++off[u], ++off[v];
        int t=0; for (auto &x : off) x=zero+(t+=(x-zero));

        //use dense logic if we have more than 1/8 edge density
        dense = edges.size() > ((n*n-n+15)>>4);
        dense = false;
        if (dense)
            eid.assign((n*n-n)>>1, -1);
        else
            eid.resize(2*edges.size());

        //fill in adj, decrementing endpoints to starts
        t=0;
        for (auto [u, v] : edges) {
            adj[--off[u]-zero]=v;
            adj[--off[v]-zero]=u;
            if (dense)
                eid[((v*v-v)>>1) + u] = t++;
            else
                eid[off[u]-zero] = eid[off[v]-zero] = t++;
        }
    }

    int degree(int u) const { return off[u + 1] - off[u]; }
  public:
    std::span<const int> nbrs(int u) const { return {off[u], off[u+1]}; }
    std::span<const int> eids(int u) const {
        return {eid.data() + (off[u] - adj.data()), eid.data() + (off[u+1] - adj.data())};
    }
    const int e(const int &v) const { return eid[&v - adj.data()]; }
    int edge_id(int u, int v) const {
        if (u == v) return -1;
        if (dense) {
            if (u > v) std::swap(u, v);
            return eid[((v*v-v)>>1) + u];
        } else {
            if (degree(u) > degree(v)) std::swap(u, v);
            int *w = (degree(u) < 16)
                ?std::find(off[u], off[u+1], v)
                :std::lower_bound(off[u], off[u+1], v, std::greater<int>());
            if (w < off[u+1] && *w == v) return eid[w-adj.data()];
            return -1;
        }
    }
};


}//namespace pssa_embedding


