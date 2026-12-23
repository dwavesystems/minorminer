# Copyright 2026 D-Wave Inc.
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

# cython: language_level=3
"""Minor embedding by probabilistic swap-shift annealing (PSSA).

Every target node starts in some chain. A *guide*, a subgraph of the target
graph ``T`` made of a random spanning forest of each part of a partition of
``T``, tells the initial placement and the shifts which way to grow chains.
Simulated annealing then shifts single target nodes between neighboring chains
and swaps whole chains, maximizing the number of source edges that are realized;
a final cleanup frees unneeded target nodes and links any missing edges.
"""

from libc.stdint cimport uint64_t
from libcpp cimport bool as cbool
from libcpp.utility cimport pair
from libcpp.vector cimport vector

import random

cdef extern from "Python.h":
    int PyErr_CheckSignals()
    void PyErr_Clear()


cdef cbool _interrupted() noexcept nogil:
    # polled from the annealing loop: true once Ctrl-C was pressed (the interrupt is consumed,
    # as in minorminer.find_embedding, which returns the best embedding found so far)
    with gil:
        if PyErr_CheckSignals() != 0:
            PyErr_Clear()
            return True
    return False


cdef extern from "../include/pssa/pssa.hpp" namespace "pssa_embedding" nogil:
    cdef cppclass pssa_parameters:
        cbool degree_weighted
        uint64_t steps
        uint64_t steps_per_node
        double p_any0
        double p_any1
        double t0
        double t1
        double decay
        cbool terminal_search
        uint64_t seed
        vector[vector[int]] target_partition
        cbool forest_guide
        double timeout
        uint64_t check_every
        cbool (*cancelled)() noexcept nogil

    cdef cppclass pssa_result:
        cbool success
        vector[vector[int]] chain
        int embedded
        int target
        int anneal_best
        uint64_t steps_run
        uint64_t accepted
        int stopped

# The annealer holds references to its graphs and parameters and none of these types can be
# copied, so one small function owns them for the duration of a run.
cdef extern from *:
    """
    namespace pssa_embedding {
    inline pssa_result pssa_run(int nS, const std::vector<std::pair<int, int>> &eS,
                                int nT, const std::vector<std::pair<int, int>> &eT,
                                const pssa_parameters &p) {
        graph S(nS, eS), T(nT, eT);
        return embedder(S, T, p).run();
    }
    }
    """
    pssa_result pssa_run "pssa_embedding::pssa_run"(
            int, const vector[pair[int, int]]&, int, const vector[pair[int, int]]&,
            const pssa_parameters&) except + nogil


def _as_graph(G):
    """Return (labels, index, edges) for a NetworkX graph or an iterable of edges."""
    if hasattr(G, "nodes") and hasattr(G, "edges"):
        labels = list(G.nodes)
        edges = G.edges
    else:
        edges = list(G)
        labels = list(dict.fromkeys(v for e in edges for v in e))
    index = {v: i for i, v in enumerate(labels)}
    return labels, index, [(index[e[0]], index[e[1]]) for e in edges]

def topology_partition(T):
    """Partition the qubits of a hardware graph graph by orientation.

    This is used to provide "guide lines" for the pssa algorithm, inducing it
    to consider odd and external edges for its "shift" moves.

    Args:
        T (NetworkX Graph):
            A graph produced by :func:`dwave.graphs.chimera_graph`,
            :func:`dwave.graphs.pegasus_graph` or :func:`dwave.graphs.zephyr_graph`
            (possibly with nodes or edges removed). The family, shape and
            labeling are read from ``T.graph``.

    Returns:
        list[list]: Two lists of nodes of ``T``, the qubits of orientation 0 and 1.

    Raises:
        ValueError: If ``T`` is not a recognized Chimera, Pegasus or Zephyr graph.
    """
    import dwave.graphs as dg

    family = T.graph.get("family")
    labels = T.graph.get("labels")
    if family == "chimera":
        m, n, t = T.graph["rows"], T.graph["columns"], T.graph["tile"]
        if labels == "coordinate":      # (i, j, u, k)
            part = lambda q: q[2]
        elif labels == "int":
            to_coord = dg.chimera_coordinates(m, n, t).linear_to_chimera
            part = lambda q: to_coord(q)[2]
        else:
            raise ValueError(f"unsupported chimera labeling {labels!r}")
    elif family == "pegasus":
        m = T.graph["rows"]
        if labels == "coordinate":      # (u, w, k, z)
            part = lambda q: q[0]
        elif labels == "nice":          # (t, y, x, u, k)
            part = lambda q: q[3]
        elif labels == "int":
            to_coord = dg.pegasus_coordinates(m).linear_to_pegasus
            part = lambda q: to_coord(q)[0]
        else:
            raise ValueError(f"unsupported pegasus labeling {labels!r}")
    elif family == "zephyr":
        m, t = T.graph["rows"], T.graph["tile"]
        if labels == "coordinate":      # (u, w, k, j, z)
            part = lambda q: q[0]
        elif labels == "int":
            to_coord = dg.zephyr_coordinates(m, t).linear_to_zephyr
            part = lambda q: to_coord(q)[0]
        else:
            raise ValueError(f"unsupported zephyr labeling {labels!r}")
    else:
        raise ValueError("T is not a Chimera, Pegasus or Zephyr graph from dwave.graphs "
                         f"(T.graph['family'] is {family!r})")

    partition = [[], []]
    for q in T:
        partition[part(q)].append(q)
    return partition

def find_embedding(S, T, *, partition=None, random_seed=None, steps=None, steps_per_node=500,
                   t0=0.5, t1=0.125, decay=0.3, degree_weighted=True, p_any=(0.095, 0.487),
                   terminal_search=True, forest_guide=True, timeout=None, return_faulty=False, return_info=False):
    """Find a minor embedding of ``S`` in ``T`` by swap-shift annealing.

    Args:
        S (NetworkX Graph or iterable of edges):
            The source graph. Isolated nodes are only seen if ``S`` is a graph.

        T (NetworkX Graph or iterable of edges):
            The target graph.

        partition (iterable of iterables, optional):
            A partition of the nodes of ``T`` into parts. The guide only uses
            couplers inside a part. If None, :func:`topology_partition` is used
            for a Chimera, Pegasus or Zephyr graph from :mod:`dwave.graphs`, and
            otherwise all of ``T`` is a single part.

        random_seed (int, optional):
            Seed for the random number generator; drawn at random if None.

        steps (int, optional):
            Annealing steps. Defaults to ``steps_per_node * T.number_of_nodes()``.
            The shrink phase shares them: it gets what the annealing leaves.

        steps_per_node (int, optional, default=500):
            Annealing steps per target node, used when ``steps`` is None. Zero
            (with ``steps`` None) means no step limit: the schedule is then
            stretched over ``timeout``, which must be positive.

        temp (tuple, optional, default=(1.0, 0.05)):
            Temperatures at the start and end of annealing, in units of edges.

        degree_weighted (bool, optional, default=True):
            Bias shifts toward taking nodes from chains that are long relative
            to their source degree.

        p_any (tuple, optional, default=(0.095, 0.487)):
            Probability that a shift may go to any neighbor in ``T`` rather
            than along the guide, at the start and end of annealing.

        terminal_search (bool, optional, default=True):
            Run the final cleanup and relink step.

        forest_guide (bool, optional, default=True):
            Use a random spanning forest of each part as the guide; if False,
            use every coupler inside a part.

        timeout (float, optional, default=None):
            Wall-clock limit in seconds, counted from the start of the run; None or 0
            means no limit. Annealing stops at the deadline, possibly still hot (the
            schedule does not yet adapt to the limit); the final cleanup and relink
            still run, so a run stopped by the clock can finish. Ctrl-C also stops
            the run, but without the final step; as in
            :func:`minorminer.find_embedding`, the interrupt is consumed and the
            best embedding so far is returned (``info["stopped"]`` is ``"interrupt"``).

        return_faulty (bool, optional, default=False):
            Return the chains even when some source edges are not realized,
            as a 2-tuple ``(chains, success)``.

        return_info (bool, optional, default=False):
            Append a dict of run statistics to the return value, with keys
            ``"embedded"`` and ``"target"`` (source edges realized, and in total),
            ``"anneal_best"`` (edges realized by the annealing alone),
            ``"steps_run"`` and ``"accepted"`` (annealing steps taken and accepted),
            ``"final_temperature"`` (the temperature of the last annealing step),
            ``"annealing_time"`` and ``"shrink_time"`` (seconds),
            ``"shrink_steps_run"`` and ``"accepted_shrink"``, ``"stopped"`` (None,
            ``"timeout"`` or ``"interrupt"``), and ``"path_moves"`` (a
            ``(proposed, accepted)`` pair for each of ``"retract"``,
            ``"expand"`` and ``"steiner"``).

    Returns:
        dict: ``{source node: [target nodes]}`` if an embedding was found, else
        an empty dict. With ``return_faulty`` or ``return_info`` a tuple
        ``(chains, [success], [info])`` holding the requested extras in that order.

    Raises:
        ValueError: If ``partition`` is not a partition of the nodes of ``T``, or
            ``timeout`` is negative.
    """
    cdef pssa_parameters params
    cdef vector[pair[int, int]] edges_S, edges_T
    cdef pssa_result result
    cdef int n_S, n_T

    S_labels, _, es = _as_graph(S)
    T_labels, T_index, et = _as_graph(T)
    n_S, n_T = len(S_labels), len(T_labels)
    edges_S = es
    edges_T = et

    if partition is None:
        try:
            partition = topology_partition(T)
        except (ValueError, AttributeError, KeyError):
            partition = [T_labels]
    try:
        params.target_partition = [[T_index[q] for q in part] for part in partition]
    except KeyError as e:
        raise ValueError(f"partition contains {e.args[0]!r}, which is not a node of T") from None

    params.degree_weighted = degree_weighted
    params.steps = 0 if steps is None else steps
    params.steps_per_node = int(steps_per_node)
    params.p_any0, params.p_any1 = p_any
    params.t0 = t0
    params.t1 = t1
    params.decay = decay
    params.terminal_search = terminal_search
    params.forest_guide = forest_guide
    params.seed = random.getrandbits(64) if random_seed is None else random_seed
    if timeout is not None and not timeout >= 0:
        raise ValueError("timeout must be non-negative or None")
    params.timeout = 0 if timeout is None else timeout
    params.cancelled = _interrupted

    with nogil:
        result = pssa_run(n_S, edges_S, n_T, edges_T, params)

    chains = {}
    if result.success or return_faulty:
        chains = {S_labels[v]: [T_labels[q] for q in result.chain[v]] for v in range(n_S)}

    if not (return_faulty or return_info):
        return chains
    out = (chains,)
    if return_faulty:
        out += (bool(result.success),)
    if return_info:
        out += ({"embedded": result.embedded, "target": result.target,
                 "anneal_best": result.anneal_best, "steps_run": result.steps_run,
                 "accepted": result.accepted,
                 "stopped": (None, "timeout", "interrupt")[result.stopped]},)
    return out
