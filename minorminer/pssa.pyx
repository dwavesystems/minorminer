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

High-level Algorithm Description
=================================

This is a very rough description of the heuristic more properly described in
[1], and most accurately described by the source code.

The overall framework is defined by three graphs: the source graph :math:`S`,
the target graph :math:`T`, and a guide graph :math:`G` which is a subgraph of
:math:`T`.

Our implementation initializes with a random assignment from source to target
nodes, and grows these chains along the guide graph.  Then, there is a simulated
annealing process whereby the energy is defined by the number of edges realized
by the embedding.  Two varieties of "move" are made: swaps, and shifts.

* the swap move interchanges the chains associated with two source nodes
* the shift move picks a target node adjacent to a chain, and adds it to the
  chain if unoccupied, or steals it from another chain if that would not empty
  or disconnect that other chain.

In the shift move, guide edges are preferred earlier in the anneal according to
the default parameters.

The temperature falls geometrically from ``t0`` to ``t1``, over a
schedule set by a number of steps, by a time limit, or by both (see ``timeout``).

The algorithm described in [1] includes a cleanup phase wherein unneccessary 
target nodes are removed and unrealzied edges are attempted.  We also implement
an annealing "shrink" phase where target nodes can be interchanged between
adjacent chains, and with some probability, discarded instead.

[1] https://arxiv.org/pdf/2004.03819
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
        double p_swap0
        double p_swap1
        double t0
        double t1
        cbool terminal_search
        uint64_t seed
        vector[vector[int]] target_partition
        cbool forest_guide
        double timeout
        uint64_t check_every
        cbool (*cancelled)() noexcept nogil
        cbool shrink_phase
        uint64_t shrink_steps_per_node
        double shrink_t0
        double shrink_t1
        double shrink_p_release
        double p_retract0
        double p_retract1
        double p_expand0
        double p_expand1
        double p_steiner0
        double p_steiner1
        double pool0
        double pool1
        int path_depth
        int steiner_roots
        double path_gate

    cdef cppclass pssa_result:
        cbool success
        vector[vector[int]] chain
        int embedded
        int target
        int anneal_best
        uint64_t steps_run
        uint64_t accepted
        int stopped
        double annealing_time
        double final_temperature
        double shrink_time
        uint64_t accepted_shrink
        uint64_t shrink_steps_run
        uint64_t path_tried[3]
        uint64_t path_accepted[3]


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
        nodes = dict.fromkeys(v for e in edges if e[0] != e[1] for v in e)
        isolated = [v for v in G if v not in nodes]
    else:
        edges = list(G)
        nodes = dict.fromkeys(v for e in edges if e[0] != e[1] for v in e)
        isolated = list(dict.fromkeys(v for u, v in edges if u not in nodes))
    labels = list(nodes)
    edges = [e for e in edges if e[0] != e[1]]
    index = {v: i for i, v in enumerate(labels)}
    return labels, index, isolated, [(index[e[0]], index[e[1]]) for e in edges]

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
                   temp=(1, 0.05), degree_weighted=True, p_any=(0.095, 0.487), 
                   p_swap=(0.25, 0.5), terminal_search=True, forest_guide=False, timeout=None,
                   shrink_phase=True, shrink_steps_per_node=100, shrink_temp=(160, 2),
                   shrink_p_release=.3, p_retract=(0.05, 0.05), p_expand=(0.05, 0.05),
                   p_steiner=(0.02, 0.02), pool=(0.15, 0.15), path_depth=4, steiner_roots=3,
                   path_gate=0.02, return_faulty=False, return_info=False):
    """Find a minor embedding of ``S`` in ``T`` by swap-shift annealing.

    https://arxiv.org/pdf/2004.03819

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

        p_swap (tuple, optional, default=(0.25, 0.5)):
            Probability that a swap move is attempted (otherwise, do a shift),
            at the start and end of annealing.

        terminal_search (bool, optional, default=True):
            Run the final cleanup and relink step.

        shrink_phase (bool, optional, default=True):
            Once every source edge is realized, reduce the chain lengths by
            annealing on the sum of squared chain lengths, never losing an
            edge. The phase ends at the first of its step budget
            (``shrink_steps_per_node``, limited to what is left of ``steps``) and
            the time left of ``timeout``; its schedule follows whichever of the two
            is further along. If ``steps`` is set and ``shrink_steps_per_node``
            is zero there is no shrink phase; if ``steps`` is None and
            ``shrink_steps_per_node`` is zero, the schedule is stretched over the
            time left. A run that ended at the timeout or on a keyboard
            interrupt before solving is not shrunk (it still gets the terminal
            search).

        shrink_steps_per_node (int, optional, default=100):
            Shrink steps per target node.

        shrink_temp (tuple, optional, default=(160, 2)):
            Temperature at the start of the shrink phase.

        shrink_p_release (double, optional, default=.3):
            Probability that a target node is discarded from a chain

        forest_guide (bool, optional, default=False):
            Use a random spanning forest of each part as the guide; if False,
            use every coupler inside a part.

        timeout (float, optional, default=None):
            Wall-clock limit in seconds, counted from the start of the run; None or 0
            means no limit. The cooling schedule follows whichever is further along,
            the fraction of the steps taken or the fraction of the timeout used:

            * with a timeout and ``steps_per_node=0`` (and ``steps`` None), the
              schedule is stretched over the whole timeout. It then depends on the
              speed of the machine and not only on the number of steps taken;
            * with a timeout and a step count, a run whose steps do not fit cools
              faster and ends cold at the deadline;
            * with a step count alone, the schedule depends on the steps only.

            A run that reaches the deadline reports ``info["stopped"] == "timeout"``;
            the final cleanup and relink still run, so it can still solve. The
            clock is read every 4096 steps. Ctrl-C also stops the run, but without
            the final step; as in :func:`minorminer.find_embedding`, the interrupt
            is consumed and the best embedding so far is returned
            (``info["stopped"]`` is ``"interrupt"``).

        p_retract (tuple, optional, default=(0.05, 0.05)):
            Probability that a step is a *retract* move, at the start and end of
            annealing (linear in between): a random chain frees the nodes that no
            realized source edge needs. It never loses an edge. This creates the
            pool of free target nodes that *expand* and *steiner* work with, and
            it is skipped while the free fraction is at least ``pool``. The three
            path moves are on by default; set all three probabilities to 0 to
            turn them off.

        p_expand (tuple, optional, default=(0.05, 0.05)):
            Probability that a step is an *expand* move: the two chains of a
            random unrealized source edge are joined through at most
            ``path_depth`` free target nodes, the path split between them. It
            never loses an edge.

        p_steiner (tuple, optional, default=(0.02, 0.02)):
            Probability that a step is a *steiner* move: a random chain is
            rebuilt from its own nodes and free nodes as the smallest of
            ``steiner_roots`` shortest-path trees that touch its source
            neighbors. It is accepted if it touches more neighbors than the
            chain realizes now, or as many with no more nodes, and otherwise by
            the usual annealing rule.  This is similar to the chainlength
            improvement move of :func:`minorminer.find_embedding`.

        pool (tuple, optional, default=(0.15, 0.15)):
            Free fraction of the target nodes, at the start and end of annealing,
            above which *retract* is skipped.

        path_depth (int, optional, default=4):
            Most free nodes on an *expand* path or a *steiner* branch.

        steiner_roots (int, optional, default=3):
            Number of candidate roots tried by each *steiner* move.

        path_gate (float, optional, default=0.02):
            The path moves are only tried while the source edges still unrealized
            are at most this fraction of all source edges, so a small value
            keeps them for the end game. A gate of 1 never closes. In short
            benchmarks on dense Chimera sources the small default found
            embeddings in the least time.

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
        ValueError: If ``partition`` is not a partition of the nodes of ``T``,
            ``timeout`` is negative, or the path move parameters are out of range
            (probabilities and ``path`` in [0, 1], each end's path move
            probabilities summing to at most 1, ``path_depth`` and
            ``steiner_roots`` positive, ``path_gate`` nonnegative).
    """
    cdef pssa_parameters params
    cdef vector[pair[int, int]] edges_S, edges_T
    cdef pssa_result result
    cdef int n_S, n_T

    S_labels, _, S_isolated, es = _as_graph(S)
    T_labels, T_index, T_isolated, et = _as_graph(T)
    n_S, n_T = len(S_labels), len(T_labels)
    edges_S = es
    edges_T = et

    if partition is None:
        try:
            partition = topology_partition(T)
        except (ValueError, AttributeError, KeyError):
            partition = [T_labels]
    omit = {*T_isolated}
    try:
        params.target_partition = [
            [T_index[q] for q in part if q not in omit]
            for part in partition
        ]
    except KeyError as e:
        raise ValueError(f"partition contains {e.args[0]!r}, which is not a node of T") from None

    params.degree_weighted = degree_weighted
    params.steps = 0 if steps is None else steps
    params.steps_per_node = int(steps_per_node)
    params.p_any0, params.p_any1 = p_any
    params.p_swap0, params.p_swap1 = p_swap
    params.t0, params.t1 = temp
    params.terminal_search = terminal_search
    params.forest_guide = forest_guide
    params.seed = random.getrandbits(64) if random_seed is None else random_seed
    if timeout is not None and not timeout >= 0:
        raise ValueError("timeout must be non-negative or None")
    params.timeout = 0 if timeout is None else timeout
    params.cancelled = _interrupted
    params.shrink_phase = shrink_phase
    params.shrink_steps_per_node = shrink_steps_per_node
    params.shrink_t0, params.shrink_t1 = shrink_temp
    params.shrink_p_release = shrink_p_release
    params.p_retract0, params.p_retract1 = p_retract
    params.p_expand0, params.p_expand1 = p_expand
    params.p_steiner0, params.p_steiner1 = p_steiner
    params.pool0, params.pool1 = pool
    params.path_depth = path_depth
    params.steiner_roots = steiner_roots
    params.path_gate = path_gate

    with nogil:
        result = pssa_run(n_S, edges_S, n_T, edges_T, params)

    emb = {}
    if result.success or return_faulty:
        emb = {S_labels[v]: [T_labels[q] for q in result.chain[v]] for v in range(n_S)}
        if S_isolated:
            footprint = dict.fromkeys(q for chain in emb.values() for q in chain)
            T_isolated.extend(q for q in T_labels if q not in footprint)
            result.success &= len(S_isolated) <= len(T_isolated)
            if return_faulty or result.success:
                for s, t in zip(S_isolated, T_isolated):
                    emb[s] = [t]
            else:
                emb.clear()

    if not (return_faulty or return_info):
        return emb
    out = (emb,)

    if return_faulty:
        out += (bool(result.success),)
    if return_info:
        out += ({"embedded": result.embedded, "target": result.target,
                 "anneal_best": result.anneal_best, "steps_run": result.steps_run,
                 "accepted": result.accepted,
                 "stopped": (None, "timeout", "interrupt")[result.stopped],
                 "final_temperature": result.final_temperature,
                 "annealing_time": result.annealing_time,  "shrink_time": result.shrink_time, 
                 "accepted_shrink": result.accepted_shrink,
                 "shrink_steps_run": result.shrink_steps_run,
                 # (proposed, accepted) for each path move
                 "path_moves": {name: (result.path_tried[i], result.path_accepted[i])
                                for i, name in enumerate(("retract", "expand", "steiner"))},},)
    return out
