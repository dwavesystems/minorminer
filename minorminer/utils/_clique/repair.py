# Copyright 2026 D-Wave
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


"""Repair of skeleton chains into a clique embedding.

On an ideal Zephyr every two skeleton chains are adjacent (see :mod:`.skeleton`). On a faulty one
some pairs are not. This module finds those pairs and makes the chains a clique embedding: it
extends chains with interchain bridges where it can, and drops chains where it cannot.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from minorminer.utils._clique.chain import chain_nodes
from minorminer.utils._clique.interchain_bridges import (
    chains_are_adjacent,
    find_interchain_bridges,
)

if TYPE_CHECKING:
    from minorminer.utils._clique.chain import Chain
    from minorminer.utils._clique.grid import Grid, Node


__all__ = ["RepairResult", "broken_pairs", "repair_chains"]

Pair = tuple[int, int]  # chain indices (i, j), i < j
Fix = tuple[tuple["Node", int], ...]  # placements (node, chain index)


class RepairResult(NamedTuple):
    """The outcome of :func:`repair_chains`.

    Attributes:
        chains: The surviving chains, keyed by their index in the input.
        extensions: Bridge nodes added to surviving chains, keyed by chain index. Chains with no
            extension are absent.
    """

    chains: dict[int, Chain]
    extensions: dict[int, frozenset[Node]]

    def embedding(self) -> dict[int, frozenset[Node]]:
        """Return the full node set of every surviving chain.

        Returns:
            ``{chain_index: nodes}``: each chain's own nodes together with its extensions.
        """
        extensions = self.extensions
        return {
            chain_index: frozenset(chain_nodes(chain)).union(extensions.get(chain_index, ()))
            for chain_index, chain in self.chains.items()
        }


def broken_pairs(grid: Grid, chains: Sequence[Chain]) -> set[Pair]:
    """Find the pairs of chains that no working coupler joins.

    In the ideal grid, every two skeleton chains meet at an elbow (see :func:`.el_geometry.elbow`):
    the internal coupler joining one chain's vertical arm to the other's horizontal arm. Only pairs
    whose elbow coupler is missing (see :attr:`.Grid.missing_internal_couplers`) are checked: such
    a pair is a suspect, and it is broken if no coupler of any kind joins the two chains.

    Note:
        This relies on every two chains meeting at an elbow, as skeleton chains do. When other
        kinds of chains are added, this function needs to be updated.

    Args:
        grid: The (possibly faulty) grid.
        chains: Node-disjoint chains.

    Returns:
        The broken pairs ``(i, j)``, ``i < j``, as indices into ``chains``.
    """
    nodes_by_chain = list(map(chain_nodes, chains))
    chain_of = {node: index for index, nodes in enumerate(nodes_by_chain) for node in nodes}

    suspects = set()
    for v, hp in grid.missing_internal_couplers:
        i = chain_of.get(v)
        j = chain_of.get(hp)
        if i is None or j is None or i == j:
            continue
        suspects.add((i, j) if i < j else (j, i))

    return {
        (i, j)
        for i, j in suspects
        if not chains_are_adjacent(grid, nodes_by_chain[i], nodes_by_chain[j])
    }


def repair_chains(
    grid: Grid, chains: Sequence[Chain], max_interchain_bridge_nodes: int = 2
) -> RepairResult:
    """Turn chains into a clique embedding by bridging or dropping their broken pairs.

    The algorithm runs in five steps:

    1. :func:`broken_pairs` finds the broken pairs.
    2. Every bridge of every broken pair is expanded into its fixes, and each fix is tested
       against every broken pair it touches, to record all the pairs it repairs.
    3. Fixes are committed greedily, most newly repaired pairs per added node first, then most
       newly repaired pairs. A fix is skipped if it would place a node already placed on a
       different chain.
    4. The pairs no committed fix repairs are removed by dropping chains: a greedy vertex
       cover, highest residual degree first.
    5. Extensions are kept only from committed fixes that repaired at least one pair of
       surviving chains, and only on surviving chains.

    Every step is deterministic: the same grid and chains give the same result.

    Args:
        grid: The (possibly faulty) grid.
        chains: Node-disjoint, internally connected chains, every two of which meet at an
            internal coupler of the ideal grid, such as skeleton chains.
        max_interchain_bridge_nodes: Maximum number of nodes in one interchain bridge, at most 2.
            ``0`` disables bridging, so every broken pair is resolved by dropping a chain.

    Returns:
        The surviving chains and their extensions. Every surviving chain together with its
        extensions is connected, the extended chains are node-disjoint, and every two of them are
        adjacent.
    """
    broken = broken_pairs(grid, chains)
    if not broken:
        return RepairResult(dict(enumerate(chains)), {})

    nodes_by_chain = list(map(chain_nodes, chains))
    pairs_fixed_by = _candidate_fixes(grid, nodes_by_chain, broken, max_interchain_bridge_nodes)
    chosen, fixed = _greedy_cover(pairs_fixed_by, broken)
    dropped = _drop_residual(broken - fixed)

    return RepairResult(
        {index: chain for index, chain in enumerate(chains) if index not in dropped},
        _kept_extensions(chosen, pairs_fixed_by, dropped),
    )


def _kept_extensions(
    chosen: list[Fix], pairs_fixed_by: dict[Fix, frozenset[Pair]], dropped: set[int]
) -> dict[int, frozenset[Node]]:
    """Return the bridge nodes to keep, by surviving chain.

    A fix whose repaired pairs all lost a chain is discarded, since its nodes would only lengthen
    the survivors; the other fixes keep their nodes on surviving chains.

    Args:
        chosen: The committed fixes.
        pairs_fixed_by: The broken pairs each fix repairs.
        dropped: The indices of the dropped chains.

    Returns:
        The nodes of committed fixes that repaired a pair of surviving chains, on surviving
        chains only.
    """
    extensions = defaultdict(set)
    for fix in chosen:
        # a fix whose repaired pairs all lost a chain only lengthens the survivors
        if all(i in dropped or j in dropped for i, j in pairs_fixed_by[fix]):
            continue
        for node, index in fix:
            if index not in dropped:
                extensions[index].add(node)
    return {index: frozenset(nodes) for index, nodes in extensions.items()}


def _bridge_cuts(bridge: tuple[Node, ...], i: int, j: int) -> list[Fix]:
    """Return every fix of a bridge: one per cut point.

    Args:
        bridge: The bridge's nodes, in path order from chain ``i`` to chain ``j``.
        i: Index of the chain at the bridge's start.
        j: Index of the chain at the bridge's end.

    Returns:
        ``len(bridge) + 1`` fixes; the ``p``-th places ``bridge[:p]`` on chain ``i`` and the rest on
        chain ``j``.
    """
    return [
        tuple((node, i) for node in bridge[:p]) + tuple((node, j) for node in bridge[p:])
        for p in range(len(bridge) + 1)
    ]


def _candidate_fixes(
    grid: Grid,
    nodes_by_chain: list[list[Node]],
    broken: set[Pair],
    max_interchain_bridge_nodes: int,
) -> dict[Fix, frozenset[Pair]]:
    """Find every fix of every broken pair and the broken pairs each one repairs.

    A fix places an interchain bridge's nodes onto the two chains of a broken pair, making them
    adjacent. The pair was not adjacent before, so any new coupler must touch a placed node, and
    only placed nodes are tested. A fix can repair pairs beyond its own when a placed node also
    touches a third chain.

    Args:
        grid: The (possibly faulty) grid.
        nodes_by_chain: The nodes of each chain, by chain index.
        broken: The broken pairs.
        max_interchain_bridge_nodes: Maximum number of nodes in one bridge.

    Returns:
        ``{fix: repaired_pairs}``: every broken pair the fix repairs, always including the one
        it was built for.
    """
    # node -> index of the chain it belongs to
    chain_of = {node: index for index, nodes in enumerate(nodes_by_chain) for node in nodes}
    used = set(chain_of)

    pairs_fixed_by = {}
    for i, j in sorted(broken):
        bridges = find_interchain_bridges(
            grid, nodes_by_chain[i], nodes_by_chain[j], used, max_interchain_bridge_nodes
        )
        for bridge in bridges:
            for fix in _bridge_cuts(bridge, i, j):
                if fix in pairs_fixed_by:
                    continue
                # find every broken pair a single fix repairs
                # by looking at the neighbors of each node the fix adds
                placed_on = dict(fix)
                repaired = set()
                for node, index in fix:
                    for nbr in grid.neighbors(node):
                        other = chain_of.get(nbr)
                        if other is None:
                            other = placed_on.get(nbr)
                        if other is None or other == index:
                            continue
                        pair = (index, other) if index < other else (other, index)
                        if pair in broken:
                            repaired.add(pair)
                pairs_fixed_by[fix] = frozenset(repaired)
    return pairs_fixed_by


def _greedy_cover(
    pairs_fixed_by: dict[Fix, frozenset[Pair]], broken: set[Pair]
) -> tuple[list[Fix], set[Pair]]:
    """Commit fixes greedily until no consistent fix repairs a remaining broken pair.

    Each step commits the fix with the most newly repaired pairs per added node, ties going to
    the most newly repaired pairs and then to the smallest fix in sort order. A fix is
    inconsistent, and skipped, if it places a node already placed on a different chain. A fix
    that becomes inconsistent or stops repairing anything new stays so, and is pruned.

    Args:
        pairs_fixed_by: Every candidate fix and the broken pairs it repairs.
        broken: The broken pairs.

    Returns:
        ``(chosen, fixed)``: the committed fixes in commit order, and the pairs they repair.
    """
    remaining = set(broken)
    placed: dict[Node, int] = {}
    chosen = []

    def heap_key(fix: Fix) -> tuple[float, int, Fix] | None:
        # smallest key = best fix; None = inconsistent or repairs nothing new
        covered = len(pairs_fixed_by[fix] & remaining)
        if not covered or any(placed.get(node, index) != index for node, index in fix):
            return None
        return (-covered / len(fix), -covered, fix)

    # Lazy greedy: a stored key is a lower bound on the fix's current key, because remaining only
    # shrinks and placed only grows. So recompute only the popped fix: if its fresh key still
    # beats every stored key, it is the best fix overall; otherwise push it back.
    heap = [key for key in map(heap_key, pairs_fixed_by) if key is not None]
    heapq.heapify(heap)
    while remaining and heap:
        stored = heapq.heappop(heap)
        fresh = heap_key(stored[2])
        if fresh is None:
            continue
        if fresh != stored and heap and heap[0] < fresh:
            heapq.heappush(heap, fresh)
            continue
        fix = fresh[2]
        for node, index in fix:
            placed[node] = index
        remaining -= pairs_fixed_by[fix]
        chosen.append(fix)
    return chosen, set(broken) - remaining


def _drop_residual(residual: set[Pair]) -> set[int]:
    """Choose chains to drop so that no residual broken pair survives.

    Greedy vertex cover: repeatedly drop the chain in the most remaining pairs, ties going to the
    smallest index.

    Args:
        residual: The broken pairs no committed fix repairs.

    Returns:
        The indices of the chains to drop.
    """
    remaining = set(residual)
    dropped = set()
    while remaining:
        degree = defaultdict(int)
        for i, j in remaining:
            degree[i] += 1
            degree[j] += 1
        victim = max(degree, key=lambda index: (degree[index], -index))
        dropped.add(victim)
        # victim is in at least one remaining pair (it has degree >= 1), so remaining shrinks
        remaining = {pair for pair in remaining if victim not in pair}
    return dropped
