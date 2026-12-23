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


import unittest
from itertools import combinations

from parameterized import parameterized

from minorminer.utils._clique.chain import chain_nodes
from minorminer.utils._clique.grid import Grid
from minorminer.utils._clique.interchain_bridges import chains_are_adjacent
from minorminer.utils._clique.repair import (
    _bridge_cuts,
    _candidate_fixes,
    _drop_residual,
    _greedy_cover,
    _kept_extensions,
    broken_pairs,
    repair_chains,
)
from minorminer.utils._clique.skeleton import skeleton_chains
from minorminer.utils._clique.windows import CORNERS

from .faulty_zephyr import faulty_zephyr

# Faulty Zephyr instances with m = 4, t = 2 (288 qubits): qubits dropped at 1%, 4% and 7%, then
# couplers among the remaining qubits at 0.5%. Each one breaks skeleton pairs that repair bridges;
# with HEAVY_FAULTS repair also drops a chain.
FAULTY_M, FAULTY_T = 4, 2

LIGHT_FAULTS = (
    [  # dropped qubits
        (1, 4, 0),
        (11, 10, 1),
        (12, 11, 1),
    ],
    [  # dropped couplers
        ((5, 12, 0), (6, 13, 0)),
        ((6, 11, 0), (6, 15, 0)),
        ((7, 14, 0), (9, 14, 0)),
        ((8, 13, 1), (9, 14, 0)),
        ((10, 7, 0), (11, 6, 0)),
        ((10, 9, 1), (11, 10, 0)),
        ((11, 4, 0), (12, 5, 1)),
    ],
)

MEDIUM_FAULTS = (
    [  # dropped qubits
        (0, 15, 0),
        (1, 16, 0),
        (2, 15, 0),
        (3, 10, 0),
        (4, 1, 0),
        (6, 5, 1),
        (7, 12, 0),
        (11, 8, 0),
        (13, 10, 0),
        (14, 3, 1),
        (14, 11, 1),
        (14, 15, 1),
    ],
    [  # dropped couplers
        ((0, 1, 0), (1, 2, 0)),
        ((5, 8, 0), (6, 7, 0)),
        ((6, 5, 0), (6, 7, 0)),
        ((9, 2, 1), (10, 1, 0)),
        ((10, 1, 0), (11, 2, 0)),
        ((10, 5, 1), (10, 7, 1)),
        ((14, 7, 0), (15, 6, 0)),
    ],
)

HEAVY_FAULTS = (
    [  # dropped qubits
        (0, 7, 1),
        (1, 4, 1),
        (2, 13, 0),
        (2, 15, 0),
        (4, 5, 0),
        (4, 13, 0),
        (5, 10, 0),
        (5, 10, 1),
        (5, 12, 1),
        (9, 2, 1),
        (11, 16, 0),
        (13, 8, 0),
        (13, 10, 1),
        (14, 1, 0),
        (14, 5, 1),
        (15, 6, 0),
        (15, 8, 0),
        (15, 16, 0),
        (16, 3, 1),
        (16, 15, 0),
    ],
    [  # dropped couplers
        ((0, 15, 0), (1, 16, 1)),
        ((1, 8, 0), (5, 8, 0)),
        ((1, 10, 0), (2, 9, 1)),
        ((4, 15, 1), (5, 14, 1)),
        ((6, 3, 1), (7, 4, 0)),
        ((14, 15, 1), (15, 16, 1)),
    ],
)

FAULTY_INSTANCES = [
    ("light", LIGHT_FAULTS),
    ("medium", MEDIUM_FAULTS),
    ("heavy", HEAVY_FAULTS),
]


def faulty_grid(faults):
    drop_nodes, drop_edges = faults
    return Grid(faulty_zephyr(FAULTY_M, FAULTY_T, drop_nodes=drop_nodes, drop_edges=drop_edges))


def contact_edges(grid, nodes_a, nodes_b):
    """Every working coupler joining a node of one chain to a node of the other."""
    nodes_b = set(nodes_b)
    return [(a, b) for a in nodes_a for b in grid.neighbors(a) if b in nodes_b]


class TestBrokenPairs(unittest.TestCase):
    def setUp(self):
        self.m, self.t = 3, 2
        self.window = (0, 4 * self.m, 0, 4 * self.m)
        self.perfect = Grid(faulty_zephyr(self.m, self.t))
        self.chains = skeleton_chains(self.perfect, self.window, ("t", "l"))
        self.assertGreaterEqual(len(self.chains), 2)

    @parameterized.expand([(corner,) for corner in CORNERS])
    def test_perfect_grid_has_none(self, corner):
        chains = skeleton_chains(self.perfect, self.window, corner)
        self.assertEqual(broken_pairs(self.perfect, chains), set())

    def test_pair_with_every_contact_dropped_is_broken(self):
        nodes = [chain_nodes(chain) for chain in self.chains]
        contacts = contact_edges(self.perfect, nodes[0], nodes[1])
        g = Grid(faulty_zephyr(self.m, self.t, drop_edges=contacts))
        self.assertEqual(broken_pairs(g, self.chains), {(0, 1)})

    def test_suspect_with_a_surviving_contact_is_not_broken(self):
        nodes = [chain_nodes(chain) for chain in self.chains]
        for i, j in combinations(range(len(nodes)), 2):
            contacts = contact_edges(self.perfect, nodes[i], nodes[j])
            internal = [(a, b) for a, b in contacts if a[0] % 2 != b[0] % 2]
            if len(contacts) >= 2 and internal:
                break
        else:
            self.fail("no chain pair with two contacts, one of them internal")

        a, b = internal[0]
        g = Grid(faulty_zephyr(self.m, self.t, drop_edges=[(a, b)]))
        v, hp = (a, b) if g.is_vertical(a) else (b, a)
        self.assertIn((v, hp), g.missing_internal_couplers)  # (i, j) is a suspect
        self.assertEqual(broken_pairs(g, self.chains), set())


class TestRepairChains(unittest.TestCase):
    def assert_clique_embedding(self, grid, chains, result):
        embedding = result.embedding()
        input_nodes = {node for chain in chains for node in chain_nodes(chain)}
        seen = set()
        for index, nodes in embedding.items():
            self.assertIs(result.chains[index], chains[index])
            self.assertTrue(all(grid.is_present(node) for node in nodes))
            self.assertFalse(nodes & seen)
            seen |= nodes
            self.assertFalse(result.extensions.get(index, frozenset()) & input_nodes)
            # internally connected
            start = next(iter(nodes))
            reached, stack = {start}, [start]
            while stack:
                for nbr in grid.neighbors(stack.pop()):
                    if nbr in nodes and nbr not in reached:
                        reached.add(nbr)
                        stack.append(nbr)
            self.assertEqual(reached, nodes)
        for i, j in combinations(embedding, 2):
            self.assertTrue(chains_are_adjacent(grid, embedding[i], embedding[j]), (i, j))
        # extensions only on survivors, and only chains in a broken pair are dropped
        self.assertLessEqual(set(result.extensions), set(result.chains))
        in_broken_pair = {index for pair in broken_pairs(grid, chains) for index in pair}
        self.assertLessEqual(set(range(len(chains))) - set(result.chains), in_broken_pair)

    def test_perfect_grid_is_unchanged(self):
        g = Grid(faulty_zephyr(3, 2))
        chains = skeleton_chains(g, (0, 12, 0, 12), ("b", "r"))
        result = repair_chains(g, chains)
        self.assertEqual(result.chains, dict(enumerate(chains)))
        self.assertEqual(result.extensions, {})
        self.assert_clique_embedding(g, chains, result)

    @parameterized.expand([("bridging", 2), ("no_bridging", 0)])
    def test_one_broken_pair(self, _name, max_nodes):
        m, t = 3, 2
        perfect = Grid(faulty_zephyr(m, t))
        chains = skeleton_chains(perfect, (0, 12, 0, 12), ("t", "l"))
        nodes = [chain_nodes(chain) for chain in chains]
        g = Grid(faulty_zephyr(m, t, drop_edges=contact_edges(perfect, nodes[0], nodes[1])))

        result = repair_chains(g, chains, max_interchain_bridge_nodes=max_nodes)
        self.assert_clique_embedding(g, chains, result)
        if max_nodes == 0:
            self.assertEqual(set(result.chains), set(range(1, len(chains))))
            self.assertEqual(result.extensions, {})
        else:
            self.assertGreaterEqual(len(result.chains), len(chains) - 1)

    @parameterized.expand(FAULTY_INSTANCES)
    def test_faulty_grid(self, _name, faults):
        g = faulty_grid(faults)
        for window in ((0, 16, 0, 16), (2, 10, 4, 12)):
            for corner in CORNERS:
                chains = skeleton_chains(g, window, corner)
                result = repair_chains(g, chains)
                self.assert_clique_embedding(g, chains, result)

    @parameterized.expand(FAULTY_INSTANCES)
    def test_faulty_grid_exercises_repair(self, name, faults):
        g = faulty_grid(faults)
        broken = bridged = dropped = 0
        for corner in CORNERS:
            chains = skeleton_chains(g, (0, 16, 0, 16), corner)
            result = repair_chains(g, chains)
            broken += len(broken_pairs(g, chains))
            bridged += len(result.extensions)
            dropped += len(chains) - len(result.chains)
        self.assertGreater(broken, 0)
        self.assertGreater(bridged, 0)
        if name == "heavy":
            self.assertGreater(dropped, 0)

    def test_bridge_cuts(self):
        m1, m2 = (1, 2, 0), (3, 2, 0)
        self.assertEqual(
            _bridge_cuts((m1, m2), 4, 7),
            [((m1, 7), (m2, 7)), ((m1, 4), (m2, 7)), ((m1, 4), (m2, 4))],
        )

    def test_greedy_cover_prefers_pairs_per_node(self):
        one_a = (((1, 0, 0), 0),)
        one_c = (((5, 0, 0), 0),)
        three = (((1, 2, 0), 0), ((3, 2, 0), 0), ((5, 2, 0), 0))
        pairs_fixed_by = {
            one_a: frozenset({(0, 1)}),
            one_c: frozenset({(0, 2)}),
            three: frozenset({(0, 1), (0, 2)}),
        }
        chosen, fixed = _greedy_cover(pairs_fixed_by, {(0, 1), (0, 2)})
        self.assertEqual(set(chosen), {one_a, one_c})
        self.assertEqual(fixed, {(0, 1), (0, 2)})

    def test_greedy_cover_matches_full_scan(self):
        # the lazy heap must commit exactly what rescoring every fix at every step commits
        def full_scan(pairs_fixed_by, broken):
            remaining, placed, chosen = set(broken), {}, []
            while True:
                best = None
                for fix in sorted(pairs_fixed_by):
                    covered = len(pairs_fixed_by[fix] & remaining)
                    if not covered or any(placed.get(n, c) != c for n, c in fix):
                        continue
                    score = (covered / len(fix), covered)
                    if best is None or score > best[0]:
                        best = (score, fix)
                if best is None:
                    return chosen, set(broken) - remaining
                for n, c in best[1]:
                    placed[n] = c
                remaining -= pairs_fixed_by[best[1]]
                chosen.append(best[1])

        checked = 0
        for _name, faults in FAULTY_INSTANCES:
            g = faulty_grid(faults)
            for corner in CORNERS:
                chains = skeleton_chains(g, (0, 16, 0, 16), corner)
                broken = broken_pairs(g, chains)
                if not broken:
                    continue
                nodes = [chain_nodes(chain) for chain in chains]
                pairs_fixed_by = _candidate_fixes(g, nodes, broken, 2)
                self.assertEqual(
                    _greedy_cover(pairs_fixed_by, broken), full_scan(pairs_fixed_by, broken)
                )
                checked += 1
        self.assertGreater(checked, 0)

    def test_greedy_cover_never_places_a_node_on_two_chains(self):
        node = (1, 0, 0)
        on_0, on_2 = ((node, 0),), ((node, 2),)
        pairs_fixed_by = {on_0: frozenset({(0, 1)}), on_2: frozenset({(2, 3)})}
        chosen, fixed = _greedy_cover(pairs_fixed_by, {(0, 1), (2, 3)})
        self.assertEqual(len(chosen), 1)
        self.assertEqual(len(fixed), 1)

    def test_one_node_repairs_two_pairs(self):
        # every contact between chain 0 and chains 1 and 2 is cut; one bridge node joins chain 0 to
        # both, so a fix must be credited with both pairs and repair adds that single node
        perfect = Grid(faulty_zephyr(3, 2))
        chains = skeleton_chains(perfect, (0, 12, 0, 12), ("t", "l"))
        nodes = [chain_nodes(chain) for chain in chains]
        cut = [edge for j in (1, 2) for edge in contact_edges(perfect, nodes[0], nodes[j])]
        g = Grid(faulty_zephyr(3, 2, drop_edges=cut))
        self.assertEqual(broken_pairs(g, chains), {(0, 1), (0, 2)})

        result = repair_chains(g, chains)
        self.assert_clique_embedding(g, chains, result)
        self.assertEqual(len(result.chains), len(chains))
        self.assertEqual(sum(map(len, result.extensions.values())), 1)

    def test_greedy_cover_rechecks_stale_scores(self):
        # after one_ab, one_bc repairs only (0, 3), so two_def (3 pairs for 2 nodes) must come
        # first even though one_bc's score before that commit was higher
        one_ab = (((1, 0, 0), 0),)
        one_bc = (((3, 0, 0), 0),)
        two_def = (((5, 0, 0), 4), ((7, 0, 0), 4))
        pairs_fixed_by = {
            one_ab: frozenset({(0, 1), (0, 2)}),
            one_bc: frozenset({(0, 2), (0, 3)}),
            two_def: frozenset({(4, 5), (4, 6), (4, 7)}),
        }
        broken = {(0, 1), (0, 2), (0, 3), (4, 5), (4, 6), (4, 7)}
        chosen, fixed = _greedy_cover(pairs_fixed_by, broken)
        self.assertEqual(chosen, [one_ab, two_def, one_bc])
        self.assertEqual(fixed, broken)

    def test_kept_extensions(self):
        a, b, c, d, e = (1, 0, 0), (3, 0, 0), (5, 0, 0), (7, 0, 0), (9, 0, 0)
        orphan = ((a, 0),)  # its only pair lost chain 1
        orphan_on_both = ((b, 2), (c, 3))  # its only pair lost chain 3
        partly_kept = ((d, 4), (e, 5))  # (4, 6) survives, but chain 5 was dropped
        pairs_fixed_by = {
            orphan: frozenset({(0, 1)}),
            orphan_on_both: frozenset({(2, 3)}),
            partly_kept: frozenset({(4, 5), (4, 6)}),
        }
        kept = _kept_extensions(list(pairs_fixed_by), pairs_fixed_by, {1, 3, 5})
        self.assertEqual(kept, {4: frozenset({d})})

    @parameterized.expand(
        [
            ("none", set(), set()),
            ("star", {(0, 1), (0, 2), (0, 3)}, {0}),
            ("tie_smallest_index", {(2, 3)}, {2}),
            ("two_disjoint", {(0, 1), (2, 3)}, {0, 2}),
        ]
    )
    def test_drop_residual(self, _name, residual, expected):
        self.assertEqual(_drop_residual(residual), expected)
