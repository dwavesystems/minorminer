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

"""Smoke tests for minorminer.pssa."""

import _thread
import threading
import time
import unittest

import dwave.graphs
import networkx as nx

from minorminer import pssa
from minorminer.utils import verify_embedding


def topologies():
    """Small graphs of each supported family and labeling."""
    return {
        "chimera int": dwave.graphs.chimera_graph(4),
        "chimera coordinate": dwave.graphs.chimera_graph(3, 5, 3, coordinates=True),
        "pegasus int": dwave.graphs.pegasus_graph(3),
        "pegasus coordinate": dwave.graphs.pegasus_graph(3, coordinates=True),
        "pegasus nice": dwave.graphs.pegasus_graph(3, nice_coordinates=True),
        "zephyr int": dwave.graphs.zephyr_graph(2),
        "zephyr coordinate": dwave.graphs.zephyr_graph(2, 3, coordinates=True),
    }


class TestTopologyPartition(unittest.TestCase):
    def check_partition(self, T, partition):
        self.assertEqual(len(partition), 2)
        flat = [q for part in partition for q in part]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), set(T))
        for part in partition:
            self.assertGreater(len(part), 0)
            # every part is held together by couplers inside it
            self.assertGreater(T.subgraph(part).number_of_edges(), 0)

    def test_families_and_labelings(self):
        for name, T in topologies().items():
            with self.subTest(name):
                self.check_partition(T, pssa.topology_partition(T))

    def test_faulty(self):
        for name, T in topologies().items():
            with self.subTest(name):
                T = T.copy()
                T.remove_nodes_from(list(T)[::7])
                self.check_partition(T, pssa.topology_partition(T))

    def test_orientation_is_the_first_coordinate(self):
        T = dwave.graphs.zephyr_graph(2, coordinates=True)
        A, B = pssa.topology_partition(T)
        self.assertEqual({q[0] for q in A}, {0})
        self.assertEqual({q[0] for q in B}, {1})

    def test_unrecognized(self):
        with self.assertRaises(ValueError):
            pssa.topology_partition(nx.path_graph(4))


class TestFindEmbedding(unittest.TestCase):
    def test_families_and_labelings(self):
        S = nx.complete_graph(5)
        for name, T in topologies().items():
            with self.subTest(name):
                emb = pssa.find_embedding(S, T, random_seed=1)
                self.assertEqual(set(emb), set(S))
                self.assertTrue(verify_embedding(emb, S, T))

    def test_sparse_source(self):
        S = nx.random_regular_graph(3, 16, seed=2)
        T = dwave.graphs.pegasus_graph(4)
        emb = pssa.find_embedding(S, T, random_seed=1)
        self.assertTrue(verify_embedding(emb, S, T))

    def test_default_partition_for_other_targets(self):
        T = nx.grid_2d_graph(8, 8)
        S = nx.cycle_graph(10)
        emb = pssa.find_embedding(S, T, random_seed=1)
        self.assertTrue(verify_embedding(emb, S, T))

    def test_edge_lists(self):
        S = [("a", "b"), ("b", "c"), ("c", "a")]
        T = [(i, i + 1) for i in range(5)] + [(0, 5)]
        emb = pssa.find_embedding(S, T, random_seed=1, partition=[range(6)])
        self.assertTrue(verify_embedding(emb, S, T))

    def test_isolated_source_node(self):
        S = nx.path_graph(3)
        S.add_node(99)
        emb = pssa.find_embedding(S, dwave.graphs.chimera_graph(2), random_seed=1)
        self.assertEqual(set(emb), set(S))
        self.assertGreater(len(emb[99]), 0)

    def test_seed_is_deterministic(self):
        S = nx.random_regular_graph(3, 12, seed=3)
        T = dwave.graphs.chimera_graph(4)
        self.assertEqual(pssa.find_embedding(S, T, random_seed=7),
                         pssa.find_embedding(S, T, random_seed=7))

    def test_both_guides(self):
        S, T = nx.complete_graph(5), dwave.graphs.chimera_graph(4)
        for forest in (True, False):
            with self.subTest(forest_guide=forest):
                emb = pssa.find_embedding(S, T, random_seed=1, forest_guide=forest)
                self.assertTrue(verify_embedding(emb, S, T))

    def test_return_faulty_and_info(self):
        S, T = nx.complete_graph(8), nx.path_graph(10)     # not embeddable
        self.assertEqual(pssa.find_embedding(S, T, random_seed=1, steps=2000), {})
        chains, ok, info = pssa.find_embedding(S, T, random_seed=1, steps=2000,
                                               return_faulty=True, return_info=True)
        self.assertFalse(ok)
        self.assertEqual(set(chains), set(S))
        self.assertLess(info["embedded"], info["target"])
        self.assertEqual(info["target"], S.number_of_edges())
        self.assertEqual(info["steps_run"], 2000)
        self.assertEqual(set(info), {"embedded", "target", "anneal_best", "steps_run", "accepted", "stopped",
                                     "final_temperature", "annealing_time", "shrink_time", "accepted_shrink",
                                     "shrink_steps_run", "path_moves"})

    def test_bad_partitions(self):
        S, T = nx.path_graph(3), nx.path_graph(6)
        for name, partition in {"missing node": [[0, 1, 2], [3, 4]],
                                "repeated node": [[0, 1, 2, 3], [3, 4, 5]],
                                "unknown node": [[0, 1, 2], [3, 4, 5, 6]]}.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    pssa.find_embedding(S, T, partition=partition)

    def test_source_larger_than_target(self):
        with self.assertRaises(ValueError):
            pssa.find_embedding(nx.path_graph(5), nx.path_graph(3))


class TestTimeoutAndInterrupt(unittest.TestCase):
    # a source that does not fit, with far more steps than any test waits for
    S, T = nx.complete_graph(30), dwave.graphs.chimera_graph(3)
    HUGE = 10 ** 12

    def run_hard(self, **kwargs):
        return pssa.find_embedding(self.S, self.T, random_seed=1, steps=self.HUGE,
                                   return_faulty=True, return_info=True, **kwargs)

    def test_timeout_stops_the_run(self):
        t = time.monotonic()
        chains, ok, info = self.run_hard(timeout=0.5)
        self.assertLess(time.monotonic() - t, 5)
        self.assertGreaterEqual(time.monotonic() - t, 0.5)
        self.assertEqual(info["stopped"], "timeout")
        self.assertFalse(ok)
        self.assertEqual(set(chains), set(self.S))
        self.assertLess(info["steps_run"], self.HUGE)

    def test_no_timeout_runs_to_the_end(self):
        S, T = nx.path_graph(4), nx.path_graph(8)
        for timeout in (None, 0, 1000):
            with self.subTest(timeout):
                emb, ok, info = pssa.find_embedding(S, T, random_seed=1, timeout=timeout,
                                                    return_faulty=True, return_info=True)
                self.assertTrue(ok)
                self.assertIsNone(info["stopped"])

    def test_timeout_still_cleans_up(self):
        # a run cut off by the clock still returns valid chains (connected, disjoint)
        chains, ok, info = self.run_hard(timeout=0.3)
        owners = [q for c in chains.values() for q in c]
        self.assertEqual(len(owners), len(set(owners)))
        for c in chains.values():
            self.assertTrue(nx.is_connected(self.T.subgraph(c)))

    def test_negative_timeout(self):
        with self.assertRaises(ValueError):
            pssa.find_embedding(nx.path_graph(3), nx.path_graph(6), timeout=-1)

    def test_keyboard_interrupt_is_consumed(self):
        t = time.monotonic()
        timer = threading.Timer(0.3, _thread.interrupt_main)    # what Ctrl-C does
        timer.start()
        try:
            chains, ok, info = self.run_hard()
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - t, 5)
        self.assertEqual(info["stopped"], "interrupt")
        self.assertEqual(set(chains), set(self.S))
        self.assertTrue(pssa.find_embedding(nx.path_graph(3), nx.path_graph(6), random_seed=1))


if __name__ == "__main__":
    unittest.main()
