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
import json
import math
import os
import subprocess
import sys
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


def without_loops(G):
    """A copy of a graph or edge list with its self-loops removed, for verify_embedding."""
    if hasattr(G, "nodes"):
        H = nx.Graph(G)
        H.remove_edges_from(list(nx.selfloop_edges(H)))
        return H
    return [e for e in G if e[0] != e[1]]


class TestSchedule(unittest.TestCase):
    S, T = nx.complete_graph(30), dwave.graphs.chimera_graph(3)     # does not fit
    HUGE = 10 ** 12

    def run_hard(self, **kwargs):
        kwargs.setdefault("steps", self.HUGE)
        return pssa.find_embedding(self.S, self.T, random_seed=1, return_faulty=True,
                                   return_info=True, **kwargs)

    def test_step_count_is_exact(self):
        # polling for interrupts must not change how many steps are taken
        for steps in (1, 100, 2000, 4096, 4097, 10000):
            with self.subTest(steps=steps):
                _, _, info = self.run_hard(steps=steps)
                self.assertEqual(info["steps_run"], steps)
                self.assertIsNone(info["stopped"])

    def test_step_count_with_a_generous_timeout(self):
        _, _, info = self.run_hard(steps=10000, timeout=1000)
        self.assertEqual(info["steps_run"], 10000)
        self.assertIsNone(info["stopped"])        # finishing the steps is not a timeout

    def test_timeout_with_steps(self):
        t = time.monotonic()
        _, _, info = self.run_hard(timeout=0.4)
        self.assertGreaterEqual(time.monotonic() - t, 0.4)
        self.assertLess(time.monotonic() - t, 5)
        self.assertEqual(info["stopped"], "timeout")
        self.assertEqual(info["steps_run"] % 4096, 0)     # polled every check_every steps

    def test_schedule_stretches_over_the_timeout(self):
        t = time.monotonic()
        _, _, info = self.run_hard(steps=None, steps_per_node=0, timeout=0.5)
        elapsed = time.monotonic() - t
        self.assertGreaterEqual(elapsed, 0.5)
        self.assertLess(elapsed, 5)
        self.assertEqual(info["stopped"], "timeout")
        self.assertGreater(info["steps_run"], 4096)

    def test_stretched_schedule_stops_when_solved(self):
        S, T = nx.path_graph(4), nx.path_graph(8)
        t = time.monotonic()
        emb, ok, info = pssa.find_embedding(S, T, random_seed=1, steps_per_node=0, timeout=30,
                                            return_faulty=True, return_info=True)
        self.assertLess(time.monotonic() - t, 5)
        self.assertTrue(ok)
        self.assertIsNone(info["stopped"])
        self.assertTrue(verify_embedding(emb, S, T))

    def test_need_a_limit(self):
        for timeout in (None, 0):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    pssa.find_embedding(nx.path_graph(3), nx.path_graph(6),
                                        steps_per_node=0, timeout=timeout)

    def test_interrupt_in_a_stretched_schedule(self):
        timer = threading.Timer(0.3, _thread.interrupt_main)
        timer.start()
        try:
            t = time.monotonic()
            _, _, info = self.run_hard(steps=None, steps_per_node=0, timeout=60)
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - t, 10)
        self.assertEqual(info["stopped"], "interrupt")

    def test_early_exit_on_success(self):
        S, T = nx.path_graph(4), nx.path_graph(8)
        emb, ok, info = pssa.find_embedding(S, T, random_seed=1, steps=10 ** 9,
                                            return_faulty=True, return_info=True)
        self.assertTrue(ok)
        self.assertLess(info["steps_run"], 10 ** 9)


class TestCooling(unittest.TestCase):
    """The temperature runs geometrically from t0 to t1 over the schedule, however it is set."""
    S, T = nx.complete_graph(30), dwave.graphs.chimera_graph(3)     # does not fit
    HUGE = 10 ** 12

    def run_hard(self, **kwargs):
        kwargs.setdefault("steps", 20000)
        return pssa.find_embedding(self.S, self.T, random_seed=1, return_faulty=True,
                                   return_info=True, **kwargs)[2]

    def assertColdEnd(self, info, t1=0.05, slack=1.1):
        self.assertGreaterEqual(info["final_temperature"], t1)
        self.assertLess(info["final_temperature"], slack * t1)

    def test_a_step_budget_ends_at_t1(self):
        self.assertColdEnd(self.run_hard(), slack=1.01)
        info = self.run_hard(temp=(3, 0.4))
        self.assertColdEnd(info, 0.4, slack=1.01)

    def test_constant_temperature(self):
        for t in (0.02, 1, 40):
            with self.subTest(t=t):
                self.assertEqual(self.run_hard(temp=(t, t))["final_temperature"], t)

    def test_a_solved_run_stops_before_the_end_of_the_schedule(self):
        S, T = nx.random_regular_graph(3, 60, seed=1), dwave.graphs.pegasus_graph(4)
        chains, ok, info = pssa.find_embedding(S, T, random_seed=3, steps_per_node=3000, shrink_phase=False,
                                               return_faulty=True, return_info=True)
        self.assertTrue(ok)
        self.assertGreater(info["final_temperature"], 0.05)
        self.assertLess(info["final_temperature"], 1.0)

    def test_the_temperature_reaches_the_annealer(self):
        rate = lambda t: (lambda i: i["accepted"] / i["steps_run"])(self.run_hard(temp=(t, t)))
        self.assertGreater(rate(50), rate(0.005) + 0.05)        # almost every move, against only the free ones

    def test_a_stretched_schedule_ends_at_t1(self):
        t = time.monotonic()
        info = self.run_hard(steps=None, steps_per_node=0, timeout=0.5)
        self.assertGreaterEqual(time.monotonic() - t, 0.5)
        self.assertEqual(info["stopped"], "timeout")
        self.assertColdEnd(info)

    def test_steps_that_do_not_fit_in_the_timeout_are_compressed(self):
        t = time.monotonic()
        info = self.run_hard(steps=self.HUGE, timeout=0.5)
        self.assertGreaterEqual(time.monotonic() - t, 0.5)
        self.assertLess(time.monotonic() - t, 5)
        self.assertEqual(info["stopped"], "timeout")
        self.assertLess(info["steps_run"], self.HUGE)
        self.assertColdEnd(info)

    def test_steps_that_fit_in_the_timeout_set_the_schedule(self):
        info = self.run_hard(steps=20000, timeout=1000)
        self.assertEqual(info["steps_run"], 20000)
        self.assertIsNone(info["stopped"])
        self.assertColdEnd(info, slack=1.01)

    def test_compressed_shrink_beats_a_short_complete_one(self):
        S, T = nx.random_regular_graph(3, 60, seed=1), dwave.graphs.pegasus_graph(4)
        sumsq = lambda emb: sum(len(c) ** 2 for c in emb.values())
        run = lambda **kw: pssa.find_embedding(S, T, random_seed=3, steps_per_node=3000, return_faulty=True,
                                               return_info=True, **kw)
        emb, ok, info = run(shrink_steps_per_node=10 ** 6, timeout=2)       # does not fit in the time left
        short, ok_short, _ = run(shrink_steps_per_node=50)
        self.assertTrue(ok and ok_short)
        self.assertEqual(info["stopped"], "timeout")
        self.assertLessEqual(sumsq(emb), sumsq(short))

    def test_the_timeout_covers_the_whole_run(self):
        # a shrink schedule stretched over the time left uses that time, not the whole timeout again
        S, T = nx.random_regular_graph(3, 60, seed=1), dwave.graphs.pegasus_graph(4)
        _, ok, info = pssa.find_embedding(S, T, random_seed=3, steps_per_node=3000, shrink_steps_per_node=0,
                                          timeout=2, return_faulty=True, return_info=True)
        self.assertTrue(ok)
        self.assertEqual(info["stopped"], "timeout")
        self.assertGreater(info["shrink_time"], 1)
        self.assertLessEqual(info["annealing_time"] + info["shrink_time"], 2.05)

    def test_bad_temperatures(self):
        S, T = nx.path_graph(3), nx.path_graph(6)
        nan, inf = float("nan"), float("inf")
        for temp in ((0, 1), (-1, 0), (.01, nan), (inf, .01), (0.5, 0.6)):
            with self.subTest(temp=temp):
                with self.assertRaises(ValueError):
                    pssa.find_embedding(S, T, random_seed=1, temp=temp)
        self.assertTrue(pssa.find_embedding(S, T, random_seed=1, temp=(0.3, 0.3)))


class TestIsolatedNodes(unittest.TestCase):
    def test_isolated_source_nodes_get_their_own_target_nodes(self):
        S, T = nx.path_graph(4), nx.path_graph(30)
        S.add_nodes_from(["a", "b"])
        emb = pssa.find_embedding(S, T, random_seed=1)
        self.assertEqual(set(emb), set(S))
        self.assertTrue(verify_embedding(emb, S, T))
        used = [q for c in emb.values() for q in c]
        self.assertEqual(len(used), len(set(used)))

    def test_isolated_source_nodes_only(self):
        S, T = nx.empty_graph(3), nx.path_graph(5)
        emb = pssa.find_embedding(S, T, random_seed=1)
        self.assertEqual(set(emb), set(S))
        self.assertEqual(len({q for c in emb.values() for q in c}), 3)

    def test_too_many_isolated_source_nodes(self):
        S, T = nx.path_graph(4), nx.path_graph(30)      # fewer than 30 free target nodes
        S.add_nodes_from(range(100, 130))
        self.assertEqual(pssa.find_embedding(S, T, random_seed=1), {})
        emb, ok = pssa.find_embedding(S, T, random_seed=1, return_faulty=True)
        self.assertFalse(ok)
        self.assertLess(len(emb), S.number_of_nodes())
        S.remove_nodes_from(range(105, 130))            # now they fit
        self.assertEqual(set(pssa.find_embedding(S, T, random_seed=1)), set(S))

    def test_isolated_source_node_uses_isolated_target_nodes(self):
        S, T = nx.path_graph(3), nx.path_graph(3)       # no room except T's isolated node
        S.add_node("x")
        T.add_node("dead")
        emb = pssa.find_embedding(S, T, random_seed=1)
        self.assertEqual(emb["x"], ["dead"])

    def test_isolated_target_nodes(self):
        T = dwave.graphs.zephyr_graph(2)
        T.remove_edges_from(list(T.edges(5)))
        self.assertEqual(T.degree(5), 0)
        S = nx.complete_graph(5)
        emb = pssa.find_embedding(S, T, random_seed=1)       # default partition
        self.assertTrue(verify_embedding(emb, S, T))
        self.assertNotIn(5, [q for c in emb.values() for q in c])

    def test_explicit_partition_may_list_isolated_target_nodes(self):
        T = dwave.graphs.zephyr_graph(2)
        T.remove_edges_from(list(T.edges(5)))
        S = nx.complete_graph(5)
        emb = pssa.find_embedding(S, T, partition=pssa.topology_partition(T), random_seed=1)
        self.assertTrue(verify_embedding(emb, S, T))

    def test_isolated_nodes_on_both_sides_with_string_labels(self):
        S = nx.relabel_nodes(nx.path_graph(3), str)
        S.add_node("iso")
        T = nx.relabel_nodes(nx.path_graph(8), lambda i: f"q{i}")
        T.add_node("dead")
        emb = pssa.find_embedding(S, T, random_seed=1)
        self.assertTrue(verify_embedding(emb, S, T))
        self.assertEqual(emb["iso"], ["dead"])


class TestSelfLoops(unittest.TestCase):
    """Self-loops are ignored, and a node with only loops is an isolated node."""

    def check(self, S, T):
        emb = pssa.find_embedding(S, T, random_seed=1)
        S0, T0 = without_loops(S), without_loops(T)
        nodes = set(S0.nodes) if hasattr(S0, "nodes") else {v for e in S0 for v in e}
        self.assertTrue(emb)
        self.assertTrue(nodes <= set(emb))
        self.assertTrue(verify_embedding({v: emb[v] for v in nodes}, S0, T0))
        return emb

    def test_loop_on_a_node_with_edges(self):
        S = nx.path_graph(3)
        S.add_edge(1, 1)
        self.check(S, nx.path_graph(8))
        self.check(list(S.edges), list(nx.path_graph(8).edges))
        T = nx.path_graph(8)
        T.add_edge(3, 3)
        self.check(nx.path_graph(3), T)
        self.check([(0, 1), (1, 2)], [(0, 1), (1, 2), (2, 3), (3, 3)])

    def test_loop_only_source_node(self):
        S = nx.path_graph(3)
        S.add_edge("L", "L")
        emb = self.check(S, nx.path_graph(8))
        self.assertIn("L", emb)
        emb = self.check([(0, 1), (1, 2), (5, 5)], nx.path_graph(8))
        self.assertIn(5, emb)

    def test_multigraph_loops(self):
        S = nx.MultiGraph(nx.path_graph(3))
        S.add_edges_from([(1, 1), (1, 1), ("L", "L"), ("L", "L")])
        emb = self.check(S, nx.path_graph(8))
        self.assertIn("L", emb)
        T = nx.MultiGraph(nx.path_graph(8))
        T.add_edges_from([(99, 99), (99, 99)])
        emb = self.check(nx.path_graph(3), T)
        self.assertNotIn(99, [q for c in emb.values() for q in c])

    def test_loop_only_target_node(self):
        T = nx.path_graph(8)
        T.add_edge(99, 99)
        emb = self.check(nx.path_graph(3), T)
        self.assertNotIn(99, [q for c in emb.values() for q in c])
        self.check([(0, 1), (1, 2)], list(nx.path_graph(8).edges) + [(99, 99)])


class TestSwapMix(unittest.TestCase):
    S, T = nx.complete_graph(30), dwave.graphs.chimera_graph(3)     # does not fit

    def run_mix(self, p_swap=None, **kwargs):
        if p_swap is not None:
            kwargs["p_swap"] = p_swap
        return pssa.find_embedding(self.S, self.T, random_seed=1, steps=20000,
                                   return_faulty=True, return_info=True, **kwargs)

    def test_default_is_a_quarter_rising_to_a_half(self):
        a, b = self.run_mix(), self.run_mix(p_swap=(0.25, 0.5))
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[2]["accepted"], b[2]["accepted"])

    def test_the_mix_has_an_effect_in_the_right_direction(self):
        accepted = {ps: self.run_mix(ps)[2]["accepted"] for ps in [(0, 0), (1, 1), (0.25, 0.5)]}
        self.assertEqual(len(set(accepted.values())), 3)
        # on this instance a swap is accepted far more often than a shift; so a
        # probability of a swap of 1 accepts more than 0, and a default in between
        # does too, which fails if the probability is used as the shift probability
        self.assertGreater(accepted[(1, 1)], accepted[(0.25, 0.5)])
        self.assertGreater(accepted[(0.25, 0.5)], accepted[(0, 0)])

    def test_the_start_and_end_are_not_exchanged(self):
        ramp_up, ramp_down = self.run_mix((0, 1))[2], self.run_mix((1, 0))[2]
        self.assertNotEqual(ramp_up["accepted"], ramp_down["accepted"])

    def test_pure_shifts_and_pure_swaps_give_valid_chains(self):
        for ps in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            with self.subTest(p_swap=ps):
                chains, ok, info = self.run_mix(ps)
                owners = [q for c in chains.values() for q in c]
                self.assertEqual(len(owners), len(set(owners)))
                for c in chains.values():
                    self.assertTrue(nx.is_connected(self.T.subgraph(c)))

    def test_easy_problem_solves_at_either_extreme(self):
        S = nx.random_regular_graph(3, 16, seed=2)
        T = dwave.graphs.pegasus_graph(4)
        for ps in [(0, 0), (1, 1), (0.25, 0.5)]:
            with self.subTest(p_swap=ps):
                emb = pssa.find_embedding(S, T, random_seed=1, p_swap=ps)
                self.assertTrue(verify_embedding(emb, S, T))


class TestShrink(unittest.TestCase):
    S = nx.random_regular_graph(3, 60, seed=1)
    T = dwave.graphs.pegasus_graph(4)
    HARD_S, HARD_T = nx.complete_graph(30), dwave.graphs.chimera_graph(3)     # does not fit

    def run_easy(self, **kwargs):
        kwargs.setdefault("steps_per_node", 3000)
        return pssa.find_embedding(self.S, self.T, random_seed=3, return_faulty=True,
                                   return_info=True, **kwargs)

    def run_hard(self, **kwargs):
        kwargs.setdefault("steps", 20000)
        return pssa.find_embedding(self.HARD_S, self.HARD_T, random_seed=1, return_faulty=True,
                                   return_info=True, **kwargs)

    @staticmethod
    def size(emb):
        return sum(len(c) for c in emb.values())

    @staticmethod
    def sumsq(emb):
        return sum(len(c) ** 2 for c in emb.values())      # what the shrink phase minimizes

    def assertValid(self, emb):
        self.assertTrue(verify_embedding(emb, self.S, self.T))
        used = [q for c in emb.values() for q in c]
        self.assertEqual(len(used), len(set(used)))

    def test_shrinking_makes_chains_smaller(self):
        off, ok_off, info_off = self.run_easy(shrink_phase=False)
        on, ok_on, info_on = self.run_easy(shrink_steps_per_node=2000)
        self.assertTrue(ok_off and ok_on)
        self.assertValid(off)
        self.assertValid(on)
        self.assertLess(self.size(on), self.size(off))
        self.assertEqual(info_off["shrink_steps_run"], 0)
        self.assertGreater(info_on["shrink_steps_run"], 0)
        self.assertGreater(info_on["accepted_shrink"], 0)

    def test_shrinking_never_enlarges(self):
        off = self.run_easy(shrink_phase=False)[0]
        for spn in (1, 10, 100, 2000):
            with self.subTest(shrink_steps_per_node=spn):
                on, ok, _ = self.run_easy(shrink_steps_per_node=spn)
                self.assertTrue(ok)
                self.assertValid(on)
                # the shrink phase minimizes the sum of squared chain sizes, and may trade a node
                # more in total for a better balance, so that is what it never makes worse
                self.assertLessEqual(self.sumsq(on), self.sumsq(off))

    def test_more_steps_shrink_more(self):
        short = self.size(self.run_easy(shrink_steps_per_node=20)[0])
        long = self.size(self.run_easy(shrink_steps_per_node=5000)[0])
        self.assertLess(long, short)

    def test_the_budget_is_steps_per_node(self):
        _, ok, info = self.run_easy(shrink_steps_per_node=50)
        self.assertTrue(ok)
        self.assertEqual(info["shrink_steps_run"], 50 * self.T.number_of_nodes())

    def test_parameters_reach_the_annealer(self):
        off = self.size(self.run_easy(shrink_phase=False)[0])
        # without releases chains can swap nodes but never get smaller
        no_release = self.size(self.run_easy(shrink_steps_per_node=500, shrink_p_release=0)[0])
        self.assertEqual(no_release, off)
        base = self.size(self.run_easy(shrink_steps_per_node=500)[0])
        cold = self.size(self.run_easy(shrink_steps_per_node=500, shrink_temp=(1, 1))[0])
        self.assertLess(base, off)
        self.assertNotEqual(base, cold)

    def test_deterministic(self):
        a = self.run_easy(shrink_steps_per_node=300)
        b = self.run_easy(shrink_steps_per_node=300)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[2]["accepted_shrink"], b[2]["accepted_shrink"])

    def test_info_reports_the_phase(self):
        _, _, info = self.run_easy(shrink_steps_per_node=100)
        for key in ("annealing_time", "shrink_time", "accepted_shrink", "shrink_steps_run"):
            self.assertIn(key, info)
        self.assertGreaterEqual(info["shrink_time"], 0)
        self.assertIsNone(info["stopped"])

    def test_steps_bound_the_shrink_phase(self):
        # with steps given, the anneal and the shrink share them
        steps = 100000
        _, ok, info = self.run_easy(steps=steps, shrink_steps_per_node=500)
        self.assertTrue(ok)
        self.assertLess(info["steps_run"], steps)               # solved early
        self.assertEqual(info["steps_run"] + info["shrink_steps_run"], steps)

    def test_no_steps_left_no_shrink(self):
        _, ok, info = self.run_easy(steps=3000 * self.T.number_of_nodes(), shrink_steps_per_node=500)
        if info["steps_run"] == 3000 * self.T.number_of_nodes():
            self.assertEqual(info["shrink_steps_run"], 0)

    def test_steps_without_a_shrink_budget_do_not_shrink_or_hang(self):
        watchdog = threading.Timer(15, _thread.interrupt_main)      # fail instead of hanging
        watchdog.start()
        try:
            emb, ok, info = self.run_easy(steps=100000, shrink_steps_per_node=0)
        finally:
            watchdog.cancel()
        self.assertIsNone(info["stopped"])
        self.assertTrue(ok)
        self.assertEqual(info["shrink_steps_run"], 0)

    def test_shrink_needs_a_limit(self):
        with self.assertRaises(ValueError):
            self.run_easy(shrink_steps_per_node=0)
        # but not when there is nothing to shrink
        self.assertTrue(self.run_easy(shrink_steps_per_node=0, shrink_phase=False)[1])

    def test_shrink_by_the_clock(self):
        t = time.monotonic()
        emb, ok, info = self.run_easy(shrink_steps_per_node=0, timeout=1.5)
        elapsed = time.monotonic() - t
        self.assertTrue(ok)
        self.assertValid(emb)
        self.assertGreaterEqual(elapsed, 1.4)
        self.assertLess(elapsed, 5)
        self.assertGreater(info["shrink_steps_run"], 0)
        self.assertLess(self.size(emb), self.size(self.run_easy(shrink_phase=False)[0]))

    def test_timeout_stops_the_shrink_phase(self):
        t = time.monotonic()
        emb, ok, info = self.run_easy(shrink_steps_per_node=10 ** 6, timeout=1.5)
        self.assertLess(time.monotonic() - t, 5)
        self.assertTrue(ok)                       # it had solved before the clock ran out
        self.assertEqual(info["stopped"], "timeout")
        self.assertGreater(info["shrink_steps_run"], 0)
        self.assertLess(info["shrink_steps_run"], 10 ** 6 * self.T.number_of_nodes())
        self.assertValid(emb)

    def test_interrupt_stops_the_shrink_phase(self):
        timer = threading.Timer(0.7, _thread.interrupt_main)
        timer.start()
        t = time.monotonic()
        try:
            emb, ok, info = self.run_easy(shrink_steps_per_node=10 ** 6)
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - t, 5)
        self.assertTrue(ok)
        self.assertEqual(info["stopped"], "interrupt")
        self.assertGreater(info["shrink_steps_run"], 0)
        self.assertValid(emb)                     # the best state so far is restored

    def test_no_shrink_when_unsolved(self):
        emb, ok, info = self.run_hard(shrink_steps_per_node=1000)
        self.assertFalse(ok)
        self.assertEqual(info["shrink_steps_run"], 0)
        self.assertEqual(info["accepted_shrink"], 0)

    def test_no_shrink_after_a_timeout_in_the_anneal(self):
        emb, ok, info = self.run_hard(steps=10 ** 12, shrink_steps_per_node=1000, timeout=0.3)
        self.assertEqual(info["stopped"], "timeout")
        self.assertEqual(info["shrink_steps_run"], 0)

    def test_no_shrink_after_an_interrupt_in_the_anneal(self):
        timer = threading.Timer(0.3, _thread.interrupt_main)
        timer.start()
        try:
            emb, ok, info = self.run_hard(steps=10 ** 12, shrink_steps_per_node=1000)
        finally:
            timer.cancel()
        self.assertEqual(info["stopped"], "interrupt")
        self.assertEqual(info["shrink_steps_run"], 0)

    def test_shrink_is_skipped_for_isolated_only_sources(self):
        # nothing to shrink: every node is its own chain
        emb = pssa.find_embedding(nx.empty_graph(3), nx.path_graph(5), random_seed=1)
        self.assertEqual(sorted(len(c) for c in emb.values()), [1, 1, 1])


class TestPathMoves(unittest.TestCase):
    """Retract, expand and steiner: the shortest-path moves, and the gate on them."""
    S, T = nx.complete_graph(18), dwave.graphs.chimera_graph(4)     # does not quite fit
    HARD_S, HARD_T = nx.complete_graph(30), dwave.graphs.chimera_graph(3)     # nowhere near
    OFF = dict(p_retract=(0, 0), p_expand=(0, 0), p_steiner=(0, 0))
    NAMES = ("retract", "expand", "steiner")

    def run_path(self, S=None, T=None, **kwargs):
        kwargs.setdefault("steps", 20000)
        kwargs.setdefault("path_gate", 1.0)         # open, so that the moves are tried throughout
        kwargs.setdefault("random_seed", 1)
        return pssa.find_embedding(self.S if S is None else S, self.T if T is None else T,
                                   return_faulty=True, return_info=True, **kwargs)

    def only(self, name, p=0.2, **kwargs):
        return dict(self.OFF, **{"p_" + name: (p, p)}, **kwargs)

    def assertValidChains(self, chains, S, T):
        """Disjoint, connected, and returns the number of source edges the chains realize."""
        used = [q for c in chains.values() for q in c]
        self.assertEqual(len(used), len(set(used)))
        owner = {q: v for v, c in chains.items() for q in c}
        for v, c in chains.items():
            self.assertTrue(nx.is_connected(T.subgraph(c)))
        return sum(any(owner.get(x) == v for q in chains[u] for x in T[q]) for u, v in S.edges)

    def test_all_three_moves_are_tried_and_accepted(self):
        _, _, info = self.run_path()
        self.assertEqual(set(info["path_moves"]), set(self.NAMES))
        for name in self.NAMES:
            tried, accepted = info["path_moves"][name]
            self.assertGreater(tried, 0, name)
            self.assertGreater(accepted, 0, name)
            self.assertLessEqual(accepted, tried, name)

    def test_off_means_off(self):
        a = self.run_path(**self.OFF)
        b = self.run_path(**self.OFF)
        self.assertEqual(a[0], b[0])
        for key in ("embedded", "steps_run", "accepted"):
            self.assertEqual(a[2][key], b[2][key])
        for name in self.NAMES:
            self.assertEqual(a[2]["path_moves"][name], (0, 0))

    def test_each_move_alone_gives_valid_chains(self):
        for name in self.NAMES:
            for S, T in [(self.S, self.T), (self.HARD_S, self.HARD_T)]:
                with self.subTest(move=name, source=S.number_of_nodes()):
                    chains, ok, info = self.run_path(S, T, **self.only(name))
                    self.assertEqual(self.assertValidChains(chains, S, T), info["embedded"])
                    self.assertGreater(info["path_moves"][name][0], 0)
                    for other in set(self.NAMES) - {name}:
                        self.assertEqual(info["path_moves"][other], (0, 0))

    def test_heavy_use_gives_valid_chains(self):
        kw = dict(p_retract=(0.3, 0.1), p_expand=(0.3, 0.3), p_steiner=(0.3, 0.5), pool=(0.5, 0.1),
                  path_depth=8, steiner_roots=6, p_swap=(0, 0))
        chains, ok, info = self.run_path(**kw)
        self.assertEqual(self.assertValidChains(chains, self.S, self.T), info["embedded"])

    def test_valid_chains_over_seeds_and_targets(self):
        cases = [(nx.random_regular_graph(3, 40, seed=1), dwave.graphs.pegasus_graph(3)),
                 (nx.gnp_random_graph(30, 0.3, seed=2), dwave.graphs.zephyr_graph(3)),
                 (nx.grid_2d_graph(6, 6), dwave.graphs.chimera_graph(6)),
                 (nx.complete_graph(8), dwave.graphs.chimera_graph(4))]
        for S, T in cases:
            for seed in range(3):
                with self.subTest(source=S.number_of_nodes(), target=T.number_of_nodes(), seed=seed):
                    chains, ok, info = pssa.find_embedding(
                        S, T, random_seed=seed, steps=300, return_faulty=True, return_info=True,
                        path_gate=1.0, p_retract=(0.1, 0.05), p_expand=(0.1, 0.1), p_steiner=(0.05, 0.05))
                    self.assertEqual(self.assertValidChains(chains, S, T), info["embedded"])
                    self.assertEqual(ok, info["embedded"] == S.number_of_edges())

    def test_easy_problem_solves_with_the_moves(self):
        S, T = nx.random_regular_graph(3, 20, seed=2), dwave.graphs.chimera_graph(4)
        for kw in ({}, dict(path_gate=0.05), dict(p_retract=(0.2, 0.2), p_expand=(0.2, 0.2), p_steiner=(0.2, 0.2))):
            with self.subTest(**kw):
                emb = pssa.find_embedding(S, T, random_seed=1, **kw)
                self.assertTrue(verify_embedding(emb, S, T))

    def test_trivial_sources(self):
        T = dwave.graphs.chimera_graph(2)
        for S in (nx.empty_graph(1), nx.empty_graph(5), nx.path_graph(2), nx.path_graph(3)):
            with self.subTest(nodes=S.number_of_nodes(), edges=S.number_of_edges()):
                emb = pssa.find_embedding(S, T, random_seed=1, steps=2000, path_gate=1.0)
                self.assertTrue(verify_embedding(emb, S, T))

    def test_deterministic(self):
        a, b = self.run_path(), self.run_path()
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[2]["path_moves"], b[2]["path_moves"])
        self.assertEqual(a[2]["accepted"], b[2]["accepted"])

    def test_the_gate_keeps_the_moves_for_the_end_game(self):
        tried = {g: sum(t for t, _ in self.run_path(path_gate=g)[2]["path_moves"].values())
                 for g in (1.0, 0.5, 0.05, 0.0)}
        self.assertGreater(tried[1.0], tried[0.05])
        self.assertGreater(tried[0.05], 0)                  # it does open late in the run
        # more than this fraction of the edges is never realized here, so nothing passes a small gate
        self.assertEqual(self.run_path(self.HARD_S, self.HARD_T, path_gate=0.2)[2]["path_moves"],
                         self.run_path(self.HARD_S, self.HARD_T, **self.OFF)[2]["path_moves"])
        self.assertEqual(tried[0.0], 0)

    def test_the_default_gate_keeps_the_moves_from_a_hopeless_run(self):
        _, _, info = pssa.find_embedding(self.HARD_S, self.HARD_T, random_seed=1, steps=20000,
                                         return_faulty=True, return_info=True)
        for name in self.NAMES:
            self.assertEqual(info["path_moves"][name], (0, 0))

    def test_the_pool_fraction_limits_retract(self):
        _, _, info = self.run_path(**self.only("retract"), pool=(0, 0))
        self.assertGreater(info["path_moves"]["retract"][0], 0)
        self.assertEqual(info["path_moves"]["retract"][1], 0)
        _, _, info = self.run_path(**self.only("retract"), pool=(1, 1))
        self.assertGreater(info["path_moves"]["retract"][1], 0)

    def test_expand_honors_path_depth(self):
        # early on, with plenty of free nodes, a path through at most one of them links far fewer edges
        # than one through eight (summed over seeds: a single run accepts only a few dozen)
        acc = {d: sum(self.run_path(**self.only("expand"), steps=500, path_depth=d, random_seed=seed,
                                    shrink_phase=False)[2]["path_moves"]["expand"][1] for seed in range(1, 9))
               for d in (1, 8)}
        self.assertGreater(acc[8], 0)
        self.assertLess(acc[1], 0.8 * acc[8])

    def test_parameters_reach_the_annealer(self):
        base = self.run_path()[2]["path_moves"]
        for kw in (dict(path_depth=1), dict(path_depth=8), dict(steiner_roots=1), dict(steiner_roots=8),
                   dict(pool=(0.5, 0.5)), dict(p_steiner=(0.1, 0.1)), dict(p_expand=(0.1, 0.1)),
                   dict(p_retract=(0.1, 0.1))):
            with self.subTest(**kw):
                self.assertNotEqual(self.run_path(**kw)[2]["path_moves"], base)

    def test_ramps_run_from_start_to_end(self):
        up = self.run_path(**dict(self.OFF, p_retract=(0, 0.2)))[2]["path_moves"]["retract"][0]
        down = self.run_path(**dict(self.OFF, p_retract=(0.2, 0)))[2]["path_moves"]["retract"][0]
        flat = self.run_path(**dict(self.OFF, p_retract=(0.1, 0.1)))[2]["path_moves"]["retract"][0]
        for n in (up, down):
            self.assertAlmostEqual(n, flat, delta=0.25 * flat)      # the same mean rate either way
        self.assertGreater(up, 0)
        self.assertGreater(down, 0)

    def test_moves_with_a_stretched_schedule_and_shrink(self):
        S, T = nx.random_regular_graph(3, 30, seed=3), dwave.graphs.pegasus_graph(3)
        chains, ok, info = pssa.find_embedding(S, T, random_seed=1, steps_per_node=0, timeout=1.0,
                                               shrink_steps_per_node=200, path_gate=1.0,
                                               return_faulty=True, return_info=True)
        self.assertEqual(self.assertValidChains(chains, S, T), info["embedded"])
        self.assertGreater(sum(t for t, _ in info["path_moves"].values()), 0)

    def test_bad_parameters(self):
        for bad in (dict(p_retract=(1.5, 0)), dict(p_expand=(0, -0.1)), dict(p_steiner=(0.2, float("nan"))),
                    dict(pool=(2, 0)), dict(pool=(0, -1)), dict(pool=(float("nan"), 0)),
                    dict(p_retract=(0.5, 0), p_expand=(0.5, 0), p_steiner=(0.1, 0)),      # sums to more than 1
                    dict(p_retract=(0, 0.5), p_expand=(0, 0.5), p_steiner=(0, 0.1)),
                    dict(path_depth=0), dict(steiner_roots=0), dict(path_gate=-0.1), dict(path_gate=float("nan"))):
            with self.subTest(**bad):
                with self.assertRaises(ValueError):
                    self.run_path(**bad)

    def test_wrong_number_of_values(self):
        for name in ("p_retract", "p_expand", "p_steiner", "pool"):
            for bad in ((0.1,), (0.1, 0.1, 0.1)):
                with self.subTest(name=name, values=len(bad)):
                    with self.assertRaises((TypeError, ValueError)):
                        self.run_path(**{name: bad})


if __name__ == "__main__":
    unittest.main()
