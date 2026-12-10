import random
import signal
import subprocess
import sys
import textwrap
import time
import unittest

import dwave.graphs
import networkx as nx

from minorminer import subgraph
from minorminer.utils import verify_embedding


def verify_homomorphism(emb, source, target, locallyinjective = False):
    for s in source:
        if s not in emb:
            raise RuntimeError("homomorphism node fail")

        nbrs = {emb[v] for v in source[s]}
        if not nbrs.issubset(target[emb[s]]):
            raise RuntimeError("homomorphism edge fail")

        if locallyinjective and len(source[s]) + 1 > len(nbrs | {emb[s]}):
            raise RuntimeError("homomorphism locality fail")

def as_embedding(emb):
    return {k: (v,) for k, v in emb.items()}

class TestSubgraph(unittest.TestCase):
    def verify_node_coloring(self, emb, source, node_labels):
        for v in source:
           self.assertEqual(node_labels[0].get(v), node_labels[1].get(emb[v]))

    def verify_edge_coloring(self, emb, source, edge_labels):
        for uv in source.edges:
            u, v = uv
            pq = emb[u], emb[v]
            self.assertEqual(edge_labels[0].get(uv), edge_labels[1].get(pq))
            self.assertEqual(edge_labels[0].get(uv[::-1]), edge_labels[1].get(pq[::-1]))

    def test_smoketest(self):
        b = nx.complete_bipartite_graph(4, 4)
        c = nx.cubical_graph()
        emb = subgraph.find_subgraph(c, b)
        verify_embedding(as_embedding(emb), c, b)

    def test_threads(self):
        # threads > 1 runs Glasgow's threaded search, which syncs its
        # threads on std::barrier
        b = nx.complete_bipartite_graph(4, 4)
        c = nx.cubical_graph()
        emb = subgraph.find_subgraph(c, b, threads=2)
        verify_embedding(as_embedding(emb), c, b)

        # no solution; C5 reaches the threaded search, while K3 is
        # rejected before any thread starts
        emb = subgraph.find_subgraph(nx.cycle_graph(5), b, threads=2)
        self.assertEqual(emb, {})

    def test_as_embedding(self):
        b = nx.complete_bipartite_graph(4, 4)
        c = nx.cubical_graph()
        emb = subgraph.find_subgraph(c, b, as_embedding=True)
        verify_embedding(emb, c, b)

    def test_node_colors(self):
        path_5 = nx.path_graph(5)
        path_10 = nx.path_graph('qrstuvwxyz')
        node_labels = {0: "start", 4:"end"}, {'v': "start", 'r': "end"}
        emb = subgraph.find_subgraph(path_5, path_10, node_labels=node_labels)
        self.verify_node_coloring(emb, path_5, node_labels)
        verify_embedding(as_embedding(emb), path_5, path_10)

        #do it again with generators instead of graphs
        emb = subgraph.find_subgraph(iter(path_5.edges), iter(path_10.edges), node_labels=node_labels)
        self.verify_node_coloring(emb, path_5, node_labels)
        verify_embedding(as_embedding(emb), path_5, path_10)

        #and again with edge lists
        emb = subgraph.find_subgraph(list(path_5.edges), list(path_10.edges), node_labels=node_labels)
        self.verify_node_coloring(emb, path_5, node_labels)
        verify_embedding(as_embedding(emb), path_5, path_10)

        node_labels = {0: "start", 4:"end"}, {'v': "start", 'q': "end"} #impossible
        emb = subgraph.find_subgraph(path_5, path_10, node_labels=node_labels)
        self.assertEqual(emb, {})

    def test_edge_colors(self):
        path_5 = nx.path_graph('vwxyz')
        path_10 = nx.path_graph(10)

        #this is a directed edge thing
        edge_labels = {('v','w'): "start"}, {(1, 0): "start"} #impossible
        emb = subgraph.find_subgraph(path_5, path_10, edge_labels=edge_labels)
        self.assertEqual(emb, {})

        #try that again but undirected
        edge_labels = {('v','w'): "start", ('w', 'v'): "start"}, {(0,1): "start", (1, 0): "start"}
        emb = subgraph.find_subgraph(path_5, path_10, edge_labels=edge_labels)
        self.verify_edge_coloring(emb, path_5, edge_labels)
        verify_embedding(as_embedding(emb), path_5, path_10)

        #now with a solvable directed problem
        edge_labels = {('v','w'): "start"}, {(7, 6): "start"}
        emb = subgraph.find_subgraph(path_5, path_10, edge_labels=edge_labels)
        self.verify_edge_coloring(emb, path_5, edge_labels)
        verify_embedding(as_embedding(emb), path_5, path_10)
            
    def test_timeout(self):
        source = dwave.graphs.chimera_graph(8)
        target = dwave.graphs.chimera_graph(15, coordinates=True)
        #pop out a vertex from the central tile to make a minimally-impossible
        #problem (no fully-yielded 8x8s) that GSS know how to reason about
        target.remove_node((7,7,0,0)) 
        emb = subgraph.find_subgraph(source, target, timeout=2)
        self.assertEqual(emb, {})

    @unittest.skipIf(sys.platform == "win32", "SIGINT can't be sent to one process on Windows")
    def test_ctrl_c(self):
        # the same unsolvable problem as test_timeout, interrupted long
        # before its timeout
        code = textwrap.dedent("""
            import dwave.graphs
            from minorminer import subgraph
            source = dwave.graphs.chimera_graph(8)
            target = dwave.graphs.chimera_graph(15, coordinates=True)
            target.remove_node((7,7,0,0))
            print("start", flush=True)
            print(subgraph.find_subgraph(source, target, timeout=60))
            """)
        # -P imports the installed minorminer, not the source folder in
        # the current directory, which has no compiled modules
        with subprocess.Popen([sys.executable, "-P", "-c", code], stdout=subprocess.PIPE, text=True) as p:
            try:
                self.assertEqual(p.stdout.readline(), "start\n")
                time.sleep(1)
                p.send_signal(signal.SIGINT)
                out, _ = p.communicate(timeout=30)
            finally:
                p.kill()
        self.assertEqual(p.returncode, 0)
        self.assertEqual(out, "{}\n")

    def test_invalid_labels(self):
        # Glasgow rejects labels with whitespace or characters other
        # than printable ASCII
        g = nx.path_graph(3)
        with self.assertRaisesRegex(RuntimeError, "vertex label"):
            subgraph.find_subgraph(g, g, node_labels=({0: "a b"}, {}))
        with self.assertRaisesRegex(RuntimeError, "edge label"):
            subgraph.find_subgraph(g, g, edge_labels=({(0, 1): "a b"}, {}))

    def test_noninjective(self):
        # find a 2-coloring of Chimera!
        source = dwave.graphs.chimera_graph(4)
        target = nx.path_graph(2)
        emb = subgraph.find_subgraph(source, target, injectivity='noninjective')
        verify_homomorphism(emb, source, target)

        # find a 4-coloring of zephyr!
        source = dwave.graphs.zephyr_graph(4, t=1)
        target = nx.complete_graph(4)
        emb = subgraph.find_subgraph(source, target, injectivity='noninjective')
        verify_homomorphism(emb, source, target)

        # but not a 3-coloring!
        target = nx.complete_graph(3)
        emb = subgraph.find_subgraph(source, target, injectivity='noninjective')
        self.assertEqual(emb, {})

    def test_locally_injective(self):
        # find a triple-cover of a 3-cycle by a 9-cycle
        source = nx.cycle_graph('rstuvwxyz')
        target = nx.cycle_graph(3)
        emb = subgraph.find_subgraph(source, target, injectivity='locally injective')
        verify_homomorphism(emb, source, target, locallyinjective=True)

        # can't find a locally injective homomorphism for a 10-cycle into a 3-cycle
        source = nx.cycle_graph(10)
        emb = subgraph.find_subgraph(source, target, injectivity='locally injective')
        self.assertEqual(emb, {})

    def test_isolated_nodes(self):
        source = nx.cycle_graph('rstuvwxyz')
        target = nx.cycle_graph(9)
        source.add_node('a')

        emb = subgraph.find_subgraph(source, target)
        self.assertEqual(emb, {})

        emb = subgraph.find_subgraph(source, target, injectivity='locally injective')
        verify_homomorphism(emb, source, target, locallyinjective=True)

        target.add_node('a')
        emb = subgraph.find_subgraph(source, target, as_embedding=True)
        verify_embedding(emb, source, target)

        target.add_edge('a', 'x')
        emb = subgraph.find_subgraph(source, target, as_embedding=True)
        verify_embedding(emb, source, target)

        #annoying edge case: the source graph is edgeless :eyeroll:
        source = nx.empty_graph(5)
        emb = subgraph.find_subgraph(source, target, as_embedding=True)
        verify_embedding(emb, source, target)

        target = nx.path_graph('ab')
        target.add_node(0)
        emb = subgraph.find_subgraph(source, target, injectivity='locally injective')
        verify_homomorphism(emb, source, target, locallyinjective=True)

    def test_seed(self):
        g = dwave.graphs.chimera_graph(3, 3, 1, coordinates=True)
        emb = subgraph.find_subgraph(g, g, seed=54321, as_embedding=True)
        verify_embedding(emb, g, g)

        emb = subgraph.find_subgraph(g, g, seed=random, as_embedding=True)
        verify_embedding(emb, g, g)

        emb = subgraph.find_subgraph(g, g, seed=random.Random(12345), as_embedding=True)
        verify_embedding(emb, g, g)

        #again, with iterable of edges
        emb = subgraph.find_subgraph(iter(g.edges), g, seed=random.Random(12345), as_embedding=True)
        verify_embedding(emb, g, g)

        #again, with list of edges
        emb = subgraph.find_subgraph(list(g.edges), g, seed=random.Random(12345), as_embedding=True)
        verify_embedding(emb, g, g)

    def test_seed_and_colors(self):
        g = nx.petersen_graph()
        label_nodes = random.sample(list(g), 2)
        e0, e1 = random.sample(list(g.edges), 2)
        node_labels = {x: "hello" for x in label_nodes}
        edge_labels = {x: "hello" for x in (e0, e1, e1[::-1])}
        node_labels = node_labels, node_labels
        edge_labels = edge_labels, edge_labels

        emb = subgraph.find_subgraph(g, g, seed=random, node_labels=node_labels)
        verify_embedding(as_embedding(emb), g, g)
        self.verify_node_coloring(emb, g, node_labels)
        
        emb = subgraph.find_subgraph(g, g, seed=random, edge_labels=edge_labels)
        verify_embedding(as_embedding(emb), g, g)
        self.verify_edge_coloring(emb, g, node_labels)

        emb = subgraph.find_subgraph(g, g, seed=random, node_labels=node_labels, edge_labels=edge_labels)
        verify_embedding(as_embedding(emb), g, g)
        self.verify_node_coloring(emb, g, node_labels)
        self.verify_edge_coloring(emb, g, node_labels)

        #again with list / iterable of edges
        emb = subgraph.find_subgraph(list(g.edges), iter(g.edges), seed=random, node_labels=node_labels)
        verify_embedding(as_embedding(emb), g, g)
        self.verify_node_coloring(emb, g, node_labels)
        
        emb = subgraph.find_subgraph(list(g.edges), iter(g.edges), seed=random, edge_labels=edge_labels)
        verify_embedding(as_embedding(emb), g, g)
        self.verify_edge_coloring(emb, g, node_labels)

        emb = subgraph.find_subgraph(list(g.edges), iter(g.edges), seed=random, node_labels=node_labels, edge_labels=edge_labels)
        verify_embedding(as_embedding(emb), g, g)
        self.verify_node_coloring(emb, g, node_labels)
        self.verify_edge_coloring(emb, g, node_labels)

