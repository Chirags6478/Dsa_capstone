"""Test cases: valid, invalid, boundary, disconnected graphs and varying sizes.
Run:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from graph import Graph, GraphError                           # noqa: E402
from shortest_path import shortest_path, dijkstra_heap, dijkstra_array, INF  # noqa: E402
import scheduler as sch                                        # noqa: E402


def city():
    return Graph.from_csv(os.path.join(ROOT, "data", "locations.csv"), os.path.join(ROOT, "data", "roads.csv"))


class ValidCases(unittest.TestCase):
    def test_load_sample_network(self):
        g = city()
        self.assertEqual((g.num_vertices(), g.num_edges()), (12, 22))

    def test_known_shortest_path(self):
        d, p = shortest_path(city(), "W", "J")
        self.assertAlmostEqual(d, 10.5)
        self.assertEqual(p, ["W", "D", "J"])

    def test_heap_and_array_agree(self):
        g = city()
        self.assertEqual(dijkstra_heap(g, "W")[0], dijkstra_array(g, "W")[0])

    def test_all_orders_scheduled(self):
        g = city()
        orders = sch.load_orders(os.path.join(ROOT, "data", "deliveries.csv"), g)
        plan = sch.evaluate(g, "W", sch.nearest_neighbour_route(g, "W", orders))
        self.assertEqual(len(plan["rows"]), 8)
        self.assertEqual(plan["path"][0], "W")
        self.assertEqual(plan["path"][-1], "W")

    def test_local_search_not_worse_and_optimal(self):
        g = city()
        orders = sch.load_orders(os.path.join(ROOT, "data", "deliveries.csv"), g)
        nn = sch.nearest_neighbour_route(g, "W", orders)
        opt, _ = sch.improve_route(g, "W", nn)
        self.assertLessEqual(sch.lateness_cost(g, "W", opt, sch.DistanceCache(g)),
                             sch.lateness_cost(g, "W", nn, sch.DistanceCache(g)))
        bf = sch.brute_force_route(g, "W", orders)
        self.assertEqual(sch.evaluate(g, "W", opt)["late"], sch.evaluate(g, "W", bf)["late"])

    def test_edf_order(self):
        orders = [{"id": "a", "deadline": 50}, {"id": "b", "deadline": 10}, {"id": "c", "deadline": 30}]
        self.assertEqual([o["id"] for o in sch.edf_schedule(orders)], ["b", "c", "a"])

    def test_vehicle_capacity_respected(self):
        orders = [{"id": str(i), "weight": w} for i, w in enumerate([8, 7, 6, 5, 4, 3])]
        loads, left = sch.assign_vehicles(orders, 2, 20)
        for os_ in loads.values():
            self.assertLessEqual(sum(o["weight"] for o in os_), 20)
        self.assertEqual(left, [])


class InvalidCases(unittest.TestCase):
    def test_unknown_location(self):
        with self.assertRaises(GraphError):
            shortest_path(city(), "W", "X")

    def test_negative_distance(self):
        with self.assertRaises(GraphError):
            city().add_road("H", "G", -3)

    def test_non_numeric_distance(self):
        with self.assertRaises(GraphError):
            city().add_road("H", "G", "abc")

    def test_self_loop(self):
        with self.assertRaises(GraphError):
            city().add_road("H", "H", 3)

    def test_duplicate_location(self):
        with self.assertRaises(GraphError):
            city().add_location("W", "Again")

    def test_zero_vehicles(self):
        with self.assertRaises(ValueError):
            sch.assign_vehicles([], 0, 10)


class BoundaryCases(unittest.TestCase):
    def test_same_source_and_target(self):
        self.assertEqual(shortest_path(city(), "W", "W"), (0.0, ["W"]))

    def test_single_node_graph(self):
        g = Graph(); g.add_location("A")
        self.assertEqual(dijkstra_heap(g, "A")[0], {"A": 0.0})

    def test_two_nodes_one_road(self):
        g = Graph(); g.add_location("A"); g.add_location("B"); g.add_road("A", "B", 0.1)
        self.assertEqual(shortest_path(g, "A", "B"), (0.1, ["A", "B"]))

    def test_empty_order_list(self):
        plan = sch.evaluate(city(), "W", [])
        self.assertEqual((plan["km"], plan["path"]), (0.0, ["W"]))

    def test_order_heavier_than_capacity(self):
        loads, left = sch.assign_vehicles([{"id": "big", "weight": 50}], 2, 20)
        self.assertEqual([o["id"] for o in left], ["big"])


class DisconnectedCases(unittest.TestCase):
    def setUp(self):
        self.g = city()
        self.g.add_location("M", "Dadri (no road yet)", 11, -7)

    def test_unreachable_returns_inf(self):
        d, p = shortest_path(self.g, "W", "M")
        self.assertEqual((d, p), (INF, []))

    def test_components_detected(self):
        self.assertEqual(len(self.g.components()), 2)

    def test_unreachable_order_flagged(self):
        orders = [{"id": "X1", "loc": "M", "deadline": 60, "service": 5, "weight": 1}]
        plan = sch.evaluate(self.g, "W", orders)
        self.assertEqual(plan["unreachable"], 1)

    def test_connect_then_reachable(self):
        self.g.add_road("J", "M", 6)
        self.assertAlmostEqual(shortest_path(self.g, "W", "M")[0], 16.5)


class VaryingSizes(unittest.TestCase):
    def test_random_graphs_agree(self):
        for n in (10, 100, 500, 1000):
            g = Graph.random_graph(n, seed=n)
            self.assertEqual(len(g.components()), 1)
            self.assertEqual(dijkstra_heap(g, "N0")[0], dijkstra_array(g, "N0")[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
