"""Smart Delivery Route Optimization System - main program (menu driven).

Run:   python main.py            interactive menu
       python main.py --demo     run every feature once (used for output traces)
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from graph import Graph, GraphError                       # noqa: E402
from shortest_path import shortest_path, DistanceCache, dijkstra_heap, INF  # noqa: E402
import scheduler as sch                                    # noqa: E402
import visualize as viz                                    # noqa: E402
import benchmark                                           # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")
DEPOT = "W"


def line(t=""):
    print("\n" + "=" * 64 + f"\n {t}\n" + "=" * 64)


class App:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True)
        self.g = Graph.from_csv(os.path.join(DATA, "locations.csv"), os.path.join(DATA, "roads.csv"))
        self.orders = sch.load_orders(os.path.join(DATA, "deliveries.csv"), self.g)
        self.cache = DistanceCache(self.g)

    def reset_cache(self):
        self.cache = DistanceCache(self.g)

    # 1
    def show_graph(self):
        line("1. DELIVERY NETWORK")
        print(f"Locations: {self.g.num_vertices()}   Roads: {self.g.num_edges()}   "
              f"Connected parts: {len(self.g.components())}")
        for u in self.g.adj:
            nb = ", ".join(f"{v}({w:g} km)" for v, w in sorted(self.g.adj[u].items()))
            print(f"  {u} {self.g.name(u):<20} -> {nb}")

    # 2
    def path(self, s, t):
        line(f"2. SHORTEST PATH  {s} -> {t}")
        try:
            d, p = shortest_path(self.g, s, t)
        except GraphError as e:
            print("Error:", e)
            return
        if d == INF:
            print(f"No route: {t} cannot be reached from {s} (graph is disconnected)")
        else:
            print("Route   :", " -> ".join(f"{x}({self.g.name(x)})" for x in p))
            print(f"Distance: {d:.1f} km   Approx. time: {sch.travel_min(d):.0f} min")

    # 3
    def all_from_depot(self):
        line("3. SHORTEST DISTANCE FROM DEPOT TO EVERY LOCATION")
        dist, _ = dijkstra_heap(self.g, DEPOT)
        print(f"{'Loc':<4}{'Name':<22}{'km':>6}  Path")
        for v in sorted(dist, key=dist.get):
            p = self.cache.path(DEPOT, v)
            print(f"{v:<4}{self.g.name(v):<22}{dist[v]:>6.1f}  {'-'.join(p)}")

    def _print_plan(self, title, plan):
        print(f"{'Order':<6}{'Loc':<4}{'Arrive(min)':>12}{'Deadline':>9}{'Late':>6}  Status")
        for r in plan["rows"]:
            arr = f"{r['arrive']:.0f}" if r["arrive"] is not None else "-"
            late = f"{r['late']:.0f}" if r["late"] is not None else "-"
            print(f"{r['id']:<6}{r['loc']:<4}{arr:>12}{r['deadline']:>9.0f}{late:>6}  {r['status']}")
        print(f"Total distance: {plan['km']:.1f} km | Total time: {plan['minutes']:.0f} min | "
              f"Late: {plan['late']} | Unreachable: {plan['unreachable']}")
        print(f"Estimated fuel cost: Rs {plan['km'] * sch.FUEL_RS_PER_KM:.0f} "
              f"(Rs {sch.FUEL_RS_PER_KM:g}/km)")
        print("Full path:", " -> ".join(plan["path"]))

    # 4 and 5
    def plan_routes(self, draw=True):
        line("4. GREEDY ROUTE - NEAREST NEIGHBOUR")
        nn = sch.evaluate(self.g, DEPOT, sch.nearest_neighbour_route(self.g, DEPOT, self.orders, self.cache), self.cache)
        self._print_plan("NN", nn)
        line("5. GREEDY SCHEDULE - EARLIEST DEADLINE FIRST")
        edf = sch.evaluate(self.g, DEPOT, sch.edf_schedule(self.orders), self.cache)
        self._print_plan("EDF", edf)
        line("5b. OPTIMIZED - NEAREST NEIGHBOUR + LOCAL SEARCH (2-opt + relocate)")
        t0 = time.perf_counter()
        seq, rounds = sch.improve_route(self.g, DEPOT, sch.nearest_neighbour_route(self.g, DEPOT, self.orders, self.cache), self.cache)
        t_ls = (time.perf_counter() - t0) * 1000
        opt = sch.evaluate(self.g, DEPOT, seq, self.cache)
        self._print_plan("OPT", opt)
        print(f"Local search: {rounds} improvement rounds in {t_ls:.1f} ms")
        if len(self.orders) <= 8:
            t0 = time.perf_counter()
            bf = sch.evaluate(self.g, DEPOT, sch.brute_force_route(self.g, DEPOT, self.orders, self.cache), self.cache)
            t_bf = (time.perf_counter() - t0) * 1000
            same = (round(bf["km"], 6), bf["late"]) == (round(opt["km"], 6), opt["late"])
            print(f"Check vs brute force ({len(self.orders)}! = {math.factorial(len(self.orders))} routes, {t_bf:.0f} ms): best = {bf['km']:.1f} km, "
                  f"{bf['late']} late -> optimized route is {'OPTIMAL' if same else 'NOT optimal'}")
        print("\nSUMMARY")
        print(f"{'Strategy':<34}{'km':>7}{'Late':>6}{'Late min':>10}{'Time(min)':>11}{'Fuel Rs':>9}")
        rows = [("Nearest Neighbour (greedy)", nn), ("Earliest Deadline First (greedy)", edf),
                ("NN + Local Search (optimized)", opt)]
        for name, p in rows:
            lm = sum(r["late"] or 0 for r in p["rows"])
            print(f"{name:<34}{p['km']:>7.1f}{p['late']:>6}{lm:>10.0f}{p['minutes']:>11.0f}"
                  f"{p['km'] * sch.FUEL_RS_PER_KM:>9.0f}")
        print("Recommended: NN + Local Search - all orders on time")
        if draw:
            stops = [o["loc"] for o in self.orders]
            viz.plot_route(self.g, nn["path"], os.path.join(OUT, "route_nearest_neighbour.png"),
                           f"Nearest Neighbour route ({nn['km']:.1f} km, {nn['late']} late)", stops, DEPOT,
                           [r["loc"] for r in nn["rows"]])
            viz.plot_route(self.g, edf["path"], os.path.join(OUT, "route_edf.png"),
                           f"Earliest Deadline First route ({edf['km']:.1f} km, {edf['late']} late)", stops, DEPOT,
                           [r["loc"] for r in edf["rows"]])
            viz.plot_route(self.g, opt["path"], os.path.join(OUT, "route_optimized.png"),
                           f"Optimized route ({opt['km']:.1f} km, {opt['late']} late)", stops, DEPOT,
                           [r["loc"] for r in opt["rows"]])
            viz.plot_compare(["Nearest\nNeighbour", "Earliest\nDeadline First", "NN + Local\nSearch"],
                             [nn["km"], edf["km"], opt["km"]], [nn["late"], edf["late"], opt["late"]],
                             os.path.join(OUT, "strategy_compare.png"))
            print("Saved: output/route_nearest_neighbour.png, route_edf.png, route_optimized.png, strategy_compare.png")
        return nn, edf

    # 6
    def vehicles(self, n=2, cap=20):
        line(f"6. VEHICLE ASSIGNMENT (greedy, {n} vehicles, capacity {cap} kg)")
        try:
            loads, left = sch.assign_vehicles(self.orders, n, cap)
        except ValueError as e:
            print("Error:", e)
            return
        for vid, os_ in loads.items():
            seq = sch.nearest_neighbour_route(self.g, DEPOT, os_, self.cache)
            plan = sch.evaluate(self.g, DEPOT, seq, self.cache)
            print(f"Vehicle {vid + 1}: load {sum(o['weight'] for o in os_):.0f} kg | orders "
                  f"{', '.join(o['id'] for o in seq)} | {plan['km']:.1f} km | late {plan['late']}")
            print("   path:", " -> ".join(plan["path"]))
        if left:
            print("Not assigned (too heavy):", ", ".join(o["id"] for o in left))

    # 7
    def visualize_path(self, s, t):
        line(f"7. VISUALIZE SHORTEST PATH {s} -> {t}")
        try:
            d, p = shortest_path(self.g, s, t)
        except GraphError as e:
            print("Error:", e)
            return
        f = viz.plot_route(self.g, p, os.path.join(OUT, f"path_{s}_{t}.png"),
                           f"Shortest path {s} -> {t} ({d:.1f} km)", [t], s)
        print("Saved:", os.path.relpath(f, BASE))

    # 8
    def bench(self, sizes=None):
        line("8. BENCHMARK: DIJKSTRA HEAP vs ARRAY")
        res = benchmark.run(sizes or benchmark.SIZES)
        benchmark.print_table(res)
        viz.plot_benchmark(res, os.path.join(OUT, "benchmark.png"))
        print("Saved: output/benchmark.png")
        return res

    # 9
    def add_road(self, u, v, d):
        line(f"9. ADD ROAD {u} - {v} ({d} km)")
        try:
            self.g.add_road(u, v, d)
            self.reset_cache()
            print("Road added. Roads now:", self.g.num_edges())
        except GraphError as e:
            print("Error:", e)


def ask(msg):
    return input(msg).strip()


def menu():
    app = App()
    while True:
        print("\n====== SMART DELIVERY ROUTE OPTIMIZATION SYSTEM ======")
        print("1. Show delivery network          6. Assign orders to vehicles")
        print("2. Shortest path between 2 places 7. Visualize a shortest path")
        print("3. Distances from depot           8. Benchmark (graph sizes)")
        print("4/5. Plan route + schedule        9. Add a road")
        print("0. Exit")
        try:
            c = ask("Enter choice: ")
            if c == "1": app.show_graph()
            elif c == "2": app.path(ask("From id: ").upper(), ask("To id: ").upper())
            elif c == "3": app.all_from_depot()
            elif c in ("4", "5"): app.plan_routes()
            elif c == "6": app.vehicles(int(ask("Vehicles: ")), float(ask("Capacity kg: ")))
            elif c == "7": app.visualize_path(ask("From id: ").upper(), ask("To id: ").upper())
            elif c == "8": app.bench()
            elif c == "9": app.add_road(ask("From id: ").upper(), ask("To id: ").upper(), ask("Distance km: "))
            elif c == "0":
                print("Goodbye!")
                break
            else:
                print("Invalid choice, enter 0-9")
        except ValueError:
            print("Error: please enter a valid number")
        except (EOFError, KeyboardInterrupt):
            print("\nInput closed - exiting.")
            break


def demo():
    app = App()
    app.show_graph()
    app.path("W", "J")
    app.path("F", "I")
    app.path("W", "X")
    app.all_from_depot()
    app.plan_routes()
    app.vehicles(3, 16)
    app.visualize_path("F", "J")
    app.add_road("W", "Z", 4)
    app.add_road("H", "G", -3)
    app.bench()


if __name__ == "__main__":
    demo() if "--demo" in sys.argv else menu()
