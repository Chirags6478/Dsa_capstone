"""Greedy route planning and delivery scheduling.

nearest_neighbour_route : greedy - always drive to the closest unvisited stop
edf_schedule            : greedy - Earliest Deadline First order
assign_vehicles         : greedy - give each order to the least-loaded vehicle (min-heap)
"""
import csv
import heapq

from graph import GraphError
from shortest_path import DistanceCache, INF

SPEED_KMPH = 25.0          # average city speed (Noida traffic)
FUEL_RS_PER_KM = 9.0       # assumed fuel cost per km


def travel_min(km):
    return km / SPEED_KMPH * 60.0


def load_orders(path, graph):
    orders = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["location"] not in graph.adj:
                raise GraphError(f"Order {row['order_id']}: unknown location {row['location']}")
            orders.append({"id": row["order_id"], "loc": row["location"],
                           "deadline": float(row["deadline_min"]), "service": float(row["service_min"]),
                           "weight": float(row["weight_kg"])})
    return orders


def evaluate(graph, depot, order_seq, cache=None):
    """Simulate a route through orders in the given sequence and back to depot."""
    cache = cache or DistanceCache(graph)
    t, km, cur, rows, full_path = 0.0, 0.0, depot, [], [depot]
    for o in order_seq:
        d = cache.distance(cur, o["loc"])
        if d == INF:
            rows.append({**o, "arrive": None, "late": None, "status": "UNREACHABLE"})
            continue
        km += d
        t += travel_min(d)
        late = max(0.0, t - o["deadline"])
        rows.append({**o, "arrive": t, "late": late, "status": "LATE" if late > 0 else "ON TIME"})
        full_path += cache.path(cur, o["loc"])[1:]
        t += o["service"]
        cur = o["loc"]
    back = cache.distance(cur, depot)
    if back < INF:
        km += back
        t += travel_min(back)
        full_path += cache.path(cur, depot)[1:]
    return {"rows": rows, "km": km, "minutes": t, "path": full_path,
            "late": sum(1 for r in rows if r["status"] == "LATE"),
            "unreachable": sum(1 for r in rows if r["status"] == "UNREACHABLE")}


def nearest_neighbour_route(graph, depot, orders, cache=None):
    cache = cache or DistanceCache(graph)
    remaining, seq, cur = list(orders), [], depot
    while remaining:
        nxt = min(remaining, key=lambda o: (cache.distance(cur, o["loc"]), o["id"]))
        seq.append(nxt)
        remaining.remove(nxt)
        if cache.distance(cur, nxt["loc"]) < INF:
            cur = nxt["loc"]
    return seq


def edf_schedule(orders):
    return sorted(orders, key=lambda o: (o["deadline"], o["id"]))


def assign_vehicles(orders, n_vehicles, capacity_kg):
    """Greedy: heaviest order first, put it on the vehicle with least load that can carry it."""
    if n_vehicles <= 0:
        raise ValueError("Number of vehicles must be at least 1")
    heap = [(0.0, i) for i in range(n_vehicles)]       # (current load, vehicle id)
    loads = {i: [] for i in range(n_vehicles)}
    unassigned = []
    for o in sorted(orders, key=lambda o: -o["weight"]):
        popped, placed = [], False
        while heap:
            load, vid = heapq.heappop(heap)
            if load + o["weight"] <= capacity_kg:
                loads[vid].append(o)
                heapq.heappush(heap, (load + o["weight"], vid))
                placed = True
                break
            popped.append((load, vid))
        for item in popped:
            heapq.heappush(heap, item)
        if not placed:
            unassigned.append(o)
    return loads, unassigned


def lateness_cost(graph, depot, seq, cache):
    """Objective: first total minutes late, then total km (lower is better)."""
    p = evaluate(graph, depot, seq, cache)
    return (round(sum(r["late"] or 0 for r in p["rows"]), 6), round(p["km"], 6))


def improve_route(graph, depot, seq, cache=None, max_rounds=500):
    """Local search on a greedy route: 2-opt (reverse a segment) + relocate (move one order).
    Accepts the first move that lowers the cost, repeats until no move helps (local optimum)."""
    cache = cache or DistanceCache(graph)
    best = list(seq)
    best_cost = lateness_cost(graph, depot, best, cache)
    rounds = 0
    improved = True
    while improved and rounds < max_rounds:
        improved = False
        rounds += 1
        n = len(best)
        moves = []
        for i in range(n - 1):
            for j in range(i + 1, n):
                moves.append(best[:i] + best[i:j + 1][::-1] + best[j + 1:])
        for i in range(n):
            for j in range(n):
                if i != j:
                    s = best[:i] + best[i + 1:]
                    s.insert(j, best[i])
                    moves.append(s)
        for s in moves:
            c = lateness_cost(graph, depot, s, cache)
            if c < best_cost:
                best, best_cost, improved = s, c, True
                break
    return best, rounds


def brute_force_route(graph, depot, orders, cache=None):
    """Exact answer by trying every order (n!) - only for n <= 8, used to verify the greedy result."""
    from itertools import permutations
    if len(orders) > 8:
        raise ValueError("Brute force is limited to 8 orders (8! = 40320 routes)")
    cache = cache or DistanceCache(graph)
    return min(permutations(orders), key=lambda p: lateness_cost(graph, depot, p, cache))
