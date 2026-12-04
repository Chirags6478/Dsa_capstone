"""Graph module: delivery locations (vertices) and roads (weighted edges).

Data structures
- dict (hash map)   : id -> location info, O(1) lookup
- adjacency list    : dict of dicts  {u: {v: distance}}, O(V + E) space
"""
import csv
import random


class GraphError(ValueError):
    """Raised for invalid graph input (unknown location, bad weight, ...)."""


class Graph:
    def __init__(self):
        self.locations = {}   # id -> {"name": str, "x": float, "y": float}
        self.adj = {}         # id -> {neighbour_id: distance_km}

    # ---------- building ----------
    def add_location(self, loc_id, name=None, x=0.0, y=0.0):
        loc_id = str(loc_id).strip()
        if not loc_id:
            raise GraphError("Location id cannot be empty")
        if loc_id in self.locations:
            raise GraphError(f"Location '{loc_id}' already exists")
        self.locations[loc_id] = {"name": name or loc_id, "x": float(x), "y": float(y)}
        self.adj[loc_id] = {}

    def add_road(self, u, v, distance):
        u, v = str(u).strip(), str(v).strip()
        for node in (u, v):
            if node not in self.adj:
                raise GraphError(f"Unknown location '{node}'")
        if u == v:
            raise GraphError("A road cannot start and end at the same location")
        try:
            d = float(distance)
        except (TypeError, ValueError):
            raise GraphError(f"Distance '{distance}' is not a number")
        if d <= 0:
            raise GraphError(f"Distance must be positive, got {d}")
        self.adj[u][v] = d          # undirected road
        self.adj[v][u] = d

    def remove_road(self, u, v):
        if v not in self.adj.get(u, {}):
            raise GraphError(f"No road between '{u}' and '{v}'")
        del self.adj[u][v]
        del self.adj[v][u]

    # ---------- info ----------
    def name(self, loc_id):
        return self.locations[loc_id]["name"]

    def num_vertices(self):
        return len(self.adj)

    def num_edges(self):
        return sum(len(n) for n in self.adj.values()) // 2

    def neighbours(self, u):
        return self.adj[u].items()

    def check(self, loc_id):
        if loc_id not in self.adj:
            raise GraphError(f"Unknown location '{loc_id}'")

    def components(self):
        """Connected components using BFS - used to detect disconnected graphs."""
        seen, comps = set(), []
        for start in self.adj:
            if start in seen:
                continue
            comp, queue = [], [start]
            seen.add(start)
            while queue:
                u = queue.pop()
                comp.append(u)
                for v in self.adj[u]:
                    if v not in seen:
                        seen.add(v)
                        queue.append(v)
            comps.append(sorted(comp))
        return comps

    # ---------- loading ----------
    @classmethod
    def from_csv(cls, locations_file, roads_file):
        g = cls()
        with open(locations_file, newline="") as f:
            for row in csv.DictReader(f):
                g.add_location(row["id"], row["name"], row["x"], row["y"])
        with open(roads_file, newline="") as f:
            for row in csv.DictReader(f):
                g.add_road(row["from"], row["to"], row["distance_km"])
        return g

    @classmethod
    def random_graph(cls, n, avg_degree=4, seed=1):
        """Random connected graph used for benchmarking (n vertices)."""
        rnd = random.Random(seed)
        g = cls()
        for i in range(n):
            g.add_location(f"N{i}", f"N{i}", rnd.uniform(0, 100), rnd.uniform(0, 100))
        ids = list(g.adj)
        for i in range(1, n):                      # spanning tree -> connected
            g.add_road(ids[i], ids[rnd.randrange(i)], round(rnd.uniform(1, 20), 2))
        extra = max(0, n * avg_degree // 2 - (n - 1))
        while extra > 0:
            u, v = rnd.sample(ids, 2)
            if v not in g.adj[u]:
                g.add_road(u, v, round(rnd.uniform(1, 20), 2))
                extra -= 1
        return g
