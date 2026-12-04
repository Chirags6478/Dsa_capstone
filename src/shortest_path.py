"""Shortest path algorithms.

dijkstra_heap  : priority queue (binary heap, heapq)  -> O((V + E) log V)
dijkstra_array : linear scan for minimum (array)      -> O(V^2)
Both return (dist, prev) dictionaries.
"""
import heapq
import math

from graph import GraphError

INF = math.inf


def dijkstra_heap(graph, source):
    graph.check(source)
    dist = {v: INF for v in graph.adj}
    prev = {v: None for v in graph.adj}
    dist[source] = 0.0
    pq = [(0.0, source)]                 # min-heap of (distance, vertex)
    visited = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:                 # skip stale heap entries
            continue
        visited.add(u)
        for v, w in graph.neighbours(u):
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, prev


def dijkstra_array(graph, source):
    graph.check(source)
    dist = {v: INF for v in graph.adj}
    prev = {v: None for v in graph.adj}
    dist[source] = 0.0
    unvisited = set(graph.adj)
    while unvisited:
        u = min(unvisited, key=dist.__getitem__)   # O(V) scan
        if dist[u] == INF:
            break                                  # rest is unreachable
        unvisited.remove(u)
        for v, w in graph.neighbours(u):
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u
    return dist, prev


def build_path(prev, source, target):
    path, node = [], target
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    return path if path and path[0] == source else []


def shortest_path(graph, source, target, method="heap"):
    """Returns (distance, path). distance = inf and path = [] if unreachable."""
    graph.check(source)
    graph.check(target)
    if source == target:
        return 0.0, [source]
    algo = dijkstra_heap if method == "heap" else dijkstra_array
    dist, prev = algo(graph, source)
    if dist[target] == INF:
        return INF, []
    return dist[target], build_path(prev, source, target)


class DistanceCache:
    """Hash map cache of single-source results so repeated queries are O(1)."""

    def __init__(self, graph):
        self.graph = graph
        self.cache = {}

    def get(self, source):
        if source not in self.cache:
            self.cache[source] = dijkstra_heap(self.graph, source)
        return self.cache[source]

    def distance(self, u, v):
        return self.get(u)[0][v]

    def path(self, u, v):
        return build_path(self.get(u)[1], u, v) if u != v else [u]
