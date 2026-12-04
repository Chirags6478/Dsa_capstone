"""Benchmark: Dijkstra with heap vs array on random graphs of increasing size."""
import time
import tracemalloc

from graph import Graph
from shortest_path import dijkstra_heap, dijkstra_array

SIZES = [100, 250, 500, 1000, 2000, 4000]


def time_it(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t)
    return best * 1000


def run(sizes=SIZES):
    results = []
    for n in sizes:
        g = Graph.random_graph(n, avg_degree=4, seed=n)
        src = "N0"
        h = time_it(dijkstra_heap, g, src)
        a = time_it(dijkstra_array, g, src, repeat=1 if n >= 2000 else 3)
        same = dijkstra_heap(g, src)[0] == dijkstra_array(g, src)[0]
        tracemalloc.start()
        dijkstra_heap(g, src)
        peak = tracemalloc.get_traced_memory()[1] / 1024
        tracemalloc.stop()
        results.append({"n": n, "e": g.num_edges(), "heap_ms": h, "array_ms": a,
                        "speedup": a / h if h else 0, "same": same, "peak_kb": peak})
    return results


def print_table(results):
    print(f"{'V':>6} {'E':>6} {'Heap (ms)':>10} {'Array (ms)':>11} {'Speed-up':>9} {'Mem (KB)':>9} {'Same result':>12}")
    print("-" * 68)
    for r in results:
        print(f"{r['n']:>6} {r['e']:>6} {r['heap_ms']:>10.2f} {r['array_ms']:>11.2f} {r['speedup']:>8.1f}x "
              f"{r['peak_kb']:>9.1f} {str(r['same']):>12}")
