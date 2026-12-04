"""Visualization of routes and benchmark results (matplotlib, saved as PNG)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_route(graph, path, filename, title="Optimized route", stops=None, depot=None, order=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    drawn = set()
    for u in graph.adj:
        for v, w in graph.adj[u].items():
            if (v, u) in drawn:
                continue
            drawn.add((u, v))
            a, b = graph.locations[u], graph.locations[v]
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], color="0.75", lw=1, zorder=1)
            ax.text((a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2, f"{w:g}", fontsize=7, color="0.45")
    for i in range(len(path) - 1):
        a, b = graph.locations[path[i]], graph.locations[path[i + 1]]
        ax.annotate("", xy=(b["x"], b["y"]), xytext=(a["x"], a["y"]),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=2.2), zorder=2)
    stops = set(stops or [])
    for vid, loc in graph.locations.items():
        if vid == depot:
            ax.scatter(loc["x"], loc["y"], s=260, marker="s", color="black", zorder=3)
        elif vid in stops:
            ax.scatter(loc["x"], loc["y"], s=170, color="white", edgecolor="black", lw=2, zorder=3)
        else:
            ax.scatter(loc["x"], loc["y"], s=90, color="0.85", edgecolor="0.4", zorder=3)
        ax.text(loc["x"], loc["y"] + 0.35, f"{vid}: {loc['name']}", ha="center", fontsize=8, zorder=4)
    for k, loc_id in enumerate(order or [], start=1):     # visit order numbers
        loc = graph.locations[loc_id]
        ax.text(loc["x"] + 0.28, loc["y"] - 0.45, str(k), fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.2", fc="black", ec="black"), color="white", zorder=5)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    return filename


def plot_benchmark(results, filename):
    sizes = [r["n"] for r in results]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sizes, [r["heap_ms"] for r in results], "-o", color="black", label="Dijkstra + binary heap  O((V+E) log V)")
    ax.plot(sizes, [r["array_ms"] for r in results], "--s", color="0.5", label="Dijkstra + array scan  O(V^2)")
    ax.set_xlabel("Number of locations (V)"); ax.set_ylabel("Time (ms)")
    ax.set_title("Shortest path runtime vs graph size", fontweight="bold")
    ax.legend(frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(filename, dpi=150); plt.close(fig)
    return filename


def plot_compare(labels, km, late, filename):
    import numpy as np
    x = np.arange(len(labels)); w = 0.38
    fig, ax1 = plt.subplots(figsize=(7, 4))
    b1 = ax1.bar(x - w / 2, km, w, color="white", edgecolor="black", hatch="//", label="Total distance (km)")
    ax2 = ax1.twinx()
    b2 = ax2.bar(x + w / 2, late, w, color="black", label="Late deliveries")
    for r in b1: ax1.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{r.get_height():.1f}", ha="center", va="bottom")
    for r in b2: ax2.text(r.get_x() + r.get_width() / 2, r.get_height(), int(r.get_height()), ha="center", va="bottom")
    ax1.set_xticks(x, labels); ax1.set_ylabel("km"); ax2.set_ylabel("late orders")
    ax2.set_ylim(0, max(late + [1]) * 1.4)
    fig.tight_layout()
    ax1.set_ylim(0, max(km) * 1.2)
    ax1.set_title("Routing strategies compared", fontweight="bold")
    fig.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.25, top=0.9)
    fig.savefig(filename, dpi=150); plt.close(fig)
    return filename
