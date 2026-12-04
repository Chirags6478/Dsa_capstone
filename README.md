# Smart Delivery Route Optimization System

**Student:** Chirag | **Roll No:** 2601940060 | **Course:** MCA (AI/ML)

One connected, menu-driven Python program that represents delivery locations as a graph, finds shortest paths,
plans and schedules deliveries with greedy algorithms, improves the route with local search, and visualizes
routes and performance.

## Features
| # | Feature | Algorithm / data structure |
|---|---|---|
| 1 | Delivery network (12 Noida / Greater Noida locations, 22 roads) | Graph as adjacency list (hash map of hash maps) |
| 2 | Shortest path between two locations | Dijkstra with binary heap (`heapq`) |
| 3 | Distances from depot to all locations | Single-source Dijkstra + path reconstruction |
| 4 | Greedy route (+ fuel cost estimate) | Nearest Neighbour |
| 5 | Greedy schedule with deadlines | Earliest Deadline First (sorting) |
| 5b | Optimized route | NN + local search (2-opt + relocate), checked against brute force |
| 6 | Assign orders to vehicles | Greedy load balancing with a min-heap, capacity check |
| 7 | Visualize routes | matplotlib, PNG in `output/` |
| 8 | Benchmark | Dijkstra heap O((V+E) log V) vs array O(V^2) on 100-4000 nodes |
| 9 | Add a road | Input validation (unknown place, negative / non-numeric distance) |

## Project structure
```
delivery-route-optimizer/
├── main.py                 # menu + --demo mode (connects all modules)
├── src/
│   ├── graph.py            # Graph class, CSV loading, random graphs, connected components
│   ├── shortest_path.py    # Dijkstra (heap, array), path building, distance cache
│   ├── scheduler.py        # NN route, EDF, local search, brute force check, vehicle assignment
│   ├── visualize.py        # route maps and charts
│   └── benchmark.py        # runtime and memory comparison
├── data/                   # locations.csv, roads.csv, deliveries.csv (test data)
├── tests/test_system.py    # 23 unit tests (valid, invalid, boundary, disconnected, sizes)
└── output/                 # output traces (.txt) and images (.png)
```

## How to run
Requires Python 3.9+ and matplotlib.
```bash
pip install matplotlib
python main.py              # interactive menu
python main.py --demo       # runs every feature once and saves images in output/
python -m unittest discover -s tests -v    # run all test cases
```

## Data format
- `locations.csv`: `id,name,x,y`
- `roads.csv`: `from,to,distance_km` (two-way roads, distance must be > 0)
- `deliveries.csv`: `order_id,location,deadline_min,service_min,weight_kg`

Average speed is 25 km/h (1 km = 2.4 minutes) and fuel is costed at Rs 9 per km.

## Key results (sample data)
| Strategy | km | Late orders | Fuel cost |
|---|---|---|---|
| Nearest Neighbour | 51.7 | 1 | Rs 465 |
| Earliest Deadline First | 77.6 | 2 | Rs 698 |
| NN + Local Search | 56.5 | 0 (same as brute-force optimum) | Rs 509 |

The heap version of Dijkstra was about 50-60 times faster than the array version at 4000 locations (exact timings vary by machine).
