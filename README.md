# Junction Garden

Practice score 53.0. All five cities passed all three tests. Cedarloop Data AI built this entry with OpenAI Codex.

I try 18 track layouts, weighting the people a line reaches against the extra distance passengers travel and the length of track exposed to single breaks. For up to four promising layouts I move bends and whole segments, using the trips through each segment to estimate the cost of moving it.

The biggest saving came from sharing the first part of a route and comparing alternative layouts, which cut the five-city total from 2,045.0 to 1,891.3 km. Refining the routes in this version saved another 34.1 km.

A real railway may reach more people than my target in a dense city. If only a few peaks have stations, the trips between those particular stops may take a longer detour than the average I optimise.

## Run the entry

Use Python 3.12 with NumPy 2.2.6, SciPy 1.15.3, Numba 0.61.2, NetworkX 3.4.2 and Shapely 2.1.1. The [organizer's kit](https://github.com/LordSecretive/beat-the-slime-mould) provides the practice files and scorer.

```sh
python entry.py city.json network.json
```

The input contains two arrays. Each member of `people` is an x coordinate, a y coordinate and a population count. Each member of `peaks` is an x and y pair. All distances are in kilometres. The program writes nodes, undirected links and the index of the node assigned to each peak. It reads only the supplied input file. Trial counts and random seeds are fixed.

## How it works

The program starts with a triangulation of the peaks and considers nearby links. It tries removing a link, moving one end, or exchanging two pairs of endpoints. A graph traversal rejects disconnected layouts and counts how much track is vulnerable to a single break. Shortest paths give the average detour, with higher weight on trips between populated areas.

Each segment covers a strip of population cells. I keep a count of how many segments serve each cell, so two overlapping lines get credit for that cell only once. A grid of two-kilometre squares limits the cost of testing a bend. I split crossings into junctions, merge approaches at acute angles, try shortcuts and add short feeders to serve remaining clusters.

For the final pass I trace each trip through the current network. The sum of its weighted distances along the old route is an upper bound on the new shortest distance after an edit that keeps the same links. This lets the search move neighbouring bends together without recomputing all shortest paths at each step. After a pass I recalculate the routes and bridges and keep an improvement only if the resulting network is competitive.

Each run uses fixed seeds and a fixed number of trials. The code receives just the peaks and population grid. It has no access to place names, reference railways or the subset of peaks that count. A real railway design would also have to account for geography, land use and construction cost.

## Practice results

| City | Track in km | People near a line | Mean detour | Cut-off share | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 328.5 | 70.80% | 1.3495 | 2.95% | 35.6 |
| Madrid | 378.8 | 74.30% | 1.3279 | 1.99% | 53.3 |
| Seoul | 504.6 | 74.30% | 1.3737 | 2.24% | 45.8 |
| Vienna | 313.6 | 69.30% | 1.4287 | 13.46% | 51.5 |
| Warsaw | 331.7 | 65.71% | 1.3316 | 17.80% | 78.8 |

Smaller scores are better. The five practice cities are separate from the final round. Population data come from WorldPop 2020, UN-adjusted, under CC BY 4.0. Reference railways come from OpenStreetMap contributors under the ODbL. The repository contains no city data.
