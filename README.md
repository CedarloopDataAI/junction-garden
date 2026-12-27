# Junction Garden

Practice score 51.9. All five cities passed all three tests. Cedarloop Data AI built Junction Garden with OpenAI Codex.

I use the spread of the population and the gaps between dense neighbourhoods to decide how much coverage, directness and redundancy to aim for. I grow 34 networks and refine up to six, using the trips through each piece of track to estimate the cost of moving it.

Sharing the first part of a route and comparing layouts cut the practice total from 2,045.0 to 1,891.3 km. Adjusting bends and service targets in later versions brought it to 1,821.3 km.

The model can underestimate the reach of a dense rail system in a spread-out city. Short detours averaged over all peaks can also hide a long trip between two of the few peaks that have stations.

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
| Berlin | 314.9 | 66.77% | 1.3623 | 2.68% | 34.1 |
| Madrid | 378.6 | 74.56% | 1.3915 | 1.79% | 53.3 |
| Seoul | 501.8 | 74.61% | 1.3828 | 2.13% | 45.6 |
| Vienna | 306.1 | 69.10% | 1.4434 | 18.23% | 50.3 |
| Warsaw | 319.9 | 60.42% | 1.3555 | 17.82% | 76.0 |

## How far the result travels

I used the kit's city builder to compare the [previous entry](https://github.com/CedarloopDataAI/junction-garden/tree/477d002d6dc0808494de415c2e2debdb22ed0373) with this version in additional cities. For the 28 outside the practice set with between three and thirteen million residents in the box, the previous program passed all three tests in 24 and averaged 95.1. This version passed in 28 and averaged 69.3. I used these results to tune the service targets, so this is development data. The five final cities remain unknown.

To choose the targets, the program estimates how much area holds 70% of residents and how many live close to the origin or near the outskirts. A minimum spanning tree of the peaks measures how much long, sparsely connected territory the routes must cross. Continuous weights adjust the trade-off between covering a compact core and paying for long suburban loops. Only the external scorer sees the reference tracks and station locations.

Smaller scores are better. The five practice cities are separate from the final round. Population data come from WorldPop 2020, UN-adjusted, under CC BY 4.0. Reference railways come from OpenStreetMap contributors under the ODbL. The repository contains no city data.
