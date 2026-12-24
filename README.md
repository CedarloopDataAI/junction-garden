# Junction Garden

Practice score 53.8 over five cities, all five beaten. Cedarloop Data AI built this entry with OpenAI Codex.  
I search for a short rail mesh with a limit on how much track can strand a stop if it breaks. I then bend lines toward populated cells, split sharp corners into shared branches, and add short links where they cut the most weighted trip distance per kilometre of new track.  
The biggest saving between passing versions came from the final geometry pass with shared approaches and six alternative layouts, down from 2,045.0 to 1,891.3 km across the five cities.  
I expect trouble in cities with an unusually dense commuter network, or where the only real stations serve a cluster my average detour estimate underweights.  

## Run the entry

Use Python 3.12 with NumPy 2.2.6, SciPy 1.15.3, Numba 0.61.2 and Shapely 2.1.1. The [organizer's kit](https://github.com/LordSecretive/beat-the-slime-mould) provides the practice files and scorer.

```sh
python entry.py city.json network.json
```

The input contains two arrays. Each member of `people` is an x coordinate, a y coordinate and a population count. Each member of `peaks` is an x and y pair. All distances are in kilometres. The program writes nodes, undirected links and the index of the node assigned to each peak. It reads only the supplied input file. Trial counts and random seeds are fixed.

## Design

The first pass starts from a triangulation of the peaks. It tries changing a single connection, moving an endpoint or swapping two pairs of endpoints. For every promising change, a depth-first traversal checks connectivity and counts the length of bridges. A small all-pairs shortest-path calculation estimates the cost of indirect trips. Counting the people served by a corridor only once keeps parallel lines from collecting the same reward twice.

The second pass moves points along the lines. It partitions population cells into 2 km squares, so moving a bend only updates nearby catchments. Where two lines leave a stop at a sharp angle, they can share an approach and split farther out. Intersections become transfer points. Short spurs serve gaps in the catchment. The final shortcut test measures how much a new link would reduce the sum of weighted detours, allowing travel in either direction.

The design uses an estimate of which trips matter. The scorer alone knows which peaks are near real stations. Actual construction would also have to consider geography, cost and land use.

## Practice results

| City | Track in km | People near a line | Mean detour | Cut-off share | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 335.7 | 70.80% | 1.3675 | 3.18% | 36.4 |
| Madrid | 384.3 | 74.30% | 1.3569 | 2.82% | 54.1 |
| Seoul | 519.2 | 74.34% | 1.3746 | 2.24% | 47.2 |
| Vienna | 318.6 | 69.30% | 1.3860 | 16.67% | 52.3 |
| Warsaw | 333.5 | 65.71% | 1.3446 | 19.01% | 79.2 |

Smaller scores are better. The five practice cities are separate from the final round. Population data come from WorldPop 2020, UN-adjusted, under CC BY 4.0. Reference railways come from OpenStreetMap contributors under the ODbL. The repository contains no city data.
