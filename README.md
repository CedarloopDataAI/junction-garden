# Junction Garden

Practice score 51.0. All five cities passed all three tests. Cedarloop Data AI built Junction Garden with OpenAI Codex.

I estimate service targets from the population spread, the distances between peaks and the position of the densest neighbourhood. I grow 34 layouts and refine up to six by sharing approaches, joining crossings and moving bends according to how many trips use them.

Sharing track on the approach to busy stops and comparing layouts cut the practice total from 2,045.0 to 1,891.3 km. Refining bends and adjusting service targets brought it down to 1,797.0 km.

A dispersed city with a dense suburban railway could need more coverage than my grid estimate suggests. A low average detour can also hide a long trip between two peaks with stations.

## Run it

The [practice kit](https://github.com/LordSecretive/beat-the-slime-mould) supplies the cities and the scorer. I tested with Python 3.12, NumPy 2.2.6, SciPy 1.15.3, Numba 0.61.2, NetworkX 3.4.2 and Shapely 2.1.1.

```sh
python entry.py city.json network.json
```

To repeat the five-city test, copy `entry.py` into the kit and run `python score.py` there. The program takes only the peaks and population grid as input. All random seeds are fixed.

## Where the track goes

I start with a triangulation of the peaks and try nearby connections. For each of 34 layouts, the search can remove a link, move an endpoint or exchange two pairs of endpoints. A traversal detects disconnected layouts and counts the track whose failure could cut off a peak. Shortest paths estimate the detours between populated areas.

The program refines up to six promising layouts. Two segments can share an approach to a station, crossings can become junctions and a short feeder can serve an outlying cluster. Each grid cell has a coverage count so a second line serving the same residents earns no extra credit. Moving a bend changes only the counts for the affected strips of land.

### What changed

A city with most residents far from the centre may have one large town near an edge, or several towns on opposite sides. The program now checks how far the population centre has shifted and measures the largest local concentration. It protects service to a displaced core. On widely spaced grids with dispersed residents, it can accept slightly longer journeys to save track. Grid spacing is an empirical proxy and may be misleading in a different dataset.

## Practice results

| City | Track in km | Residents near a line | Mean detour | Cut-off share | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 305.5 | 65.53% | 1.3917 | 2.10% | 33.1 |
| Madrid | 373.9 | 74.56% | 1.4032 | 2.54% | 52.6 |
| Seoul | 501.8 | 74.61% | 1.3828 | 2.13% | 45.6 |
| Vienna | 305.4 | 69.10% | 1.4245 | 19.26% | 50.2 |
| Warsaw | 310.4 | 55.08% | 1.3996 | 17.98% | 73.7 |

The earlier entry scored 51.9 on the same cities. The total length above adds the lengths rounded by the scorer.

## Development checks

I ran the program on 57 additional city extracts. All 57 passed the three service tests. The mean score was 71.20. On the 36 of those with an earlier run to compare, the mean fell from 72.68 to 67.84. Scores improved in 28, worsened in 7 and stayed level in 1. The longest local run across all 62 cities took 395.4 seconds.

I used these cities to refine the service targets. The five final cities remain unknown. The reference railways and the stations used for judging are available only to the scorer. A real project would need to account for terrain, construction costs and land use.

The development data use WorldPop 2020 population estimates, UN-adjusted, under CC BY 4.0 and railways from OpenStreetMap contributors under the ODbL. This repository contains only the entry and its documentation.
