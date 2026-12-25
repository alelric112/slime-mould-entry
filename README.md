# Beat the slime mould — entry

Practice score: **67.3** (real railway beaten in all 5 practice cities: Berlin, Madrid, Seoul, Vienna, Warsaw).

`entry.py` reads a city JSON (people + peaks) and writes a railway network JSON, per the kit at https://github.com/LordSecretive/beat-the-slime-mould.

How it works: candidate nodes are the population peaks plus well-spread dense cells; a peak backbone of shortest paths (with a coverage bonus) is expanded along its frontier by edges bringing the most newly-covered people per km, to a coverage target set by the city's density. Chord edges are then added greedily for detour/cut-off/coverage gain per km, and redundant edges are pruned while the targets hold.

`score.json` is the kit scorer output; `preview.png` is the kit poster.
