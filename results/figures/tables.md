# results tables

## unseen test seeds

| network | test mean | better/equal/worse than ring | diameter | avg shortest path | max degree |
|---|---|---|---|---|---|
| ring | 0.873 | | 4 | 2.286 | 2 |
| star+1 edge | 0.984 | 10/0/0 | 2 | 1.714 | 7 |
| evolved run 1 | 0.991 | 10/0/0 | 3 | 1.929 | 5 |
| evolved run 2 | 0.963 | 10/0/0 | 4 | 2.071 | 3 |
| evolved run 3 | 0.989 | 10/0/0 | 3 | 1.929 | 5 |

mean difference to ring: +0.107 (sd 0.016 over 3 runs)

## llm accuracy lost vs perfect forwarding

| most neighbours | simulations | mean loss |
|---|---|---|
| 2 | 16 | 0.0020 |
| 3 | 100 | 0.0056 |
| 4 | 69 | 0.0063 |
| 5 | 80 | 0.0123 |
| 6 | 3 | 0.0208 |

## deterministic runs (30)

best fitness: mean 0.993, min 0.938, runs reaching 1.0: 25
max degree of the best networks: 3: 3, 4: 14, 5: 9, 6: 4
