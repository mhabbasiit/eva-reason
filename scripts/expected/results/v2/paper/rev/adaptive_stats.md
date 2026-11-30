# EVA-Reason vs Static Relevant-Evidence — matched inference on the frozen L3 items

Descriptive audit; no causal claim. Same tests, implementations and seeds as the paper's primary statistics.

| Cell | n items | n subjects | EVA | Static | Δ (pp) | item 95% CI | McNemar p (item, exact) | subject-cluster 95% CI | sign-flip p (subject) |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| L3 | 225 | 162 | 89.3 | 88.9 | +0.4 | [-4.4, +5.3] | 1.0000 | [-4.8, +5.7] | 1.0000 |
| Overall | 939 | 510 | 96.4 | 94.6 | +1.8 | [+0.2, +3.4] | 0.0363 | [+0.2, +3.5] | 0.0499 |

Discordant L3 items: **17 EVA-only / 16 Static-only** (both correct 184, both wrong 8); 32 subjects contribute a non-zero paired difference.

## The 33 discordant L3 items by family

| Family | EVA-only | Static-only |
|---|---:|---:|
| Anatomy | 1 | 0 |
| Presence | 0 | 6 |
| Reasoning | 16 | 10 |

## By status of the static relevance mapping


| Static mapping | L3 items | EVA correct | Static correct | EVA-only | Static-only |
|---|---:|---:|---:|---:|---:|
| empty | 26 | 23 | 21 | 3 | 1 |
| incomplete | 113 | 92 | 94 | 13 | 15 |
| complete | 86 | 86 | 85 | 1 | 0 |

## What the 17 EVA-only items acquired

| | n |
|---|---:|
| acquired at least one measurement outside the static plan | 16 |
| …and that extra measurement satisfies a required concept the in-plan calls do not (relevant under the frozen rule) | 9 |
| static mapping was empty | 3 |
| static mapping was incomplete | 13 |
| static mapping was complete | 1 |

Correction: An earlier pass (adaptive_audit.json, A1) compared the two call sets as raw strings; the static plan is serialised as tool({json}) and EVA's calls as tool(k='v'), so every EVA call appeared 'outside the plan'. Both sides are canonicalised here.

## What the 16 Static-only items show

| | n |
|---|---:|
| EVA never satisfied every required concept (acquisition/stopping) | 12 |
| EVA satisfied every required concept but answered wrongly | 3 |


