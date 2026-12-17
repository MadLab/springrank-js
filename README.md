# SpringRank in JavaScript

SpringRank turns weighted, directed comparisons into scores and head-to-head probabilities. It can rank a group from wins and losses even when only some pairs have met. The package runs in Node.js and in the browser with zero runtime dependencies.

[npm package](https://www.npmjs.com/package/@madlab/springrank-js) · [Changelog](https://github.com/MadLab/springrank-js/blob/main/CHANGELOG.md)

## Install

```sh
npm install @madlab/springrank-js
```

```js
import {fitSpringRank} from "@madlab/springrank-js";

const model = fitSpringRank([
  {winner: "Ari", loser: "Sam", weight: 3},
  {winner: "Sam", loser: "Ari"},
  {winner: "Sam", loser: "Drew", weight: 2},
  {winner: "Drew", loser: "Ari"},
]);

console.log(model.scores.get("Ari"));
console.log(model.predict("Ari", "Sam"));
console.log(model.diagnostics.converged);
```

The solver converges with a score of `0.1905` for Ari and `0.0476` for Sam. Those scores measure relative strength in this group. Call `predict` to turn the difference into a win probability. Here Ari has a **57.4%** chance of beating Sam.

Node.js 20 and newer can import the package directly. In a browser without a bundler, serve `src/index.js` as an ES module and import it from its URL.

## API

`fitSpringRank(comparisons, options?)` returns a score map, the effective `beta`, a `predict(a, b)` function, and diagnostics with `iterations`, `converged`, and `relativeResidual`.

Each comparison records a winner and loser as nonempty string IDs. Its weight defaults to 1 and can be any finite, nonnegative number. Repeated edges add their weights. Zero-weight edges and self-comparisons register IDs and contribute zero evidence. Scores are in SpringRank units, with larger values indicating stronger players.

| Option | Meaning |
| --- | --- |
| `players` | Additional IDs to include as isolated players. Defaults to an empty array. |
| `alpha` | Nonnegative L2 regularization. The default of 0 uses unregularized SpringRank. Positive values shrink scores toward zero. Keep the weight scale consistent when comparing fits with a fixed alpha. |
| `beta` | Optional fixed, nonnegative inverse temperature. At zero, every probability is 0.5. |
| `maxBeta` | Upper bound for automatic beta estimation. Defaults to 20. A supplied fixed beta takes precedence. |
| `tolerance` | Target relative residual for the sparse linear solve. Defaults to `1e-10`. |
| `maxIterations` | Maximum number of solver iterations. Defaults to the greater of 32 and four times the number of players. |

`predict(a, b)` estimates the chance that `a` defeats `b`. Unknown IDs and cross-component comparisons with `alpha = 0` return 0.5. With regularization, players in disconnected components use the same zero-centered prior. Interpret those comparisons accordingly. If a solve reaches the iteration limit, check `diagnostics.converged` before using the approximate results.

## How the model works

The adjacency entry `A[i, j]` is the weight of results in which `i` beat `j`. SpringRank fits scores `s` by solving `(D - A - Aᵀ + alpha I)s = k_out - k_in`, where `D` has the combined outgoing and incoming degrees on its diagonal. The implementation uses sparse, diagonally preconditioned conjugate gradients and centers each weakly connected component independently. For an isolated player, the score is zero.

With scores fixed, the head-to-head probability is `logistic(2 * beta * (s[i] - s[j]))`. The default beta fit maximizes the weighted conditional likelihood over the range from zero to `maxBeta`. The cap gives a finite forecast on perfectly ordered results. When the observed data provides zero score differences, automatic beta is zero. This version implements the global likelihood fit.

SpringRank takes a single set of comparisons. To evaluate forecasts across a season, make each fit from completed results and score it against later races. How you convert a race into pairwise comparisons and weight those pairs is an application choice.

## References

- The model and probability equations come from [Caterina De Bacco, Daniel B. Larremore, and Cristopher Moore, *A physical model for efficient ranking in networks*, Science Advances, 2018](https://doi.org/10.1126/sciadv.aar8260).
- The independently implemented JavaScript solver is tested against synthetic numerical fixtures generated with the [authors’ Python reference at commit `f97a489`](https://github.com/LarremoreLab/SpringRank/tree/f97a489e85e44c553a437e7c6f9e40a800a5ade4). Run `npm test` to check them.

To regenerate the fixtures in a Python 3.12 environment, supply a clean checkout of the pinned reference.

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0
python test/fixtures/generate.py /path/to/pinned/SpringRank > test/fixtures/python-0.0.10.json
```

## Related projects

- [RaceRank Lab](https://madlab.github.io/RaceRank-Lab/) compares SpringRank with other models on race results.
- [Multiplayer Elo](https://github.com/MadLab/Multiplayer-Elo) updates ratings from a single finishing order.
- [Whole-History Rating](https://github.com/MadLab/whole-history-rating-js) and [KickScore](https://github.com/MadLab/kickscore-js) model how skill changes over time.

---

JavaScript implementation by [Robert Gentel](https://madlab.com/is/robertgentel) with support from [MadLab](https://madlab.com). [MIT license](LICENSE)
