import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {fitSpringRank} from "../src/index.js";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/python-0.0.10.json", import.meta.url)));

function close(actual, expected, tolerance = 1e-8) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `Expected ${actual} to be within ${tolerance} of ${expected}`);
}

for (const example of fixture.cases) {
  test(`matches reference on ${example.id}`, () => {
    const {comparisons, options, players, reference} = example;
    const model = fitSpringRank(comparisons, {...options, players});
    assert.equal(model.diagnostics.converged, true);
    assert.ok(model.diagnostics.relativeResidual <= 1e-10);
    assert.deepEqual([...model.scores.keys()], players);
    for (const [id, score] of Object.entries(reference.componentCenteredScores)) close(model.scores.get(id), score);
    close(model.beta, example.betaIdentifiable === false ? 0 : reference.beta);
    const membership = new Map(reference.components.flatMap((group, i) => group.map(id => [id, i])));
    for (const {a, b, probability} of reference.predictions) {
      const disconnected = membership.get(a) !== membership.get(b);
      const actual = model.predict(a, b);
      if (!disconnected || options.alpha > 0) close(actual, probability);
      else close(actual, 0.5);
      close(actual + model.predict(b, a), 1);
    }
  });
}

test("zero-weight and self-comparisons register IDs with no influence", () => {
  const fit = fitSpringRank([
    {winner: "a", loser: "b", weight: 0},
    {winner: "c", loser: "c", weight: 100},
  ], {players: ["d"]});
  assert.deepEqual([...fit.scores], [["d", 0], ["a", 0], ["b", 0], ["c", 0]]);
  assert.equal(fit.beta, 0);
  assert.equal(fit.predict("a", "b"), 0.5);
  assert.equal(fit.predict("a", "unknown"), 0.5);
  assert.equal(fit.predict("a", "a"), 0.5);
});

test("the weight unit can be rescaled with alpha before accumulation", () => {
  const comparisons = [
    {winner: "a", loser: "b", weight: 2},
    {winner: "a", loser: "b", weight: 2},
    {winner: "b", loser: "a", weight: 1},
  ];
  const fit = fitSpringRank(comparisons, {alpha: 1});
  const scaled = fitSpringRank(comparisons.map(edge => ({...edge, weight: edge.weight * 5e307})), {alpha: 5e307});
  close(fit.scores.get("a"), scaled.scores.get("a"));
  close(fit.predict("a", "b"), scaled.predict("a", "b"));
  assert.equal(scaled.diagnostics.converged, true);
});

test("rejects invalid inputs and reports a capped solver", () => {
  assert.throws(() => fitSpringRank([{winner: "a", loser: "b", weight: -1}]), /nonnegative/);
  assert.throws(() => fitSpringRank([{winner: "", loser: "b"}]), /nonempty/);
  assert.throws(() => fitSpringRank([], {alpha: -1}), /nonnegative/);
  assert.throws(() => fitSpringRank([], {beta: Infinity}), /finite/);
  assert.throws(() => fitSpringRank([], {tolerance: 0}), /tolerance/);
  assert.throws(() => fitSpringRank([], {maxIterations: 0}), /positive safe integer/);
  const model = fitSpringRank([
    {winner: "a", loser: "b"},
    {winner: "b", loser: "c"},
    {winner: "c", loser: "d"},
  ], {maxIterations: 1, beta: 2});
  assert.equal(model.diagnostics.iterations, 1);
  assert.equal(model.diagnostics.converged, false);
  assert.ok(model.diagnostics.relativeResidual > 1e-10);
});
