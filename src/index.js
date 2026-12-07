function validateId(id) {
  if (typeof id !== "string" || !id.length) throw new TypeError("Player IDs must be nonempty strings");
}

function nonnegative(value, label) {
  if (!Number.isFinite(value) || value < 0) throw new RangeError(`${label} must be finite and nonnegative`);
}

function unitProbability(logOdds) {
  const tail = Math.exp(-Math.abs(logOdds));
  return logOdds >= 0 ? 1 / (1 + tail) : tail / (1 + tail);
}

function root(parents, node) {
  while (parents[node] !== node) {
    parents[node] = parents[parents[node]];
    node = parents[node];
  }
  return node;
}

function prepareGraph(comparisons, players, alpha) {
  if (!Array.isArray(comparisons) || !Array.isArray(players)) throw new TypeError("Comparisons and players must be arrays");
  const ids = new Map();
  function register(id) {
    validateId(id);
    if (!ids.has(id)) ids.set(id, ids.size);
  }
  for (const id of players) register(id);
  let scale = alpha;
  for (const edge of comparisons) {
    if (!edge || typeof edge !== "object") throw new TypeError("Each comparison needs a winner and loser");
    const {winner, loser, weight = 1} = edge;
    nonnegative(weight, "weight");
    register(winner);
    register(loser);
    if (winner !== loser) scale = Math.max(scale, weight);
  }

  // Rescale the whole system, including alpha, before accumulating weights.
  scale ||= 1;
  const regularization = alpha / scale;
  const parents = Int32Array.from({length: ids.size}, (_, i) => i);
  const componentSize = new Int32Array(ids.size).fill(1);
  const pairs = [];
  const byLeft = new Map();
  for (const {winner, loser, weight = 1} of comparisons) {
    const value = weight / scale;
    if (!value || winner === loser) continue;
    const win = ids.get(winner);
    const loss = ids.get(loser);
    const i = Math.min(win, loss);
    const j = Math.max(win, loss);
    if (!byLeft.has(i)) byLeft.set(i, new Map());
    const neighbors = byLeft.get(i);
    if (!neighbors.has(j)) {
      const pair = {i, j, left: 0, right: 0, weight: 0};
      neighbors.set(j, pair);
      pairs.push(pair);
      let a = root(parents, i);
      let b = root(parents, j);
      if (a !== b) {
        if (componentSize[a] < componentSize[b]) [a, b] = [b, a];
        parents[b] = a;
        componentSize[a] += componentSize[b];
      }
    }
    const pair = neighbors.get(j);
    if (win === i) pair.left += value;
    else pair.right += value;
  }

  const diagonal = new Float64Array(ids.size).fill(regularization);
  const rhs = new Float64Array(ids.size);
  for (const pair of pairs) {
    const {i, j, left, right} = pair;
    pair.weight = left + right;
    diagonal[i] += pair.weight;
    diagonal[j] += pair.weight;
    rhs[i] += left - right;
    rhs[j] -= left - right;
  }
  for (let i = 0; i < parents.length; i++) parents[i] = root(parents, i);
  return {ids, pairs, parents, componentSize, diagonal, rhs, regularization};
}

function dot(a, b) {
  let result = 0;
  for (let i = 0; i < a.length; i++) result += a[i] * b[i];
  return result;
}

function solve(graph, tolerance, maxIterations) {
  const {pairs, parents, componentSize, diagonal, rhs, regularization} = graph;
  const size = rhs.length;
  const scores = new Float64Array(size);
  const residual = new Float64Array(size);
  const product = new Float64Array(size);
  const direction = new Float64Array(size);
  const preconditioned = new Float64Array(size);
  const pinned = new Uint8Array(size);
  // Drop one coordinate per weak component for the singular, unregularized system.
  for (let i = 0; i < size; i++) pinned[i] = regularization === 0 && parents[i] === i;

  function apply(vector, result) {
    for (let i = 0; i < size; i++) result[i] = regularization * vector[i];
    for (const {i, j, weight} of pairs) {
      const transfer = weight * (vector[i] - vector[j]);
      result[i] += transfer;
      result[j] -= transfer;
    }
  }

  const rhsNorm = Math.sqrt(dot(rhs, rhs));
  const target = tolerance * rhsNorm;
  let iterations = 0;
  let relativeResidual = 0;
  const sums = new Float64Array(size);

  function refreshResidual() {
    apply(scores, product);
    for (let i = 0; i < size; i++) residual[i] = rhs[i] - product[i];
    relativeResidual = Math.sqrt(dot(residual, residual)) / rhsNorm;
    for (let i = 0; i < size; i++) if (pinned[i]) residual[i] = 0;
  }

  function precondition() {
    for (let i = 0; i < size; i++) preconditioned[i] = pinned[i] ? 0 : residual[i] / diagonal[i];
    return dot(preconditioned, residual);
  }

  if (rhsNorm > 0) {
    refreshResidual();
    let inner = precondition();
    direction.set(preconditioned);
    while (iterations < maxIterations && relativeResidual > tolerance) {
      apply(direction, product);
      const curvature = dot(direction, product);
      if (!(inner > 0 && curvature > 0)) break;
      const step = inner / curvature;
      for (let i = 0; i < size; i++) {
        scores[i] += step * direction[i];
        if (!pinned[i]) residual[i] -= step * product[i];
      }
      iterations++;
      if (Math.sqrt(dot(residual, residual)) <= target) {
        refreshResidual();
        inner = precondition();
        direction.set(preconditioned);
      } else {
        const next = precondition();
        for (let i = 0; i < size; i++) direction[i] = preconditioned[i] + (next / inner) * direction[i];
        inner = next;
      }
    }
    // Every component has zero-mean scores, including the L2 solution.
    for (let i = 0; i < size; i++) sums[parents[i]] += scores[i];
    for (let i = 0; i < size; i++) scores[i] -= sums[parents[i]] / componentSize[parents[i]];
    refreshResidual();
    if (!Number.isFinite(relativeResidual)) throw new RangeError("The SpringRank solve is numerically unstable");
  }
  return {scores, diagnostics: {iterations, converged: relativeResidual <= tolerance, relativeResidual}};
}

function estimateBeta(pairs, scores, maxBeta) {
  const terms = [];
  for (const {i, j, left, right, weight} of pairs) {
    const diff = scores[i] - scores[j];
    if (diff !== 0) terms.push({delta: Math.abs(diff), losses: diff < 0 ? left : right, weight});
  }
  if (!terms.length) return 0;

  // Derivative of the observed directions' conditional log likelihood, up to a factor of two.
  function slope(beta) {
    let result = 0;
    for (const {delta, losses, weight} of terms) {
      result += delta * (weight * unitProbability(-2 * (beta * delta)) - losses);
    }
    return result;
  }
  if (slope(0) <= 0) return 0;
  if (slope(maxBeta) >= 0) return maxBeta;
  let lower = 0;
  let upper = maxBeta;
  // Narrow from a huge caller-supplied bound before ordinary bisection.
  while (upper > 1 && slope(upper / 2) < 0) upper /= 2;
  for (let i = 0; i < 64; i++) {
    const middle = lower + (upper - lower) / 2;
    if (slope(middle) > 0) lower = middle;
    else upper = middle;
    if (upper - lower <= 1e-12 * Math.max(1, middle)) break;
  }
  return lower + (upper - lower) / 2;
}

export function fitSpringRank(comparisons, {
  players = [], alpha = 0, beta, maxBeta = 20, tolerance = 1e-10, maxIterations,
} = {}) {
  nonnegative(alpha, "alpha");
  nonnegative(maxBeta, "maxBeta");
  if (beta !== undefined) nonnegative(beta, "beta");
  if (!Number.isFinite(tolerance) || tolerance <= 0 || tolerance >= 1) {
    throw new RangeError("tolerance must be greater than zero and less than one");
  }
  if (maxIterations !== undefined && (!Number.isSafeInteger(maxIterations) || maxIterations < 1)) {
    throw new RangeError("maxIterations must be a positive safe integer");
  }

  const graph = prepareGraph(comparisons, players, alpha);
  const {ids, pairs, parents} = graph;
  const {scores, diagnostics} = solve(graph, tolerance, maxIterations ?? Math.max(32, 4 * ids.size));
  const fittedBeta = beta ?? estimateBeta(pairs, scores, maxBeta);
  return {
    scores: new Map([...ids].map(([id, i]) => [id, scores[i]])),
    beta: fittedBeta,
    diagnostics,
    predict(a, b) {
      validateId(a);
      validateId(b);
      const i = ids.get(a);
      const j = ids.get(b);
      if (i === undefined || j === undefined || (alpha === 0 && parents[i] !== parents[j])) return 0.5;
      return unitProbability(2 * (fittedBeta * (scores[i] - scores[j])));
    },
  };
}
