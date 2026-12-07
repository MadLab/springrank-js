"""Generate SpringRank numerical goldens for synthetic graphs."""

import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from scipy.sparse import csr_matrix


UPSTREAM = "f97a489e85e44c553a437e7c6f9e40a800a5ade4"
upstream = Path(sys.argv[1]).resolve()
commit = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
if commit != UPSTREAM or version("numpy") != "2.3.5" or version("scipy") != "1.17.0":
    raise RuntimeError("Unexpected source or numeric dependency version")
if subprocess.check_output(["git", "-C", upstream, "status", "--porcelain", "--untracked-files=no"], text=True):
    raise RuntimeError("The pinned reference has modified tracked files")
sys.path.insert(0, str(upstream))
from springrank import SpringRank


def graph(name, nodes, edges, alpha=0, beta=None, max_beta=20, **extra):
    return {
        "id": name, "players": nodes, "comparisons": [
            {"winner": winner, "loser": loser, "weight": weight}
            for winner, loser, weight in edges
        ],
        "options": {"alpha": alpha, "maxBeta": max_beta, **({} if beta is None else {"beta": beta})},
        **extra,
    }


cycle = [
    ("a","b", 2.25), ("a","b",1.75), ("b","a",0.5), ("b","c",2),
    ("a","c",0.5), ("c","a",1.25), ("c","b",1.5), ("c","d",3),
    ("d","b",2), ("d","c",0.75),
]

groups = [
    ("a","b",3), ("b","a",1), ("b","c",2), ("c","a",0.5),
    ("x","y",4), ("y","x",2),
]

cases = [
    graph("two-node-3-to-1", ["winner", "runner"], [("winner","runner",3),("runner","winner",1)]),
    graph("two-node-regularized", ["winner", "runner"], [("winner","runner",3),("runner","winner",1)], alpha=0.5),
    graph("weighted-connected", list("abcd"), cycle),
    graph("weighted-connected-regularized", list("abcd"), cycle, alpha=0.78),
    graph("reversed-direction", list("abcd"), [(b,a,w) for a,b,w in cycle], alpha=0.78),
    graph("weighted-fixed-beta", list("abcd"), cycle, alpha=0.78, beta=1.7),
    graph("hierarchy-beta-cap", ["h", "m", "l"], [("h","m",9),("m","l",2),("h","l",4)]),
    graph("hierarchy-custom-cap", ["h", "m", "l"], [("h","m",9),("m","l",2),("h","l",4)], alpha=0.25, max_beta=3.25),
    graph("disconnected", ["a","b","c","x","y","z"], groups, compareMode="within-components"),
    graph("disconnected-regularized", ["a","b","c","x","y","z"], groups, alpha=0.5, compareMode="compare-scores-only-across-components"),
    graph("isolated-zero-edges", ["a","b","c"], [("a","b",0)], betaIdentifiable=False),
    graph("empty", [], [], betaIdentifiable=False),
    graph("cyclic-balance", list("abc"), [("a","b",1),("b","c",1),("c","a",1)], betaIdentifiable=False),
    graph("connected-self-loop", list("abcd"), [*cycle,("a","a",7),("b","b",0.2)], optionalSelfLoops=True),
]


def components(A):
    seen = set()
    groups = []
    for i in range(len(A)):
        if i in seen:
            continue
        todo = [i]
        seen.add(i)
        group = []
        while todo:
            root = todo.pop()
            group.append(root)
            for j, linked in enumerate(A[root] + A[:,root]):
                if linked > 0 and j not in seen:
                    seen.add(j)
                    todo.append(j)
        groups.append(sorted(group))
    return groups


def run(case):
    nodes = case["players"]
    idx = {name:i for i,name in enumerate(nodes)}
    A = np.zeros((len(nodes),len(nodes)), dtype=np.float64)
    for edge in case["comparisons"]:
        A[idx[edge["winner"]], idx[edge["loser"]]] += edge["weight"]
    alpha = case["options"]["alpha"]
    max_beta = case["options"]["maxBeta"]
    fitted = SpringRank(alpha=alpha, max_beta=max_beta, rtol=1e-13, atol=1e-14, inverse_temp_fit_warning=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fitted.fit(csr_matrix(A))
        if "beta" in case["options"]:
            fitted.beta = case["options"]["beta"]
            fitted.is_fitted_beta_ = True
        beta = fitted.get_beta()
        count = len(nodes)
        predictions = [{"a": nodes[i], "b":nodes[j], "probability": float(fitted.predict((i,j)))}
                       for i in range(count) for j in range(i+1,count)]
        scaled = fitted.get_rescaled_ranks(0.75)
    labels = components(A)
    center = fitted.ranks.copy()
    for group in labels:
        center[group] -= np.mean(center[group])
    Lap = np.diag(A.sum(axis=0)+A.sum(axis=1)) - (A+A.T)
    b = A.sum(axis=1) - A.sum(axis=0)
    error = np.linalg.norm((Lap+alpha*np.eye(len(A))) @ fitted.ranks - b)
    if error > 1e-9:
        raise RuntimeError(f"{case['id']} upstream residual {error} for {fitted.ranks!r}")
    return {
        **case,
        "reference": {
            "scores": dict(zip(nodes, map(float,fitted.ranks))),
            "componentCenteredScores": dict(zip(nodes,map(float,center))),
            "scaledForOneRankWinProbability75Percent": dict(zip(nodes,map(float,scaled))),
            "beta": float(beta), "predictions": predictions,
            "components": [[nodes[i] for i in group] for group in labels],
            "absoluteResidual": float(error),
        },
    }


print(json.dumps({
    "source": {"repository":"https://github.com/LarremoreLab/SpringRank", "commit":UPSTREAM,
               "packageVersion":"0.0.10", "numpy":version("numpy"), "scipy":version("scipy")},
    "cases": [run(case) for case in cases],
}, indent=2, allow_nan=False))
