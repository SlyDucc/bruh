"""Score the 8 best genomes of a genome file on food-v1 with the full arena (no patch 0004 switches), then
with all learning rates and weight decays at 0, to see if learning adds anything (a static solver).

    python experiments/check_static_solver.py runs/best-es-fresh-810/genomes.npz
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.bench import arena as A
from evolutionary_neural_networks.bench.score import Scorer

data = snapshot.load_genomes(sys.argv[1])
cfg = data["config"]
params = data["genome_params"]["params"]["hebbian"]
top = jax.tree.map(lambda x: x[:8], params)
seeds = list(range(32))
refs = Scorer(cfg, ("hebbian",), seeds=32).references()
rand, greedy = refs["random"]["food"].mean(), refs["greedy"]["food"].mean()


def skill(f):
    return (f - rand) / (greedy - rand)


def run(p, slow=False):
    orig = A.arena_config
    if slow:
        A.arena_config = lambda c, b="food-v1": {**orig(c, b), "ACT_SLOTS": 0, "NO_BIRTHS": False}
    ar = A.Arena(cfg, ("hebbian",))
    A.arena_config = orig
    t = ar.template(jax.random.PRNGKey(0))
    gs = [ar.genome("hebbian", t, {"hebbian": jax.tree.map(lambda x, i=i: x[i], p)}) for i in range(8)]
    r = ar.run(gs, seeds, batch=256)
    return r.food.reshape(8, 32), r.steps_alive.reshape(8, 32)


food, alive = run(top, slow=True)
print(
    "full arena (no fast path): skill per genome",
    np.round(skill(food.mean(1)), 3),
    "steps alive",
    alive.mean().round(1),
)


def frozen(p):
    p = jax.tree.map(lambda x: x, p)
    for layer in ("l1", "l2", "lr"):
        p[layer] = {
            **p[layer],
            "log_eta": jnp.full_like(p[layer]["log_eta"], -jnp.inf),
            "log_decay": jnp.full_like(p[layer]["log_decay"], -jnp.inf),
        }
    return p


ff, fa = run(frozen(top))
print(
    "learning off (eta 0, decay 0): skill per genome", np.round(skill(ff.mean(1)), 3), "steps alive", fa.mean().round(1)
)
print(
    "retain mean",
    float(np.mean(top["retain"])),
    "w1_0 std",
    float(np.std(top["w1_0"])),
    "w2_0 std",
    float(np.std(top["w2_0"])),
)
for layer in ("l1", "l2", "lr"):
    print(layer, "eta", np.round(np.exp(np.asarray(top[layer]["log_eta"])), 4))
