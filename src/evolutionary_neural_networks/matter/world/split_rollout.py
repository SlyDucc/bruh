"""Rollouts with the brains on the default device, such as a GPU, and the Rust world on the CPU (ADR 0037)."""

import jax
import jax.numpy as jnp
from matter_physics.chemistry import Chemistry

from ..agents.senses import sense_all
from .brain_io import brain_actions, observations
from .state import WorldConfig, WorldState
from .step import resolve_step, step_metrics


class SplitRollout:
    """Run steps of a batch of worlds. Only the senses, the rewards and the action logits move between the devices.

    One XLA program cannot use two kinds of device, so each step runs one program on each.
    """

    def __init__(self, chem: Chemistry, brain, config: WorldConfig, brain_device=None):
        self._config = config
        self._brain_device = jax.devices()[0] if brain_device is None else brain_device
        self._cpu = jax.local_devices(backend="cpu")[0]

        def look(world):
            view = sense_all(world.cells, world.bodies, chem, config.body, rust=True)
            return observations(view, world.last_reward_delta), world.bodies.alive

        def turn(world, logits, rate_tick):
            after, acted = resolve_step(world, logits, None, chem, config, rate_tick=rate_tick)
            return after, look(after), step_metrics(after, acted, world)

        self._look = jax.jit(jax.vmap(look))
        self._turn = jax.jit(jax.vmap(turn, in_axes=(0, 0, None)))
        self._think = jax.jit(
            jax.vmap(lambda genomes, carry, seen: brain_actions(brain, config.body, genomes, carry, *seen))
        )

    def run(self, states: WorldState, genomes, n_steps: int, start_tick) -> tuple[WorldState, dict]:
        """Return the final states and the metrics of `run_steps` with shape `(worlds, steps, ...)`.

        `start_tick` drives the pass rates of all worlds. The brain carry of the final states stays on the brain device.
        """
        genomes, carry = jax.device_put((genomes, states.brain_carry), self._brain_device)
        worlds = jax.device_put(states.replace(brain_carry=None), self._cpu)
        rows = []
        with jax.default_device(self._cpu):
            seen = self._look(worlds)
            for step in range(n_steps):
                logits, carry = self._think(genomes, carry, jax.device_put(seen, self._brain_device))
                rate_tick = jnp.asarray(start_tick + step * self._config.physics_ticks, jnp.int32)
                worlds, seen, metrics = self._turn(worlds, jax.device_put(logits, self._cpu), rate_tick)
                rows.append(metrics)
            stacked = jax.tree.map(lambda *steps: jnp.stack(steps, axis=1), *rows)
        return worlds.replace(brain_carry=carry), stacked
