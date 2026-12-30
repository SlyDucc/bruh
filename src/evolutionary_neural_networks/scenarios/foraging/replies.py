"""Check whether a heard call triggers a reply that changes the original caller's next action."""

import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.rollout import FIELDS, play
from evolutionary_neural_networks.scenarios.foraging.voice import Voice

ALIVE = FIELDS.index("alive")
END = FIELDS.index("end_x")
COMMAND = ("motion", "aim", "verb", "call")


@dataclass(frozen=True, kw_only=True)
class _MissingReply(Voice):
    times: torch.Tensor

    def hear(self, obs, step):
        blocked = self.times == step[:, None]
        return torch.where(blocked[..., None], 0.0, super().hear(obs, step))


@dataclass(frozen=True)
class _Control(Ecosystem):
    times: dict[int, list[int]]

    def episodes(self, agent, pairs, epsilon, training, *, layouts=None):
        if training or agent.voice is None or agent.voice.mode != "live":
            raise ValueError("The reply control needs a live voice policy in evaluation")
        for state, seeds, chem, cfg in self.worlds(agent, pairs, layouts=layouts):
            times = torch.tensor([self.times[seed] for seed in seeds], device=state.step.device)
            policy = replace(agent, voice=_MissingReply(agent.voice.weights, times=times))
            yield (
                seeds,
                play(
                    state,
                    seeds,
                    policy,
                    chem,
                    cfg,
                    steps=self.steps,
                    interval=self.interval,
                    epsilon=epsilon,
                    training=False,
                ),
            )


class _Life(NamedTuple):
    frames: np.ndarray
    actions: np.ndarray
    heard: np.ndarray

    def prefix(self, step):
        # A batch can stop early once every body dies. Ignore any extra dead padding in the other arm.
        stop = step if step is not None else int(self.frames[..., ALIVE].any(-1).sum())
        digest = hashlib.blake2b()
        for data in self:
            digest.update(np.ascontiguousarray(data[:stop]))
        return digest.digest()

    def decision(self, step, slot):
        a, frame = self.actions[step, slot], self.frames[step, slot]
        return dict(
            motion=a[:4].tolist(),
            aim=a[4:6].tolist(),
            verb=int(a[7:].argmax()),
            call=int(a[6]),
            displacement=(frame[END : END + 3] - frame[:3]).tolist(),
        )


@dataclass(frozen=True)
class _Receipt:
    """Keep only a digest and the two bodies' evidence at one decision."""

    step: int | None
    slot: int
    prefix: bytes
    snapshot: _Life | None

    @classmethod
    def first(cls, life, eligible, seed):
        times = np.flatnonzero(eligible.any(1))
        if not len(times):
            return cls(None, 0, life.prefix(None), None)
        step = int(times[0])
        slot = int(seed % 2)
        if not eligible[step, slot]:
            slot = 1 - slot
        snapshot = _Life(*(x[step : step + 1].copy() for x in life))
        return cls(step, slot, life.prefix(step), snapshot)

    def compare(self, seed, control, mode):
        """Verify the shared history, then compare actions on precisely the intervened decision."""
        t, j, live = self.step, self.slot, self.snapshot
        if self.prefix != control.prefix(t):
            raise ValueError(f"{mode} history changed before the call in world {seed}")
        if t is None or live is None:
            return None
        if t >= len(control.frames) or not np.array_equal(
            live.frames[0, :, : ALIVE + 1], control.frames[t, :, : ALIVE + 1]
        ):
            raise ValueError(f"{mode} bodies differ at decision {t + 1} in world {seed}")
        expected = np.zeros_like(live.heard[0]) if mode == "deaf" else live.heard[0].copy()
        expected[j] = 0
        if not np.array_equal(control.heard[t], expected):
            raise ValueError(f"{mode} changed the wrong hearing inputs in world {seed}")
        if np.array_equal(expected[1 - j], live.heard[0, 1 - j]) and not np.array_equal(
            live.actions[0, 1 - j], control.actions[t, 1 - j]
        ):
            raise ValueError(f"{mode} changed the unaffected partner's command in world {seed}")
        actual, other = live.decision(0, j), control.decision(t, j)
        return dict(
            step=t + 1,
            listener=j,
            position=live.frames[0, j, :3].tolist(),
            heard=live.heard[0, j].tolist(),
            both_heard=bool(live.heard[0, 1 - j, 0]),
            live=actual,
            control=other,
            changed=[k for k in COMMAND if actual[k] != other[k]],
            displacement_changed=actual["displacement"] != other["displacement"],
        )


def _changes(events):
    return dict(
        command=sum(bool(e["changed"]) for e in events),
        displacement=sum(e["displacement_changed"] for e in events),
        **{key: sum(key in e["changed"] for e in events) for key in COMMAND},
    )


def _counts(rows):
    initial = [r["first"] for r in rows if r["first"]]
    one_way = [e for e in initial if not e["both_heard"]]
    returned = [r["return"] for r in rows if r["return"]]
    exchanges = [r["return"] for r in rows if r["two_way"]]
    single_listener = [e for e in exchanges if not e["both_heard"]]
    return dict(
        worlds=len(rows),
        unheard=len(rows) - len(initial),
        first_one_way=len(one_way),
        first_simultaneous=len(initial) - len(one_way),
        first_sign_changes=sum(e["live"]["call"] * e["control"]["call"] < 0 for e in one_way),
        triggered_replies=sum(r["triggered_reply"] for r in rows),
        returns=sum(r["returns"] for r in rows),
        return_worlds=len(returned),
        later_returns=sum(e["later"] for e in returned),
        simultaneous_starts=sum(e["simultaneous_start"] for e in returned),
        simultaneous_returns=sum(e["both_heard"] for e in returned),
        return_changes=_changes(returned),
        two_way=len(exchanges),
        two_way_simultaneous_returns=len(exchanges) - len(single_listener),
        two_way_changes=_changes(exchanges),
        single_listener_two_way=len(single_listener),
        single_listener_two_way_changes=_changes(single_listener),
    )


class ReplyCheck:
    """Collect paired decisions during the existing live and deaf runs and one extra replay."""

    def __init__(self):
        self.first = {}
        self.returned = {}
        self.rows = {}

    def observer(self, mode):
        if mode in ("live", "deaf", "miss_reply"):
            return partial(self._batch, mode)
        return None

    def _batch(self, mode, seeds, frames, actions, heard):
        for seed, f, a, h in zip(seeds, frames, actions, heard, strict=True):
            life = _Life(f, a, h)
            if mode == "live":
                self._record(seed, life)
            elif mode == "deaf":
                event = self.first[seed].compare(seed, life, mode)
                triggered = bool(
                    event and not event["both_heard"] and event["live"]["call"] and not event["control"]["call"]
                )
                self.rows[seed].update(first=event, triggered_reply=triggered)
            else:
                self._compare_return(seed, life)

    def _record(self, seed, life):
        signal = life.heard[..., 0]
        heard = signal != 0
        sent = life.actions[:-1, ::-1, 6]
        if heard[0].any() or np.any(heard[1:] & (np.sign(signal[1:]) != sent)):
            raise ValueError(f"Received call does not match the partner's previous command in world {seed}")
        returned = np.zeros_like(heard)
        returned[1:] = heard[1:] & heard[:-1, ::-1]
        self.first[seed] = _Receipt.first(life, heard, seed)
        event = self.returned[seed] = _Receipt.first(life, returned, seed)
        self.rows[seed] = dict(seed=int(seed), returns=int(returned.sum()))
        if event.step is not None:
            self.rows[seed]["simultaneous_start"] = bool(heard[event.step - 1].all())

    def control(self, env):
        times = {}
        for seed, event in self.returned.items():
            times[seed] = [-1, -1]
            if event.step is not None:
                times[seed][event.slot] = event.step
        return _Control(env.steps, env.interval, env.density, times, habitat=env.habitat, spawn=env.spawn)

    def _compare_return(self, seed, life):
        row = self.rows[seed]
        event = self.returned[seed].compare(seed, life, "miss_reply")
        if event:
            event["later"] = event["step"] != row["first"]["step"] + 1
            event["simultaneous_start"] = row.pop("simultaneous_start")
        row["return"] = event
        row["two_way"] = bool(event and not event["later"] and row["triggered_reply"] and event["changed"])

    def save(self, path, seeds):
        rows = [self.rows[seed] for seed in seeds]
        path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        return _counts(rows)
