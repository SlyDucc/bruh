//! Body actions from logits, as `agents/actions.py`, `agents/interact.py` and `agents/signals.py`.
//!
//! The bodies act one after another in a drawn order. The JAX option for parallel rounds gives the same result.

use super::body::{clamped, interior, material_at, Bodies, BodyConfig, Matter, Place, FORWARD, RIGHT};
use crate::bf16::{from_f32, to_f32};
use crate::grid::World;
use crate::rng::{bits, split, Key};

/// Past this value a logit turns, jumps or aims.
const THRESHOLD: f32 = 0.33;
/// Below this value a voice stays silent.
const SILENCE: f32 = 0.2;
const LEGACY_ACTIONS: usize = 13;

/// The interact choice in the order of its logits, after "none".
const EAT: usize = 1;
const PICK_UP: usize = 2;
const PLACE: usize = 3;
const DIG: usize = 4;
const PUSH: usize = 5;

/// What one interaction did, for callers that record events.
#[derive(Clone, Copy, Default)]
pub struct Event {
    pub dug: bool,
    pub placed: bool,
    pub target: Place,
    pub before: u8,
    pub after: u8,
}

/// The order of `jax.random.permutation(key, count)`.
fn drawn_order(mut key: Key, count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..count).collect();
    let rounds = (3.0 * (count.max(1) as f64).ln() / (u32::MAX as f64).ln()).ceil() as usize;
    for _ in 0..rounds {
        let draw = split(key, 1);
        key = split(key, 0);
        let mut keyed: Vec<_> = order.iter().enumerate().map(|(index, &body)| (bits(draw, index), body)).collect();
        keyed.sort_by_key(|&(sort_key, _)| sort_key);
        order = keyed.into_iter().map(|(_, body)| body).collect();
    }
    order
}

fn sign_of(logit: f32) -> i32 {
    (logit > THRESHOLD) as i32 - (logit < -THRESHOLD) as i32
}

fn add_sound(world: &mut World, place: Place, amount: f32) {
    let [nx, ny, nz] = world.shape().map(|size| size / 2);
    let [x, y, z] = place.map(|at| at.div_euclid(2));
    let bin = |at: i32, size: usize| at.clamp(0, size as i32 - 1) as usize;
    let cell = (bin(x, nx) * ny + bin(y, ny)) * nz + bin(z, nz);
    world.sound[cell] = from_f32(to_f32(world.sound[cell]) + to_f32(from_f32(amount)));
}

struct Scene<'s, 'w, 'b> {
    world: &'s mut World<'w>,
    bodies: &'s mut Bodies<'b>,
    matter: Matter<'s>,
    config: &'s BodyConfig,
    /// The material that an emptied cell gets.
    empty: u8,
}

impl Scene<'_, '_, '_> {
    /// Return whether a body can enter a cell.
    fn free(&self, body: usize, place: Place) -> bool {
        interior(self.world, place)
            && self.matter.passable(material_at(self.world, place))
            && !self.bodies.other_at(body, place)
    }

    fn grounded(&self, body: usize) -> bool {
        self.bodies.grounded_at(self.world, self.matter, body, self.bodies.place(body))
    }

    /// Turn, then climb, jump, fall or walk one cell. Return the cost.
    fn step(&mut self, body: usize, logits: &[f32]) -> f32 {
        let turn = sign_of(logits[0]);
        let facing = (self.bodies.facing[body] + turn).rem_euclid(4);
        self.bodies.facing[body] = facing;
        let start @ [x, y, z] = self.bodies.place(body);
        let (forward, side) = (logits[1], logits[2]);
        let (basis, push) = if forward.abs() >= side.abs() { (FORWARD, forward) } else { (RIGHT, side) };
        let wants = forward.abs().max(side.abs()) > THRESHOLD;
        let sign = if push >= 0.0 { 1 } else { -1 };
        let [dx, dz] = basis[facing as usize].map(|axis| if wants { axis * sign } else { 0 });

        let ahead = [x + dx, y, z + dz];
        let above = [x, y + 1, z];
        let end = if self.grounded(body) {
            let jumps = logits[3] > THRESHOLD && self.free(body, above);
            let wall = interior(self.world, ahead) && !self.matter.passable(material_at(self.world, ahead));
            let ledge = [ahead[0], y + 1, ahead[2]];
            if jumps && wants && wall && self.free(body, ledge) {
                ledge
            } else if jumps {
                above
            } else if wants && self.free(body, ahead) {
                ahead
            } else {
                start
            }
        } else {
            let below = [x, y - 1, z];
            if self.free(body, below) {
                below
            } else {
                start
            }
        };
        self.bodies.set_place(body, end);
        let mut cost = 0.0;
        if end != start {
            add_sound(self.world, end, self.config.passive_move_sound);
            cost += self.config.move_cost;
        }
        if turn != 0 {
            cost += self.config.turn_cost;
        }
        cost
    }

    /// Return the direction of the aimed cell.
    fn aim(&self, body: usize, logits: &[f32]) -> Place {
        let (up, yaw) = (sign_of(logits[4]), logits[5]);
        let facing = self.bodies.facing[body] as usize;
        let [x, z] = if up != 0 && yaw.abs() < 0.25 {
            [0, 0]
        } else if sign_of(yaw) != 0 {
            RIGHT[facing].map(|axis| axis * sign_of(yaw))
        } else {
            FORWARD[facing]
        };
        [x, up, z]
    }

    /// Set the matter of a cell that lost its content; its temperature stays.
    fn replace(&mut self, cell: usize, material: u8) {
        self.world.material[cell] = material;
        self.world.age[cell] = 0;
        self.world.burn[cell] = 0;
        self.world.charge[cell] = 0;
        if let Some(moisture) = self.world.moisture.as_deref_mut() {
            moisture[cell] = 0;
        }
        self.clear_dig(cell);
    }

    fn clear_dig(&mut self, cell: usize) {
        if let Some(dig) = self.world.dig_progress.as_deref_mut() {
            dig[cell] = 0;
        }
    }

    fn eat(&mut self, body: usize, target: Option<usize>, sees_empty: bool) {
        let traits = self.matter.traits;
        let edible = |m: usize| traits.edible[m] != 0.0;
        let bite = target.filter(|&cell| {
            let m = self.world.material[cell] as usize;
            edible(m) && traits.hardness[m] <= self.config.eat_max_hardness
        });
        let held = self.bodies.last_filled(body).filter(|&slot| edible(self.bodies.inv_mat[slot] as usize));
        let food = if let Some(cell) = bite {
            let food = self.world.material[cell];
            self.replace(cell, self.empty);
            food
        } else if let Some(slot) = held.filter(|_| sees_empty) {
            self.bodies.inv_has[slot] = 0;
            self.bodies.inv_mat[slot]
        } else {
            return;
        } as usize;
        self.bodies.energy[body] += self.matter.energy[food];
        self.bodies.health[body] += -self.matter.toxicity[food];
    }

    fn pick_up(&mut self, body: usize, cell: usize) {
        let Some(slot) = self.bodies.first_empty(body) else { return };
        if self.matter.traits.carryable[self.world.material[cell] as usize] == 0.0 {
            return;
        }
        self.bodies.inv_has[slot] = 1;
        self.bodies.inv_mat[slot] = self.world.material[cell];
        self.bodies.inv_temp[slot] = self.world.temp[cell];
        self.bodies.inv_age[slot] = self.world.age[cell];
        self.bodies.inv_burn[slot] = self.world.burn[cell];
        if let Some(moisture) = self.bodies.inv_moisture.as_deref_mut() {
            moisture[slot] = self.world.moisture.as_deref().map_or(0, |cells| cells[cell]);
        }
        self.replace(cell, self.empty);
    }

    fn put_down(&mut self, body: usize, cell: usize) -> bool {
        let Some(slot) = self.bodies.last_filled(body).filter(|_| self.config.allow_place != 0.0) else { return false };
        self.replace(cell, self.bodies.inv_mat[slot]);
        self.world.temp[cell] = self.bodies.inv_temp[slot];
        self.world.age[cell] = self.bodies.inv_age[slot];
        self.world.burn[cell] = self.bodies.inv_burn[slot];
        if let Some(moisture) = self.world.moisture.as_deref_mut() {
            moisture[cell] = self.bodies.inv_moisture.as_deref().map_or(0, |held| held[slot]);
        }
        self.bodies.inv_has[slot] = 0;
        true
    }

    /// Work on a cell. Return whether it broke, and the cost.
    fn dig(&mut self, place: Place, cell: usize) -> (bool, f32) {
        let traits = self.matter.traits;
        let m = self.world.material[cell] as usize;
        if traits.hardness[m] > self.config.dig_strength {
            return (false, 0.0);
        }
        add_sound(self.world, place, self.config.passive_dig_sound);
        let progress = self.world.dig_progress.as_deref_mut().map_or(1, |dig| {
            dig[cell] = dig[cell].wrapping_add(1);
            dig[cell]
        });
        let breaks = progress as f32 >= traits.dig_steps[m];
        if breaks {
            self.replace(cell, u8::try_from(self.matter.chem.break_into[m]).unwrap_or(self.empty));
        }
        (breaks, traits.dig_cost[m])
    }

    /// Move the content of a cell one cell further. Return the cost.
    fn push(&mut self, body: usize, cell: usize, beyond: Place) -> f32 {
        if !interior(self.world, beyond) || self.bodies.other_at(body, beyond) {
            return 0.0;
        }
        let next = clamped(self.world, beyond);
        let blocked = !self.matter.chem.empty[self.world.material[next] as usize];
        if blocked || self.matter.traits.mass[self.world.material[cell] as usize] > self.config.push_strength {
            return 0.0;
        }
        let world = &mut *self.world;
        world.material[next] = world.material[cell];
        world.temp[next] = world.temp[cell];
        world.charge[next] = world.charge[cell];
        world.burn[next] = world.burn[cell];
        world.age[next] = world.age[cell];
        if let Some(moisture) = world.moisture.as_deref_mut() {
            moisture[next] = moisture[cell];
        }
        self.replace(cell, self.empty);
        self.config.action_cost
    }

    fn interact(&mut self, body: usize, choice: usize, aim: Place) -> (f32, Event) {
        let place = self.bodies.place(body);
        let target: Place = std::array::from_fn(|axis| place[axis] + aim[axis]);
        let valid = interior(self.world, target);
        let cell = clamped(self.world, target);
        let before = self.world.material[cell];
        let empty = self.matter.chem.empty[before as usize];
        let reachable = valid && !self.bodies.other_at(body, target);
        let full = (reachable && !empty).then_some(cell);
        let (mut dug, mut placed, mut cost) = (false, false, 0.0);
        match (choice, full) {
            (EAT, _) => {
                self.eat(body, full, !valid || empty);
                cost = self.config.eat_cost;
            }
            (PICK_UP, Some(cell)) => self.pick_up(body, cell),
            (PLACE, None) if reachable => placed = self.put_down(body, cell),
            (DIG, Some(cell)) => (dug, cost) = self.dig(target, cell),
            (PUSH, Some(cell)) => cost = self.push(body, cell, std::array::from_fn(|axis| target[axis] + aim[axis])),
            _ => {}
        }
        let shape = self.world.shape();
        let target = std::array::from_fn(|axis| target[axis].clamp(0, shape[axis] as i32 - 1));
        (cost, Event { dug, placed, target, before, after: self.world.material[cell] })
    }

    /// Store the voice, or make a sound in a world without voices. Return the cost.
    fn speak(&mut self, body: usize, logits: &[f32]) -> f32 {
        let allowed = self.config.allow_signal != 0.0;
        let channels = self.config.signal_channels as usize;
        let stored = body * self.bodies.voices..(body + 1) * self.bodies.voices;
        if channels == 0 {
            self.bodies.signal[stored].fill(0.0);
            let loudness = logits[6].abs();
            if !allowed || loudness <= SILENCE {
                return 0.0;
            }
            add_sound(self.world, self.bodies.place(body), loudness * self.config.signal_amp);
            return self.config.signal_cost * loudness;
        }
        let voices = std::iter::once(logits[6]).chain(logits[LEGACY_ACTIONS..].iter().copied());
        let mut loudness = 0.0;
        for (stored, voice) in self.bodies.signal[stored].iter_mut().zip(voices) {
            *stored = if allowed && voice.abs() > SILENCE { voice } else { 0.0 };
            loudness += stored.abs();
        }
        self.config.signal_cost * loudness
    }

    fn act(&mut self, body: usize, logits: &[f32]) -> (f32, Event) {
        let move_cost = self.step(body, logits);
        let aim = self.aim(body, logits);
        let choices = &logits[7..LEGACY_ACTIONS];
        let choice = (1..choices.len()).fold(0, |best, next| if choices[next] > choices[best] { next } else { best });
        let (action_cost, event) = self.interact(body, choice, aim);
        let signal_cost = self.speak(body, logits);
        let cost = self.config.life_cost + move_cost + action_cost + signal_cost;
        self.bodies.energy[body] -= cost;
        self.bodies.grounded[body] = self.grounded(body) as u8;
        (cost, event)
    }

    /// Return the event of a body that does nothing: it still names the cell that it aims at.
    fn rest(&mut self, body: usize, logits: &[f32]) -> Event {
        let voices = self.bodies.voices;
        self.bodies.signal[body * voices..(body + 1) * voices].fill(0.0);
        let facing = self.bodies.facing[body];
        self.bodies.facing[body] = (facing + sign_of(logits[0])).rem_euclid(4);
        let aim = self.aim(body, logits);
        self.bodies.facing[body] = facing;
        self.interact(body, 0, aim).1
    }
}

/// Let every body act. Write what each step cost to `costs`, and return one event for each body.
pub fn act(
    world: &mut World,
    bodies: &mut Bodies,
    matter: Matter,
    config: &BodyConfig,
    logits: &[f32],
    key: Key,
    costs: &mut [f32],
) -> Vec<Event> {
    let width = logits.len() / bodies.count();
    let order = drawn_order(key, bodies.count());
    let empty = matter.chem.empty.iter().position(|&empty| empty).unwrap_or(0) as u8;
    let mut events = vec![Event::default(); order.len()];
    let mut scene = Scene { world, bodies, matter, config, empty };
    for body in order {
        let logits = &logits[body * width..(body + 1) * width];
        if scene.bodies.is_alive(body) {
            (costs[body], events[body]) = scene.act(body, logits);
        } else {
            costs[body] = 0.0;
            events[body] = scene.rest(body, logits);
        }
    }
    events
}
