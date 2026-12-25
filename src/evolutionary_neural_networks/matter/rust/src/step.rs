//! The tick scheduler: pass order, rates, keys and phases, as `run_tick` in `matter_physics/step.py`.

use crate::chem::Chem;
use crate::grid::World;
use crate::rng::{fold_in, Key};
use crate::{biology, chemistry, fluids, physics, signals};

/// A pass changes one world in place. It gets its own key and block phase.
pub type Pass = fn(&mut World, &Chem, Key, u32);

/// The passes in the order of `DEFAULT_PASSES`; `native.py` refers to them by index.
pub const PASSES: [Pass; 9] = [
    physics::movement::run,
    physics::support::run,
    chemistry::react::run,
    physics::heat::run,
    chemistry::fire::run,
    physics::charge::run,
    biology::life::run,
    signals::fields::run,
    physics::moisture::run,
];

/// The movement pass; the face solver replaces it in a world that has `flow`.
const MOVE: i32 = 0;

/// Pass indices with one rate each, and the tick counters of one world.
pub struct Schedule<'a> {
    pub passes: &'a [i32],
    pub rates: &'a [i32],
    pub start_tick: i32,
    pub rate_tick: i32,
    pub ticks: i32,
}

pub fn run_ticks(world: &mut World, chem: &Chem, key: Key, schedule: &Schedule) {
    let mut before = Vec::new();
    let mut before_flow = Vec::new();
    for offset in 0..schedule.ticks {
        let tick = schedule.start_tick.wrapping_add(offset);
        let sched = schedule.rate_tick.wrapping_add(offset);
        if world.dig_progress.is_some() {
            copy_into(&mut before, world.material);
        }
        if world.flow.is_some() {
            copy_into(&mut before_flow, world.material);
        }
        for (position, (&pass, &rate)) in schedule.passes.iter().zip(schedule.rates).enumerate() {
            if rate > 1 && sched.rem_euclid(rate) != 0 {
                continue;
            }
            let counter = if rate > 1 { sched.div_euclid(rate) } else { tick };
            let pass_key = fold_in(key, tick.wrapping_mul(16).wrapping_add(position as i32) as u32);
            let phase = counter.rem_euclid(8) as u32;
            if pass == MOVE && world.flow.is_some() {
                fluids::flow::run(world, chem, pass_key, phase);
                copy_into(&mut before_flow, world.material);
            } else {
                PASSES[pass as usize](world, chem, pass_key, phase);
            }
        }
        if let Some(dig) = world.dig_progress.as_deref_mut() {
            for ((dig, old), new) in dig.iter_mut().zip(&before).zip(world.material.iter()) {
                *dig = if old == new { *dig } else { 0 };
            }
        }
        if world.flow.is_some() {
            let changed: Vec<bool> =
                before_flow.iter().zip(world.material.iter()).map(|(old, new)| old != new).collect();
            fluids::flow::refresh(world, chem, &changed, &changed);
        }
    }
}

fn copy_into(target: &mut Vec<u8>, source: &[u8]) {
    target.clear();
    target.extend_from_slice(source);
}
