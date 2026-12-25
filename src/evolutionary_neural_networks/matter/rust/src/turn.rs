//! One agent step of one world after the brains: act, run the physics and settle, as `resolve_step` in
//! `world/step.py`.

use crate::agents::actions::{act, Event};
use crate::agents::body::{Bodies, BodyConfig, Matter};
use crate::agents::effects::{settle, Before};
use crate::fluids::flow::refresh;
use crate::grid::World;
use crate::rng::{split, Key};
use crate::step::{run_ticks, Schedule};

/// What one step reports beside the new world. Each array has one row per body.
pub struct Report<'a> {
    pub reward: &'a mut [f32],
    pub food: &'a mut [f32],
    /// Health after the actions and before the physics.
    pub health: &'a mut [f32],
    /// Shape `(bodies, 7)`: dug, placed, target x, y, z, material before and after.
    pub events: &'a mut [i32],
}

/// What the bodies and the physics of one step follow.
pub struct Rules<'a> {
    pub matter: Matter<'a>,
    pub config: &'a BodyConfig,
    pub schedule: Schedule<'a>,
}

/// Run one step from the action logits and return the next key.
pub fn take_turn(
    world: &mut World,
    bodies: &mut Bodies,
    rules: &Rules,
    logits: &[f32],
    key: Key,
    report: Report,
) -> Key {
    let Rules { matter, config, schedule } = rules;
    let (energy, health) = (bodies.energy.to_vec(), bodies.health.to_vec());
    let mut costs = vec![0.0; bodies.count()];
    let material = world.flow.is_some().then(|| world.material.to_vec());
    let events = act(world, bodies, *matter, config, logits, split(key, 1), &mut costs);
    if let Some(material) = material {
        let changed: Vec<bool> = material.iter().zip(&*world.material).map(|(old, new)| old != new).collect();
        refresh(world, matter.chem, &changed, &changed);
    }
    for (body, food) in report.food.iter_mut().enumerate() {
        let eaten = (bodies.energy[body] - energy[body] + costs[body]).max(0.0);
        *food = if bodies.health[body] < health[body] { 0.0 } else { eaten };
    }
    report.health.copy_from_slice(bodies.health);
    for (event, out) in events.iter().zip(report.events.as_chunks_mut().0) {
        *out = row(event);
    }
    run_ticks(world, matter.chem, split(key, 2), schedule);
    settle(world, bodies, *matter, config, Before { energy: &energy, health: &health, costs: &costs }, report.reward);
    split(key, 0)
}

fn row(event: &Event) -> [i32; 7] {
    let [x, y, z] = event.target;
    [event.dug as i32, event.placed as i32, x, y, z, event.before as i32, event.after as i32]
}
