//! Burial and the effects of the world on bodies after the physics, as `agents/bodies.py`.

use super::body::{clamped, interior, material_at, Bodies, BodyConfig, Matter};
use crate::bf16::to_f32;
use crate::grid::World;

const FACES: [[i32; 3]; 6] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

/// Lift each buried body into a free cell above it, or return its crush damage. All bodies move at once.
pub fn unbury(world: &World, bodies: &mut Bodies, matter: Matter, config: &BodyConfig) -> Vec<f32> {
    let mut lifts = vec![false; bodies.count()];
    let mut damage = vec![0.0; bodies.count()];
    for body in (0..bodies.count()).filter(|&body| bodies.is_alive(body)) {
        let [x, y, z] = bodies.place(body);
        if matter.passable(material_at(world, [x, y, z])) {
            continue;
        }
        let up = [x, y + 1, z];
        lifts[body] = interior(world, up) && matter.passable(material_at(world, up)) && !bodies.other_at(body, up);
        if !lifts[body] {
            damage[body] = config.crush_damage;
        }
    }
    for body in (0..bodies.count()).filter(|&body| lifts[body]) {
        bodies.position[3 * body + 1] += 1;
    }
    for body in 0..bodies.count() {
        bodies.grounded[body] = bodies.grounded_at(world, matter, body, bodies.place(body)) as u8;
    }
    damage
}

/// Energy and health before the actions, and what each step cost.
pub struct Before<'a> {
    pub energy: &'a [f32],
    pub health: &'a [f32],
    pub costs: &'a [f32],
}

/// Use oxygen when water covers the body and the cell above it. Return the drowning damage.
fn breathe(world: &World, bodies: &mut Bodies, matter: Matter, config: &BodyConfig, body: usize) -> f32 {
    let water = |material: u8| matter.traits.submerges[material as usize] != 0.0;
    let place @ [x, y, z] = bodies.place(body);
    let covered = y + 1 < world.ny as i32 && water(material_at(world, [x, y + 1, z]));
    let under = covered && water(material_at(world, place));
    let change = if under { -config.oxygen_use } else { config.oxygen_recovery };
    bodies.oxygen[body] = (bodies.oxygen[body] + change).clamp(0.0, 1.0);
    if under && bodies.oxygen[body] <= 0.0 {
        config.drown_damage
    } else {
        0.0
    }
}

/// Harm, heal and clamp the living bodies. Write the learning signal of each body to `reward`.
pub fn settle(
    world: &World,
    bodies: &mut Bodies,
    matter: Matter,
    config: &BodyConfig,
    before: Before,
    reward: &mut [f32],
) {
    let crushed = unbury(world, bodies, matter, config);
    for body in 0..bodies.count() {
        reward[body] = 0.0;
        if !bodies.is_alive(body) {
            continue;
        }
        let place @ [x, y, z] = bodies.place(body);
        let harm_at = |place| matter.traits.damage[material_at(world, place) as usize];
        let contact =
            FACES.iter().fold(harm_at(place), |worst, [dx, dy, dz]| worst.max(harm_at([x + dx, y + dy, z + dz])));
        let cell = clamped(world, place);
        let burning = if world.burn[cell] > 0 { config.fire_damage } else { 0.0 };
        let temp = 0.85 * bodies.body_temp[body] + 0.15 * to_f32(world.temp[cell]);
        let excess = (config.temp_comfort_lo - temp).max(temp - config.temp_comfort_hi).max(0.0);
        let drowning = breathe(world, bodies, matter, config, body);
        let starving = if bodies.energy[body] <= 0.0 { config.starve_damage } else { 0.0 };
        let harm = contact + burning + crushed[body] + config.temp_harm_rate * excess + drowning + starving;
        let heals = harm == 0.0 && bodies.energy[body] > 0.5 * config.max_energy;
        let heal = if heals { config.heal_rate } else { 0.0 };
        let health = (bodies.health[body] - harm + heal).clamp(0.0, config.max_health);
        let energy = bodies.energy[body].clamp(0.0, config.max_energy);
        let net = (energy - before.energy[body]) + before.costs[body];
        reward[body] = net + config.health_m_weight * (health - before.health[body]);
        bodies.health[body] = health;
        bodies.energy[body] = energy;
        bodies.body_temp[body] = temp;
        bodies.alive[body] = (health > 0.0) as u8;
    }
}
