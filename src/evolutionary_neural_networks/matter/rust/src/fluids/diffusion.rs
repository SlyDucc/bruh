//! Random exchange of unlike gas parcels inside 2x2x2 blocks (`matter_physics/fluids/diffusion.py`).

use crate::chem::{Chem, GAS};
use crate::grid::{block_offset, strides, World};
use crate::rng::{split, uniform, Key, RandInt};

/// Mass diffusivity of the gas mixture.
const DIFFUSIVITY_M2_S: f64 = 2e-5;

/// Swap gas pairs that no earlier step moved. `reserved` also holds the shell.
pub fn run(world: &mut World, chem: &Chem, key: Key, reserved: &[bool]) {
    let shape = world.shape();
    let [nx, ny, nz] = shape;
    let offset = block_offset(RandInt::new(split(key, 0), 8).at(0));
    let axes = RandInt::new(split(key, 1), 3);
    let exchange_key = split(key, 2);
    let steps = strides(shape);
    let chance = (6.0 * DIFFUSIVITY_M2_S) as f32 * chem.tick_s / (chem.cell_size_m * chem.cell_size_m);
    let gas = |world: &World, cell: usize| !reserved[cell] && chem.state[world.material[cell] as usize] == GAS;
    let block = |position: usize, axis: usize| (position + shape[axis] - offset[axis]) % shape[axis] / 2;
    for x in 1..nx - 1 {
        for y in 1..ny - 1 {
            for z in 1..nz - 1 {
                let cell = world.at(x, y, z);
                let position = [x, y, z];
                let unlike = |step: usize| world.material[cell] != world.material[cell + step];
                if !steps.into_iter().any(unlike) || !gas(world, cell) {
                    continue;
                }
                let axis = axes.at((block(x, 0) * (ny / 2) + block(y, 1)) * (nz / 2) + block(z, 2)) as usize;
                let next = cell + steps[axis];
                let lower = position[axis] % 2 == offset[axis];
                // Each pair is visited once, from its lower cell, so a swap cannot feed a second swap.
                if lower && unlike(steps[axis]) && gas(world, next) && uniform(exchange_key, cell) < chance {
                    world.swap_matter(cell, next);
                }
            }
        }
    }
}
