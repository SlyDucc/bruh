//! Fluid density and whole-parcel moves shared by the steps of the solver.

use crate::bf16::to_f32;
use crate::chem::{effective_density, Chem, GAS, LIQUID};
use crate::grid::World;

pub const GRAVITY_M_S2: f32 = 9.81;
/// Slower faces count as at rest.
pub const REST_M_S: f32 = 1e-5;

/// Density of the gas or liquid in one cell in kg/m^3, or 0 for a solid or powder.
#[inline(always)]
pub fn density_at(world: &World, chem: &Chem, cell: usize) -> f32 {
    let material = world.material[cell];
    match chem.state[material as usize] {
        GAS | LIQUID => effective_density(chem, material, to_f32(world.temp[cell])),
        _ => 0.0,
    }
}

pub fn fluid_density(world: &World, chem: &Chem) -> Vec<f32> {
    (0..world.cell_count()).map(|cell| density_at(world, chem, cell)).collect()
}

/// Carry the matter of each `(source, target)` pair to its target. Every target must also be a source.
pub fn gather(world: &mut World, moves: &[(usize, usize)]) {
    fn carry<T: Copy>(field: &mut [T], moves: &[(usize, usize)]) {
        let taken: Vec<T> = moves.iter().map(|&(source, _)| field[source]).collect();
        for (&(_, target), value) in moves.iter().zip(taken) {
            field[target] = value;
        }
    }
    carry(world.material, moves);
    carry(world.temp, moves);
    carry(world.charge, moves);
    carry(world.burn, moves);
    carry(world.age, moves);
    if let Some(moisture) = world.moisture.as_deref_mut() {
        carry(moisture, moves);
    }
}
