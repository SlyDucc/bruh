//! Charge pass: diffusion through conductors and charged transforms, as `matter_physics/physics/charge.py`.

use crate::chem::Chem;
use crate::grid::World;
use crate::rng::Key;
use crate::stencil::{shift_row, side_rows};

const RATE_PER_S: f32 = 3.0;
/// Bound that keeps the 6-neighbor diffusion a convex combination.
const MAX_COEFF: f32 = 1.0 / 6.0;

pub fn run(world: &mut World, chem: &Chem, _key: Key, _phase: u32) {
    let is_charged = |row: &[i8]| row.iter().fold(0, |any, &value| any | value) != 0;
    if !is_charged(world.charge) {
        return;
    }
    let coeff = (RATE_PER_S * chem.tick_s).min(MAX_COEFF);
    let shape @ [nx, ny, nz] = [world.nx, world.ny, world.nz];
    let old = world.charge.to_vec();
    let charged: Vec<bool> = old.chunks_exact(nz).map(is_charged).collect();
    // An insulator gives and receives no charge, so its gap weight is zero.
    let conducts: Vec<i32> = world.material.iter().map(|&m| chem.conducts[m as usize] as i32).collect();
    let (mut charge_up, mut charge_down) = (vec![0; nz], vec![0; nz]);
    let (mut conducts_up, mut conducts_down) = (vec![0; nz], vec![0; nz]);
    let mut gaps = vec![0i32; nz];
    for x in 0..nx {
        for y in 0..ny {
            let start = world.at(x, y, 0);
            let row = start..start + nz;
            let sides = side_rows(shape, x, y).map(|side| side..side + nz);
            let charge = &old[row.clone()];
            if !charged[start / nz] && !sides.iter().any(|side| charged[side.start / nz]) {
                continue;
            }
            shift_row(charge, &mut charge_up, &mut charge_down);
            shift_row(&conducts[row.clone()], &mut conducts_up, &mut conducts_down);
            gaps.fill(0);
            let mut add = |others: &[i8], weights: &[i32]| {
                for (((gap, &own), &other), &weight) in gaps.iter_mut().zip(charge).zip(others).zip(weights) {
                    *gap += weight * (other as i32 - own as i32);
                }
            };
            for side in sides {
                add(&old[side.clone()], &conducts[side]);
            }
            add(&charge_up, &conducts_up);
            add(&charge_down, &conducts_down);
            for (index, &gap) in row.zip(&gaps) {
                let own = old[index] as f32;
                let next = if conducts[index] != 0 { own + coeff * gap as f32 } else { own };
                let next = next.round_ties_even().clamp(-127.0, 127.0) as i8;
                let into = chem.charged_into[world.material[index] as usize];
                let transform = next != 0 && into >= 0;
                world.charge[index] = if transform { 0 } else { next };
                if transform {
                    world.material[index] = into as u8;
                }
            }
        }
    }
}
