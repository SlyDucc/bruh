//! Heat pass: conduction, boundary temperatures and phase changes, as `physics/heat.py`.

use crate::bf16::to_f32;
use crate::chem::Chem;
use crate::grid::World;
use crate::rng::{bits, Key};
use crate::stencil::{flush, PairTable, Rows};

/// Six neighbors at this cap move at most 3/4 of a cell's heat.
const MAX_PAIR_SHARE: f32 = 0.125;

fn share_table(chem: &Chem) -> PairTable {
    let capacity = |m: usize| chem.density[m] * chem.heat_capacity[m];
    let factor = chem.heat_speedup * chem.tick_s / (chem.cell_size_m * chem.cell_size_m);
    PairTable::new(chem.n, |cell, neighbor| {
        let (cap, other_cap) = (capacity(cell), capacity(neighbor));
        let (k, other_k) = (chem.diffusivity[cell] * cap, chem.diffusivity[neighbor] * other_cap);
        let sum = k + other_k;
        let pair = if sum > 0.0 { 2.0 * k * other_k / sum } else { 0.0 };
        let conductance = (pair * factor).min(MAX_PAIR_SHARE * cap.min(other_cap));
        if cap > 0.0 {
            conductance / cap
        } else {
            0.0
        }
    })
}

/// Return the temperatures after conduction and the boundary rows.
fn conduct(world: &World, chem: &Chem) -> Vec<f32> {
    let share = chem.heat_share.get_or_init(|| share_table(chem));
    let shape @ [nx, ny, nz] = [world.nx, world.ny, world.nz];
    let temp: Vec<f32> = world.temp.iter().map(|&bits| to_f32(bits)).collect();
    let mut warmed = vec![0.0; temp.len()];
    let mut rows = Rows::new(shape, world.material, &temp);
    for x in 0..nx {
        for y in 0..ny {
            let start = world.at(x, y, 0);
            let row = start..start + nz;
            let out = &mut warmed[row.clone()];
            if y == 0 || y == ny - 1 {
                out.fill(if y == 0 { chem.geo_temp } else { chem.sky_temp });
                continue;
            }
            rows.add_gains(out, share, x, y);
            for (value, &old) in out.iter_mut().zip(&temp[row]) {
                *value = flush(old + *value);
            }
        }
    }
    warmed
}

/// Change the cells past a threshold of their material; the high threshold comes first.
fn change_phases(world: &mut World, chem: &Chem, temp: &[f32]) {
    let limit = |into: i32, value: f32, never: f32| if into >= 0 { value } else { never };
    let high: [f32; 256] = std::array::from_fn(|m| limit(chem.high_into[m], chem.temp_high[m], f32::INFINITY));
    let low: [f32; 256] = std::array::from_fn(|m| limit(chem.low_into[m], chem.temp_low[m], f32::NEG_INFINITY));
    for (row, temps) in temp.chunks_exact(world.nz).enumerate() {
        let start = row * world.nz;
        let materials = &world.material[start..start + world.nz];
        let passed = |(&m, &t): (&u8, &f32)| (t > high[m as usize]) | (t < low[m as usize]);
        if !materials.iter().zip(temps).fold(false, |any, cell| any | passed(cell)) {
            continue;
        }
        for (index, &t) in (start..).zip(temps) {
            let m = world.material[index] as usize;
            let into = if t > high[m] {
                chem.high_into[m]
            } else if t < low[m] {
                chem.low_into[m]
            } else {
                continue;
            };
            world.material[index] = into as u8;
            world.burn[index] = 0;
            world.age[index] = 0;
            if let Some(moisture) = world.moisture.as_deref_mut() {
                moisture[index] = 0;
            }
        }
    }
}

/// Round to bfloat16 up or down at random, so that the mean stays exact; one hash of the cell index gives the draw.
fn store(out: &mut [u16], temp: &[f32], key: Key) {
    let offset = bits(key, 0);
    for ((index, out), &value) in (0u32..).zip(out).zip(temp) {
        let mixed = index.wrapping_add(offset).wrapping_mul(0x9E37_79B1);
        let draw = (mixed ^ (mixed >> 15)).wrapping_mul(0x85EB_CA6B) >> 16;
        *out = (value.to_bits().wrapping_add(draw) >> 16) as u16;
    }
}

pub fn run(world: &mut World, chem: &Chem, key: Key, _phase: u32) {
    let temp = conduct(world, chem);
    change_phases(world, chem, &temp);
    store(world.temp, &temp, key);
}
