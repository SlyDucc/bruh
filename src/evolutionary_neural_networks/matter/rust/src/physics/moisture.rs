//! Moisture pass: soaking, capillary diffusion and surface drying, as `matter_physics/physics/moisture.py`.

use crate::bf16::to_f32;
use crate::chem::Chem;
use crate::grid::World;
use crate::rng::{fill_uniform, Key};
use crate::stencil::{any_material, inside, look_up, shift_row, side_rows, PairTable, Rows};

const SOAK_SIDE: f32 = 0.25;
const SOAK_ABOVE: f32 = 0.5;
/// Flags of a neighbor material.
const SOURCE: u8 = 1;
const EMPTY: u8 = 2;

/// Water per cell after soaking, as a fraction of a full cell and as a fraction of the material capacity.
struct Soaked {
    water: Vec<f32>,
    saturation: Vec<f32>,
    /// All `SOURCE` and `EMPTY` flags of the 6 neighbors.
    touching: Vec<u8>,
}

/// Soak the rows that hold a porous cell. A cell without capacity holds no water, so other rows stay zero.
fn soak(world: &World, chem: &Chem, moisture: &[u8], porous: &[bool]) -> Soaked {
    let (len, shape @ [_, ny, nz]) = (world.cell_count(), [world.nx, world.ny, world.nz]);
    let mut soaked = Soaked { water: vec![0.0; len], saturation: vec![0.0; len], touching: vec![0; len] };
    let kinds: [u8; 256] = std::array::from_fn(|m| {
        (if chem.water_source[m] { SOURCE } else { 0 }) | (if chem.empty[m] { EMPTY } else { 0 })
    });
    let mut flags = vec![0; len];
    for (flags, row) in flags.chunks_exact_mut(nz).zip(world.material.chunks_exact(nz)) {
        look_up(&kinds, row, inside(row), flags);
    }
    let (mut up, mut down, mut capacity) = (vec![0; nz], vec![0; nz], vec![0.0; nz]);
    for row in (0..porous.len()).filter(|&row| porous[row]) {
        let start = row * nz;
        let cells = start..start + nz;
        let [a, b, above, below] = side_rows(shape, row / ny, row % ny).map(|side| &flags[side..side + nz]);
        shift_row(&flags[cells.clone()], &mut up, &mut down);
        let (up, down) = (&up[..nz], &down[..nz]);
        let materials = &world.material[cells.clone()];
        look_up(&chem.water_capacity, materials, inside(materials), &mut capacity);
        let (capacity, stored) = (&capacity[..nz], &moisture[cells.clone()]);
        let touching = &mut soaked.touching[cells.clone()];
        let (water, saturation) = (&mut soaked.water[cells.clone()], &mut soaked.saturation[cells]);
        for z in 0..nz {
            touching[z] = a[z] | b[z] | above[z] | below[z] | up[z] | down[z];
        }
        for z in 0..nz {
            let held = (stored[z] as f32 * (1.0 / 255.0)).min(capacity[z]);
            let rate = if above[z] & SOURCE != 0 { SOAK_ABOVE } else { SOAK_SIDE };
            let wet = held + (capacity[z] - held) * rate;
            water[z] = if touching[z] & SOURCE != 0 { wet } else { held };
            saturation[z] = if capacity[z] > 0.0 { water[z] / capacity[z] } else { 0.0 };
        }
    }
    soaked
}

/// Round `values` in `[0, 1]` to `0..=255`, up or down at random so that the mean stays exact.
#[inline]
fn store(out: &mut [u8], values: &mut [f32], key: Key, start: usize, draws: &mut [f32]) {
    const RUN: usize = 8;
    values.iter_mut().for_each(|value| *value = (*value * 255.0).clamp(0.0, 255.0));
    let (runs, rest) = values.as_chunks::<RUN>();
    let (draw_runs, draw_rest) = draws.as_chunks_mut::<RUN>();
    for (run, (draws, scaled)) in draw_runs.iter_mut().zip(runs).enumerate() {
        // A whole number never rounds up, so its draw does not matter.
        if scaled.iter().fold(0, |parts, &value| parts + (value.floor() != value) as i32) > 0 {
            fill_uniform(key, start + run * RUN, draws);
        }
    }
    fill_uniform(key, start + runs.len() * RUN, &mut draw_rest[..rest.len()]);
    for ((out, &value), &draw) in out.iter_mut().zip(&*values).zip(&*draws) {
        let whole = value as i32;
        *out = (whole + (draw < value - whole as f32) as i32).min(255) as u8;
    }
}

pub fn run(world: &mut World, chem: &Chem, key: Key, _phase: u32) {
    let Some(moisture) = world.moisture.take() else { return };
    let (shape @ [_, ny, nz], material) = ([world.nx, world.ny, world.nz], &*world.material);
    let porous: Vec<bool> =
        material.chunks_exact(nz).map(|row| any_material(row, |m| chem.water_capacity[m as usize] > 0.0)).collect();
    let soaked = soak(world, chem, moisture, &porous);
    let share = chem
        .moisture_share
        .get_or_init(|| PairTable::new(chem.n, |cell, other| chem.moisture_pair_g[cell * chem.n + other]));
    let mut rows = Rows::new(shape, material, &soaked.saturation);
    let (mut water, mut draws) = (vec![0.0; nz], vec![0.0; nz]);
    let (mut capacity, mut evaporation) = (vec![0.0; nz], vec![0.0; nz]);
    for (row, out) in moisture.chunks_exact_mut(nz).enumerate() {
        if !porous[row] {
            out.fill(0);
            continue;
        }
        let start = row * nz;
        let cells = start..start + nz;
        rows.gains(&mut water, share, row / ny, row % ny);
        look_up(&chem.water_capacity, &material[cells.clone()], rows.inside(row), &mut capacity);
        look_up(&chem.evap_rate, &material[cells.clone()], rows.inside(row), &mut evaporation);
        let (water, capacity, evaporation) = (&mut water[..nz], &capacity[..nz], &evaporation[..nz]);
        let (held, touching) = (&soaked.water[cells.clone()], &soaked.touching[cells.clone()]);
        let temp = &world.temp[cells];
        for z in 0..nz {
            let wet = (held[z] + water[z]).max(0.0).min(capacity[z]);
            let warmth = (to_f32(temp[z]) * (1.0 / 20.0)).clamp(0.1, 3.0);
            let dried = (wet - evaporation[z] * warmth).max(0.0);
            water[z] = if touching[z] == EMPTY { dried } else { wet };
        }
        store(out, water, key, start, &mut draws);
    }
    world.moisture = Some(moisture);
}
