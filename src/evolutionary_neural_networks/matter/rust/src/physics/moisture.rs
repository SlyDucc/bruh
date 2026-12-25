//! Moisture pass: soaking, capillary diffusion and surface drying, as `physics/moisture.py`.

use crate::bf16::to_f32;
use crate::chem::Chem;
use crate::grid::World;
use crate::rng::{fill_uniform, Key};
use crate::stencil::{shift_row, side_rows, PairTable, Rows};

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
    let flags: Vec<u8> = world.material.iter().map(|&m| kinds[m as usize]).collect();
    let (mut up, mut down) = (vec![0; nz], vec![0; nz]);
    for row in (0..porous.len()).filter(|&row| porous[row]) {
        let start = row * nz;
        let cells = start..start + nz;
        let sides = side_rows(shape, row / ny, row % ny).map(|side| &flags[side..side + nz]);
        shift_row(&flags[cells.clone()], &mut up, &mut down);
        let above = sides[2];
        let touching = &mut soaked.touching[cells.clone()];
        for near in sides.into_iter().chain([&up[..], &down[..]]) {
            touching.iter_mut().zip(near).for_each(|(all, &flag)| *all |= flag);
        }
        let outputs = soaked.water[cells.clone()].iter_mut().zip(&mut soaked.saturation[cells.clone()]);
        let inputs = world.material[cells.clone()].iter().zip(&moisture[cells]);
        let around = touching.iter().zip(above);
        for (((water, saturation), (&m, &stored)), (&touching, &above)) in outputs.zip(inputs).zip(around) {
            let cap = chem.water_capacity[m as usize];
            let held = (stored as f32 * (1.0 / 255.0)).min(cap);
            let rate = if above & SOURCE != 0 { SOAK_ABOVE } else { SOAK_SIDE };
            let wet = held + (cap - held) * rate;
            *water = if touching & SOURCE != 0 { wet } else { held };
            *saturation = if cap > 0.0 { *water / cap } else { 0.0 };
        }
    }
    soaked
}

/// Round `values` in `[0, 1]` to `0..=255`, up or down at random so that the mean stays exact.
fn store(out: &mut [u8], values: &[f32], key: Key, start: usize, draws: &mut [f32]) {
    let scale = |value: f32| (value * 255.0).clamp(0.0, 255.0);
    let is_exact = |value: f32| scale(value).floor() == scale(value);
    if values.iter().fold(true, |all, &value| all & is_exact(value)) {
        draws.fill(1.0);
    } else {
        fill_uniform(key, start, draws);
    }
    for ((out, &value), &draw) in out.iter_mut().zip(values).zip(&*draws) {
        let whole = scale(value).floor();
        let up = if draw < scale(value) - whole { 1.0 } else { 0.0 };
        *out = (whole + up).min(255.0) as u8;
    }
}

pub fn run(world: &mut World, chem: &Chem, key: Key, _phase: u32) {
    let Some(moisture) = world.moisture.take() else { return };
    let holds: [bool; 256] = chem.water_capacity.map(|cap| cap > 0.0);
    let (shape @ [_, ny, nz], material) = ([world.nx, world.ny, world.nz], &*world.material);
    let has_porous = |row: &[u8]| row.iter().fold(false, |any, &m| any | holds[m as usize]);
    let porous: Vec<bool> = material.chunks_exact(nz).map(has_porous).collect();
    let soaked = soak(world, chem, moisture, &porous);
    let share = chem
        .moisture_share
        .get_or_init(|| PairTable::new(chem.n, |cell, other| chem.moisture_pair_g[cell * chem.n + other]));
    let mut rows = Rows::new(shape, material, &soaked.saturation);
    let (mut water, mut draws) = (vec![0.0; nz], vec![0.0; nz]);
    for (row, out) in moisture.chunks_exact_mut(nz).enumerate() {
        if !porous[row] {
            out.fill(0);
            continue;
        }
        let start = row * nz;
        let cells = start..start + nz;
        water.fill(0.0);
        rows.add_gains(&mut water, share, row / ny, row % ny);
        let before = soaked.water[cells.clone()].iter().zip(&soaked.touching[cells.clone()]);
        let kinds = material[cells.clone()].iter().zip(&world.temp[cells]);
        for ((water, (&held, &touching)), (&m, &temp)) in water.iter_mut().zip(before).zip(kinds) {
            let wet = (held + *water).max(0.0).min(chem.water_capacity[m as usize]);
            let warmth = (to_f32(temp) * (1.0 / 20.0)).clamp(0.1, 3.0);
            let dried = (wet - chem.evap_rate[m as usize] * warmth).max(0.0);
            *water = if touching == EMPTY { dried } else { wet };
        }
        store(out, &water, key, start, &mut draws);
    }
    world.moisture = Some(moisture);
}
