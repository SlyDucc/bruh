//! Contact reactions between ordered cell pairs inside 2x2x2 blocks, as `matter_physics/chemistry/react.py`.
//!
//! The pairing axis is `phase % 3`. A pair across the wrap edge of that axis never reacts. A draw happens only for a
//! slot that can fire, because the draw of a slot depends on its flat index alone.

use crate::bf16::to_f32;
use crate::chem::{Chem, K_REACT};
use crate::grid::{block_offset, classify, World};
use crate::rng::{split, uniform, Key};

/// First corner of the 4 pairs for each pairing axis; corner `(dx << 2) | (dy << 1) | dz`.
const FIRST: [[usize; 4]; 3] = [[0, 1, 2, 3], [0, 1, 4, 5], [0, 2, 4, 6]];

/// The cell state that a reaction slot tests.
#[derive(Clone, Copy)]
struct Site {
    temp: f32,
    charged: bool,
    burning: bool,
}

impl Site {
    fn read(world: &World, cell: usize) -> Self {
        Self { temp: to_f32(world.temp[cell]), charged: world.charge[cell] != 0, burning: world.burn[cell] > 0 }
    }

    fn fits(self, chem: &Chem, slot: usize) -> bool {
        // -1 is any, 0 is must be false, 1 is must be true.
        let allows = |need: i32, holds: bool| need == -1 || need == holds as i32;
        chem.temp_lo[slot] <= self.temp
            && self.temp <= chem.temp_hi[slot]
            && allows(chem.charged_req[slot], self.charged)
            && allows(chem.burning_req[slot], self.burning)
    }
}

/// Return the slot index of the first reaction that fires for one pair.
fn fired_slot(world: &World, chem: &Chem, pair: usize, cells: [usize; 2], key: Key, draw: usize) -> Option<usize> {
    let [first, second] = cells.map(|cell| Site::read(world, cell));
    (0..K_REACT).find(|&k| {
        let slot = pair * K_REACT + k;
        chem.chance[slot] > 0.0
            && first.fits(chem, slot)
            && second.fits(chem, slot)
            && uniform(key, draw * K_REACT + k) < chem.chance[slot]
    })
}

fn convert(world: &mut World, cell: usize, product: i32) {
    if product < 0 || product as u8 == world.material[cell] {
        return;
    }
    world.material[cell] = product as u8;
    world.age[cell] = 0;
    world.burn[cell] = 0;
    if let Some(moisture) = world.moisture.as_deref_mut() {
        moisture[cell] = 0;
    }
}

/// Return for each material the bits of the partners it reacts with as the first cell, and its own bit as the second.
///
/// Eight bits serve all partners, so a shared bit can only add candidates.
fn partner_bits(chem: &Chem) -> [[u8; 256]; 2] {
    let (mut wants, mut offers) = ([0; 256], [0; 256]);
    let reacts = |first: usize, second: usize| {
        let pair = (first * chem.n + second) * K_REACT;
        chem.chance[pair..pair + K_REACT].iter().any(|&chance| chance > 0.0)
    };
    let mut bit = 1u8;
    for (second, offer) in offers.iter_mut().enumerate().take(chem.n) {
        for first in (0..chem.n).filter(|&first| reacts(first, second)) {
            wants[first] |= bit;
            *offer = bit;
        }
        if *offer != 0 {
            bit = bit.rotate_left(1);
        }
    }
    [wants, offers]
}

pub fn run(world: &mut World, chem: &Chem, key: Key, phase: u32) {
    let axis = phase as usize % 3;
    let offset = block_offset(phase);
    let key = split(key, 0);
    let size = [world.nx, world.ny, world.nz];
    let blocks = size.map(|n| n / 2);
    // Along the pairing axis, the last block of a shifted grid pairs across the wrap edge.
    let mut stop = blocks;
    stop[axis] -= offset[axis];
    let step = [4, 2, 1][axis];
    // A reaction changes only the two cells of its pair, and no other pair of this pass reads them.
    let [wants, offers] = partner_bits(chem).map(|table| classify(world.material, &table));
    let row_bits = |cells: &[u8]| -> Vec<u8> {
        cells.chunks_exact(size[2]).map(|row| row.iter().fold(0, |bits, &cell| bits | cell)).collect()
    };
    let (row_wants, row_offers) = (row_bits(&wants), row_bits(&offers));
    // Divisions would dominate the pass.
    let wrapped = |at: usize, axis: usize| if at >= size[axis] { at - size[axis] } else { at };
    for bx in 0..stop[0] {
        for by in 0..stop[1] {
            for (p, &corner) in FIRST[axis].iter().enumerate() {
                let row = |corner: usize| {
                    let x = wrapped(2 * bx + offset[0] + (corner >> 2), 0);
                    let y = wrapped(2 * by + offset[1] + ((corner >> 1) & 1), 1);
                    (x * size[1] + y, offset[2] + (corner & 1))
                };
                let (row_1, dz_1) = row(corner);
                let (row_2, dz_2) = row(corner + step);
                if row_wants[row_1] & row_offers[row_2] == 0 {
                    continue;
                }
                for bz in 0..stop[2] {
                    let cells = [(row_1, dz_1), (row_2, dz_2)].map(|(row, dz)| row * size[2] + wrapped(2 * bz + dz, 2));
                    if wants[cells[0]] & offers[cells[1]] == 0 {
                        continue;
                    }
                    let [a, b] = cells.map(|cell| world.material[cell] as usize);
                    let pair = a * chem.n + b;
                    let draw = ((bx * blocks[1] + by) * blocks[2] + bz) * 4 + p;
                    if let Some(k) = fired_slot(world, chem, pair, cells, key, draw) {
                        convert(world, cells[0], chem.prod_a[pair * K_REACT + k]);
                        convert(world, cells[1], chem.prod_b[pair * K_REACT + k]);
                    }
                }
            }
        }
    }
}
