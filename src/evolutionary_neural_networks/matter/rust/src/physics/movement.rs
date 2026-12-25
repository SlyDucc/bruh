//! Move pass: gravity and flow by exchange inside 2x2x2 blocks, as `physics/move.py`.
//!
//! Corner `i` of a block has the inner offsets `(dx, dy, dz)` in its bits, high to low. The mirror reverses the inner
//! x and z axes, which sends corner `i` to `i ^ 5`. Every cell moves at most once per call, so a block's result is a
//! set of separate swaps and can be written while later rules read the registers.

use crate::bf16::to_f32;
use crate::chem::{effective_density, Chem, GAS, LIQUID, POWDER, SOLID};
use crate::grid::{block_offset, World};
use crate::rng::{split, uniform, Key};

const VERTICAL: [(usize, usize); 4] = [(2, 0), (3, 1), (6, 4), (7, 5)];
const SIDEWAYS: [(usize, usize); 8] = [(0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (2, 3), (4, 5), (6, 7)];

pub fn run(world: &mut World, chem: &Chem, key: Key, phase: u32) {
    exchange(world, chem, key, phase, false, None);
}

/// The two random streams of a call. The draw of a block depends on its index alone, so settled blocks draw nothing.
struct Draws {
    mirror: Key,
    sideways: Key,
    blocks: usize,
}

/// The flat cell index of each corner, and whether the block's pairs along x, y and z stay inside the grid.
struct Place {
    block: usize,
    cells: [usize; 8],
    inside: [bool; 3],
}

/// Swap cells inside the blocks of `phase`. `powders_only` keeps the swaps that involve a powder and drops the
/// sideways rule. A cell with `blocked` set never moves; the slice has one entry per cell.
pub fn exchange(world: &mut World, chem: &Chem, key: Key, phase: u32, powders_only: bool, blocked: Option<&[bool]>) {
    let [ox, oy, oz] = block_offset(phase);
    let (nx, ny, nz) = (world.nx, world.ny, world.nz);
    let draws = Draws { mirror: split(key, 0), sideways: split(key, 1), blocks: world.cell_count() / 8 };
    let mut block = 0;
    for x in (ox..nx + ox).step_by(2) {
        for y in (oy..ny + oy).step_by(2) {
            let (x1, y1) = ((x + 1) % nx, (y + 1) % ny);
            let rows = [world.at(x, y, 0), world.at(x, y1, 0), world.at(x1, y, 0), world.at(x1, y1, 0)];
            for z in (oz..nz + oz).step_by(2) {
                let z1 = if z + 1 == nz { 0 } else { z + 1 };
                let cells = std::array::from_fn(|i| rows[i >> 1] + if i & 1 == 0 { z } else { z1 });
                let place = Place { block, cells, inside: [x + 1 < nx, y + 1 < ny, z + 1 < nz] };
                block += 1;
                let material = place.cells.map(|cell| world.material[cell]);
                if u64::from_ne_bytes(material) != u64::from_ne_bytes([material[0]; 8]) {
                    settle_block(world, chem, &draws, place, material, powders_only, blocked);
                } else if chem.state[material[0] as usize] == GAS && place.inside[1] && !powders_only {
                    rise(world, chem, &place, material[0], blocked);
                }
            }
        }
    }
}

/// Swap the vertical pairs of a block of one gas, the only change that such a block allows.
#[inline]
fn rise(world: &mut World, chem: &Chem, place: &Place, gas: u8, blocked: Option<&[bool]>) {
    for (upper, lower) in VERTICAL {
        let (above, below) = (place.cells[upper], place.cells[lower]);
        let (cool, warm) = (to_f32(world.temp[above]), to_f32(world.temp[below]));
        // Density falls with temperature, so most pairs need no division.
        if warm > cool
            && effective_density(chem, gas, warm) < effective_density(chem, gas, cool)
            && !blocked.is_some_and(|blocked| blocked[above] || blocked[below])
        {
            world.swap_matter(above, below);
        }
    }
}

/// The registers of one block after the mirror. The rules read them, and swaps go to the world.
struct Block<'a, 'b> {
    world: &'a mut World<'b>,
    cells: [usize; 8],
    material: [u8; 8],
    state: [u8; 8],
    density: [f32; 8],
    moved: [bool; 8],
    inside: [bool; 3],
}

impl Block<'_, '_> {
    #[inline]
    fn swap(&mut self, a: usize, b: usize) {
        self.moved[a] = true;
        self.moved[b] = true;
        self.world.swap_matter(self.cells[a], self.cells[b]);
    }

    /// A denser movable cell swaps with the cell below it.
    fn fall(&mut self, powders_only: bool) {
        for (upper, lower) in VERTICAL {
            let (above, below) = (self.state[upper], self.state[lower]);
            let powders = (above == POWDER) as u8 + (below == POWDER) as u8;
            if above != SOLID
                && below != SOLID
                && powders != 2
                && (powders == 1 || !powders_only)
                && self.density[lower] < self.density[upper]
                && !self.moved[upper]
                && !self.moved[lower]
            {
                self.swap(upper, lower);
            }
        }
    }

    /// A powder or liquid that cannot fall slides down to a lighter fluid beside or across the block.
    ///
    /// The registers of the target stay as they are: `fall` has swapped every source above a lighter fluid, so a later
    /// source above this target is held up with either density.
    fn slide(&mut self, powders_only: bool) {
        let [inside_x, _, inside_z] = self.inside;
        for upper in [2, 3, 6, 7] {
            let below = upper ^ 2;
            let source = self.state[upper] == POWDER || (self.state[upper] == LIQUID && !powders_only);
            let can_fall = self.state[below] != SOLID && self.density[below] < self.density[upper];
            if !source || can_fall || self.moved[upper] {
                continue;
            }
            for (target, inside) in [(below ^ 4, inside_x), (below ^ 1, inside_z), (below ^ 5, inside_x && inside_z)] {
                let fluid = self.state[target] == GAS || self.state[target] == LIQUID;
                if inside && fluid && self.density[target] < self.density[upper] && !self.moved[target] {
                    self.swap(upper, target);
                    break;
                }
            }
        }
    }

    /// A liquid spreads into a lighter cell, and a gas into a gas of another material, by the chance of the source.
    fn spread(&mut self, chem: &Chem, draws: &Draws, block: usize) {
        for (a, b) in SIDEWAYS {
            let inside = if a ^ b == 4 { self.inside[0] } else { self.inside[2] };
            if !inside || self.moved[a] || self.moved[b] || self.state[a] == SOLID || self.state[b] == SOLID {
                continue;
            }
            let gases = self.state[a] == GAS && self.state[b] == GAS && self.material[a] != self.material[b];
            let spreads = |source: usize, target: usize| {
                let flows = self.state[source] == LIQUID && self.density[target] < self.density[source];
                (flows || gases)
                    && uniform(draws.sideways, source * draws.blocks + block)
                        < chem.spread_chance[self.material[source] as usize]
            };
            if spreads(a, b) || spreads(b, a) {
                self.swap(a, b);
            }
        }
    }
}

fn settle_block(
    world: &mut World,
    chem: &Chem,
    draws: &Draws,
    place: Place,
    material: [u8; 8],
    powders_only: bool,
    blocked: Option<&[bool]>,
) {
    if is_idle(world, chem, &place.cells, &material) {
        return;
    }
    let flip = if uniform(draws.mirror, place.block) < 0.5 { 5 } else { 0 };
    let cells: [usize; 8] = std::array::from_fn(|i| place.cells[i ^ flip]);
    let material: [u8; 8] = std::array::from_fn(|i| material[i ^ flip]);
    let mut block = Block {
        state: material.map(|id| chem.state[id as usize]),
        density: std::array::from_fn(|i| effective_density(chem, material[i], to_f32(world.temp[cells[i]]))),
        moved: blocked.map_or([false; 8], |blocked| cells.map(|cell| blocked[cell])),
        inside: place.inside,
        world,
        cells,
        material,
    };
    if block.inside[1] {
        block.fall(powders_only);
        block.slide(powders_only);
    }
    if !powders_only {
        block.spread(chem, draws, place.block);
    }
}

/// Return whether all movable corners hold one material at one density, so that no rule can start a swap.
#[inline]
fn is_idle(world: &World, chem: &Chem, cells: &[usize; 8], material: &[u8; 8]) -> bool {
    let mut first = None;
    for (&id, &cell) in material.iter().zip(cells) {
        let state = chem.state[id as usize];
        if state == SOLID {
            continue;
        }
        // The temperature changes the density of a gas only.
        let kind = (id, if state == GAS { world.temp[cell] } else { 0 });
        if *first.get_or_insert(kind) != kind {
            return false;
        }
    }
    true
}
