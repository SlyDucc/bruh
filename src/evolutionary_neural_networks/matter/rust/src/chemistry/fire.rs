//! Heating, spread, burn-down and drying by fire, as `matter_physics/chemistry/fire.py`.
//!
//! Only cells that burn, touch a burning cell, or are at least `AUTO_IGNITE_TEMP` can change, so the pass visits the
//! rows that hold such cells.

use crate::bf16::{from_f32, to_f32};
use crate::chem::Chem;
use crate::grid::World;
use crate::rng::{uniform, Key};

const MAX_BURN_TEMP: f32 = 1000.0;
const AUTO_IGNITE_TEMP: f32 = 300.0;
/// Moisture that a cell in or near fire loses per run, of 255.
const DRY_STEP: u8 = 24;
/// The compiler puts air first; a burned-out cell with no `burn_into` becomes air.
const AIR: u8 = 0;

/// The burning cells and their heat at the start of the pass, in degrees per tick.
struct Flames {
    burning: Vec<bool>,
    heat: Vec<f32>,
    /// One flag per `(x, y)` row.
    rows: Vec<bool>,
}

impl Flames {
    fn read(world: &World, chem: &Chem) -> Self {
        let rows: Vec<bool> =
            world.burn.chunks_exact(world.nz).map(|row| row.iter().fold(0, |any, &burn| any | burn) != 0).collect();
        let len = if rows.contains(&true) { world.cell_count() } else { 0 };
        let mut flames = Self { burning: vec![false; len], heat: vec![0.0; len], rows };
        for (row, _) in flames.rows.iter().enumerate().filter(|(_, &lit)| lit) {
            for cell in row * world.nz..(row + 1) * world.nz {
                if world.burn[cell] > 0 {
                    flames.burning[cell] = true;
                    flames.heat[cell] = chem.burn_heat[world.material[cell] as usize] * chem.tick_s;
                }
            }
        }
        flames
    }

    /// Return the heat from the 6 face neighbors, and whether any of them burns.
    fn around(&self, world: &World, [x, y, z]: [usize; 3]) -> (f32, bool) {
        let cell = world.at(x, y, z);
        let layer = world.ny * world.nz;
        // The order of the sum decides its rounding.
        let neighbors = [
            (x + 1 < world.nx, cell.wrapping_add(layer)),
            (x > 0, cell.wrapping_sub(layer)),
            (y + 1 < world.ny, cell.wrapping_add(world.nz)),
            (y > 0, cell.wrapping_sub(world.nz)),
            (z + 1 < world.nz, cell.wrapping_add(1)),
            (z > 0, cell.wrapping_sub(1)),
        ];
        neighbors.iter().filter(|(inside, _)| *inside).fold((0.0, false), |(heat, lit), &(_, neighbor)| {
            (heat + self.heat[neighbor], lit | self.burning[neighbor])
        })
    }

    /// Return whether a row or one of its 4 neighbor rows burns.
    fn near_row(&self, world: &World, x: usize, y: usize) -> bool {
        let lit = |x: usize, y: usize| self.rows[x * world.ny + y];
        lit(x, y)
            || (x > 0 && lit(x - 1, y))
            || (x + 1 < world.nx && lit(x + 1, y))
            || (y > 0 && lit(x, y - 1))
            || (y + 1 < world.ny && lit(x, y + 1))
    }
}

/// Return the temperature after heating; a burning cell stays between its start temperature and the cap.
fn heated(chem: &Chem, material: usize, warmed: f32, own_heat: f32, burning: bool) -> f32 {
    if !burning || chem.burn_heat[material] <= 0.0 {
        return warmed;
    }
    let start = chem.start_temp[material];
    (warmed + own_heat).max(start).min(start.max(MAX_BURN_TEMP))
}

/// Return whether a cell that does not burn yet, but is hot or touches fire, ignites.
fn ignites(world: &World, chem: &Chem, material: usize, key: Key, cell: usize) -> bool {
    if chem.burn_ticks[material] <= 0 || chem.flammability[material] <= 0.0 {
        return false;
    }
    let wet = world.moisture.as_deref().map_or(0.0, |moisture| moisture[cell] as f32 * (1.0 / 255.0));
    uniform(key, cell) < chem.flammability[material] * (1.0 - 2.0 * wet).max(0.0)
}

/// What the start of the pass says about one cell.
struct Exposure {
    burning: bool,
    /// The cell is hot enough to ignite by itself, or a face neighbor burns.
    near_fire: bool,
    own_heat: f32,
    neighbor_heat: f32,
}

fn burn_cell(world: &mut World, chem: &Chem, key: Key, cell: usize, exposure: Exposure) {
    let material = world.material[cell] as usize;
    let warmed = to_f32(world.temp[cell]) + exposure.neighbor_heat;
    world.temp[cell] = from_f32(heated(chem, material, warmed, exposure.own_heat, exposure.burning));
    if exposure.burning {
        world.burn[cell] -= 1;
    } else if ignites(world, chem, material, key, cell) {
        world.burn[cell] = chem.burn_ticks[material] as u8;
    }
    let burned_out = exposure.burning && world.burn[cell] == 0;
    if burned_out {
        world.material[cell] = u8::try_from(chem.burn_into[material]).unwrap_or(AIR);
    }
    let burns = world.burn[cell] > 0;
    if let Some(moisture) = world.moisture.as_deref_mut() {
        let dried = if exposure.near_fire || burns { moisture[cell].saturating_sub(DRY_STEP) } else { moisture[cell] };
        moisture[cell] = if burned_out { 0 } else { dried };
    }
}

pub fn run(world: &mut World, chem: &Chem, key: Key, _phase: u32) {
    let hot = |temp: u16| to_f32(temp) >= AUTO_IGNITE_TEMP;
    let burns = world.burn.iter().fold(0, |any, &burn| any | burn) != 0;
    if !burns && world.temp.iter().fold(0, |count, &temp| count + hot(temp) as u32) == 0 {
        return;
    }
    let flames = Flames::read(world, chem);
    for x in 0..world.nx {
        for y in 0..world.ny {
            let row = world.at(x, y, 0);
            let lit = flames.near_row(world, x, y);
            if !lit && world.temp[row..row + world.nz].iter().fold(0, |count, &temp| count + hot(temp) as u32) == 0 {
                continue;
            }
            for z in 0..world.nz {
                let cell = row + z;
                let (neighbor_heat, touches) = if lit { flames.around(world, [x, y, z]) } else { (0.0, false) };
                let burning = lit && flames.burning[cell];
                let near_fire = touches || hot(world.temp[cell]);
                if burning || near_fire {
                    let own_heat = if burning { flames.heat[cell] } else { 0.0 };
                    burn_cell(world, chem, key, cell, Exposure { burning, near_fire, own_heat, neighbor_heat });
                }
            }
        }
    }
}
