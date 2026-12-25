//! One world's bodies, their constants, and the material traits that only bodies use.

use crate::chem::{Chem, GAS, LIQUID};
use crate::grid::World;

/// Declare the body constants that Python passes as one `f32` array in this order.
macro_rules! body_config {
    ($($field:ident),* $(,)?) => {
        /// The part of `BodyConfig` that the actions and effects read. A flag is 0 or 1.
        pub struct BodyConfig { $(pub $field: f32),* }

        impl BodyConfig {
            /// The Python names in order, for the error text.
            const NAMES: &'static [&'static str] = &[$(stringify!($field)),*];

            pub fn read(values: &[f32]) -> Result<Self, String> {
                let Ok([$($field),*]) = <[f32; Self::NAMES.len()]>::try_from(values) else {
                    return Err(format!("the body constants are not {:?}", Self::NAMES));
                };
                Ok(Self { $($field),* })
            }
        }
    };
}

body_config! {
    allow_place, max_energy, max_health, life_cost, move_cost, turn_cost, eat_cost, action_cost, signal_cost,
    dig_strength, eat_max_hardness, push_strength, signal_amp, passive_move_sound, passive_dig_sound, temp_comfort_lo,
    temp_comfort_hi, temp_harm_rate, fire_damage, crush_damage, starve_damage, oxygen_use, oxygen_recovery,
    drown_damage, heal_rate, health_m_weight, signal_channels, allow_signal,
}

/// Traits by material that all worlds share, in the order of `TRAIT_TABLES` in `world/native_step.py`.
pub struct Traits<'a> {
    pub mass: &'a [f32],
    pub hardness: &'a [f32],
    pub dig_steps: &'a [f32],
    pub dig_cost: &'a [f32],
    pub edible: &'a [f32],
    pub submerges: &'a [f32],
    pub damage: &'a [f32],
    pub carryable: &'a [f32],
}

impl<'a> Traits<'a> {
    pub fn read(n: usize, values: &'a [f32]) -> Result<Self, String> {
        if n == 0 || values.len() != 8 * n {
            return Err("the trait tables have a wrong size".into());
        }
        let table = |index: usize| &values[index * n..(index + 1) * n];
        Ok(Self {
            mass: table(0),
            hardness: table(1),
            dig_steps: table(2),
            dig_cost: table(3),
            edible: table(4),
            submerges: table(5),
            damage: table(6),
            carryable: table(7),
        })
    }
}

/// Everything about the materials that the bodies of one world need. A task can change the food of a world.
#[derive(Clone, Copy)]
pub struct Matter<'a> {
    pub chem: &'a Chem,
    pub traits: &'a Traits<'a>,
    pub energy: &'a [f32],
    pub toxicity: &'a [f32],
}

impl Matter<'_> {
    /// Return whether a body can stand in a material.
    pub fn passable(&self, material: u8) -> bool {
        matches!(self.chem.state[material as usize], LIQUID | GAS)
    }

    pub fn liquid(&self, material: u8) -> bool {
        self.chem.state[material as usize] == LIQUID
    }
}

pub type Place = [i32; 3];

/// The two horizontal axes `(x, z)` of a facing.
pub const FORWARD: [[i32; 2]; 4] = [[1, 0], [0, 1], [-1, 0], [0, -1]];
pub const RIGHT: [[i32; 2]; 4] = [[0, 1], [-1, 0], [0, -1], [1, 0]];

/// Return whether a cell is inside the outer shell.
pub fn interior(world: &World, place: Place) -> bool {
    place.iter().zip(world.shape()).all(|(&at, size)| (1..size as i32 - 1).contains(&at))
}

/// Return the nearest cell of the grid.
pub fn clamped(world: &World, place: Place) -> usize {
    let shape = world.shape();
    let [x, y, z] = std::array::from_fn(|axis| place[axis].clamp(0, shape[axis] as i32 - 1) as usize);
    world.at(x, y, z)
}

pub fn material_at(world: &World, place: Place) -> u8 {
    world.material[clamped(world, place)]
}

/// The bodies of one world. An inventory array has `slots` entries for each body.
pub struct Bodies<'a> {
    pub slots: usize,
    /// Vocal values per body.
    pub voices: usize,
    /// Shape `(bodies, 3)`.
    pub position: &'a mut [i32],
    pub facing: &'a mut [i32],
    pub energy: &'a mut [f32],
    pub health: &'a mut [f32],
    pub body_temp: &'a mut [f32],
    pub grounded: &'a mut [u8],
    pub inv_mat: &'a mut [u8],
    /// bfloat16 bits.
    pub inv_temp: &'a mut [u16],
    pub inv_age: &'a mut [u8],
    pub inv_burn: &'a mut [u8],
    pub inv_has: &'a mut [u8],
    pub alive: &'a mut [u8],
    pub signal: &'a mut [f32],
    pub oxygen: &'a mut [f32],
    /// `None` when a carried block dries out.
    pub inv_moisture: Option<&'a mut [u8]>,
}

impl Bodies<'_> {
    pub fn count(&self) -> usize {
        self.alive.len()
    }

    pub fn place(&self, body: usize) -> Place {
        std::array::from_fn(|axis| self.position[3 * body + axis])
    }

    pub fn set_place(&mut self, body: usize, place: Place) {
        self.position[3 * body..3 * body + 3].copy_from_slice(&place);
    }

    pub fn is_alive(&self, body: usize) -> bool {
        self.alive[body] != 0
    }

    /// Return whether a living body other than `body` is at `place`.
    pub fn other_at(&self, body: usize, place: Place) -> bool {
        (0..self.count()).any(|other| other != body && self.is_alive(other) && self.place(other) == place)
    }

    /// Return whether a body at `place` rests on matter, on a body, or in liquid.
    pub fn grounded_at(&self, world: &World, matter: Matter, body: usize, place: Place) -> bool {
        let below = [place[0], (place[1] - 1).max(0), place[2]];
        place[1] <= 1
            || !matter.passable(material_at(world, below))
            || self.other_at(body, below)
            || matter.liquid(material_at(world, place))
    }

    /// Return the inventory entries of one body in the slot arrays.
    pub fn slot_range(&self, body: usize) -> std::ops::Range<usize> {
        body * self.slots..(body + 1) * self.slots
    }

    /// Return the top filled slot of a body as an index into the slot arrays.
    pub fn last_filled(&self, body: usize) -> Option<usize> {
        self.slot_range(body).rev().find(|&slot| self.inv_has[slot] != 0)
    }

    pub fn first_empty(&self, body: usize) -> Option<usize> {
        self.slot_range(body).find(|&slot| self.inv_has[slot] == 0)
    }
}
