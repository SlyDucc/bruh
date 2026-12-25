//! The compiled chemistry tables that the passes read, unpacked from two flat arrays.
//!
//! `native.py` packs the tables in the order of `INT_TABLES` and `FLOAT_TABLES`; `Chem::unpack` reads the same order.
//! Per-material tables have 256 entries, so an index by a `u8` material needs no bounds check.

use std::sync::OnceLock;

use crate::stencil::PairTable;

pub const SOLID: u8 = 0;
pub const POWDER: u8 = 1;
pub const LIQUID: u8 = 2;
pub const GAS: u8 = 3;
/// Emit slots per material.
pub const E_MAX: usize = 3;
/// Reaction slots per ordered material pair.
pub const K_REACT: usize = 2;

type Table<T> = [T; 256];

struct Reader<'a, T> {
    data: &'a [T],
    n: usize,
}

impl<T: Copy> Reader<'_, T> {
    fn take(&mut self, len: usize) -> Vec<T> {
        let (head, rest) = self.data.split_at(len);
        self.data = rest;
        head.to_vec()
    }

    fn table<U: Copy>(&mut self, fill: U, convert: impl Fn(T) -> U) -> Table<U> {
        let mut out = [fill; 256];
        for (slot, value) in out.iter_mut().zip(self.take(self.n)) {
            *slot = convert(value);
        }
        out
    }
}

pub struct Chem {
    /// Number of materials.
    pub n: usize,
    pub state: Table<u8>,
    pub span: Table<i32>,
    pub break_into: Table<i32>,
    pub unsupported: Table<i32>,
    pub high_into: Table<i32>,
    pub low_into: Table<i32>,
    pub burn_ticks: Table<i32>,
    pub burn_into: Table<i32>,
    pub conducts: Table<bool>,
    pub charged_into: Table<i32>,
    pub max_age: Table<i32>,
    pub age_into: Table<i32>,
    pub water_source: Table<bool>,
    pub empty: Table<bool>,
    /// Reaction tables have shape `(n, n, K_REACT)`.
    pub prod_a: Vec<i32>,
    pub prod_b: Vec<i32>,
    pub charged_req: Vec<i32>,
    pub burning_req: Vec<i32>,
    /// Emit tables have shape `(n, E_MAX)`.
    pub emit_product: Vec<i32>,
    pub emit_dir: Vec<i32>,
    pub emit_need: Vec<i32>,
    pub emit_need_below: Vec<i32>,

    pub density: Table<f32>,
    pub viscosity: Table<f32>,
    pub start_temp: Table<f32>,
    pub heat_capacity: Table<f32>,
    pub transparency: Table<f32>,
    pub diffusivity: Table<f32>,
    pub temp_high: Table<f32>,
    pub temp_low: Table<f32>,
    pub flammability: Table<f32>,
    pub burn_heat: Table<f32>,
    pub odor: Table<f32>,
    pub water_capacity: Table<f32>,
    pub evap_rate: Table<f32>,
    pub spread_chance: Table<f32>,
    /// Shape `(n, n)`.
    pub moisture_pair_g: Vec<f32>,
    pub chance: Vec<f32>,
    pub temp_lo: Vec<f32>,
    pub temp_hi: Vec<f32>,
    pub emit_chance: Vec<f32>,
    pub emit_min_light: Vec<f32>,
    pub emit_need_moisture_below: Vec<f32>,
    pub emit_consume_moisture_below: Vec<f32>,
    pub emit_temp_lo: Vec<f32>,
    pub emit_temp_hi: Vec<f32>,
    pub tick_s: f32,
    pub cell_size_m: f32,
    pub heat_speedup: f32,
    pub geo_temp: f32,
    pub sky_temp: f32,
    /// Share of the temperature gap that a cell gains per neighbor and tick; the heat pass fills it once.
    pub heat_share: OnceLock<PairTable>,
    /// `moisture_pair_g` by material pair; the moisture pass fills it once.
    pub moisture_share: OnceLock<PairTable>,
}

impl Chem {
    /// Return `None` when the array lengths do not fit `n` materials.
    pub fn unpack(n: usize, ints: &[i32], floats: &[f32]) -> Option<Chem> {
        let pairs = n * n * K_REACT;
        let emits = n * E_MAX;
        if n == 0 || n > 256 || ints.len() != 14 * n + 4 * pairs + 4 * emits {
            return None;
        }
        if floats.len() != 14 * n + n * n + 3 * pairs + 6 * emits + 5 {
            return None;
        }
        let mut i = Reader { data: ints, n };
        let mut f = Reader { data: floats, n };
        let float = |value: f32| value;
        let int = |value: i32| value;
        let flag = |value: i32| value != 0;
        Some(Chem {
            n,
            state: i.table(SOLID, |value| value as u8),
            span: i.table(0, int),
            break_into: i.table(-1, int),
            unsupported: i.table(0, int),
            high_into: i.table(-1, int),
            low_into: i.table(-1, int),
            burn_ticks: i.table(0, int),
            burn_into: i.table(-1, int),
            conducts: i.table(false, flag),
            charged_into: i.table(-1, int),
            max_age: i.table(0, int),
            age_into: i.table(-1, int),
            water_source: i.table(false, flag),
            empty: i.table(false, flag),
            prod_a: i.take(pairs),
            prod_b: i.take(pairs),
            charged_req: i.take(pairs),
            burning_req: i.take(pairs),
            emit_product: i.take(emits),
            emit_dir: i.take(emits),
            emit_need: i.take(emits),
            emit_need_below: i.take(emits),
            density: f.table(0.0, float),
            viscosity: f.table(0.0, float),
            start_temp: f.table(0.0, float),
            heat_capacity: f.table(0.0, float),
            transparency: f.table(0.0, float),
            diffusivity: f.table(0.0, float),
            temp_high: f.table(0.0, float),
            temp_low: f.table(0.0, float),
            flammability: f.table(0.0, float),
            burn_heat: f.table(0.0, float),
            odor: f.table(0.0, float),
            water_capacity: f.table(0.0, float),
            evap_rate: f.table(0.0, float),
            spread_chance: f.table(0.0, float),
            moisture_pair_g: f.take(n * n),
            chance: f.take(pairs),
            temp_lo: f.take(pairs),
            temp_hi: f.take(pairs),
            emit_chance: f.take(emits),
            emit_min_light: f.take(emits),
            emit_need_moisture_below: f.take(emits),
            emit_consume_moisture_below: f.take(emits),
            emit_temp_lo: f.take(emits),
            emit_temp_hi: f.take(emits),
            tick_s: f.data[0],
            cell_size_m: f.data[1],
            heat_speedup: f.data[2],
            geo_temp: f.data[3],
            sky_temp: f.data[4],
            heat_share: OnceLock::new(),
            moisture_share: OnceLock::new(),
        })
    }
}

/// Density of a gas whose table density is `density`.
#[inline(always)]
pub fn warm_density(density: f32, temp: f32) -> f32 {
    density * (293.15 / (temp.max(-200.0) + 273.15))
}

/// Density of a cell; a gas gets lighter as it warms, with the temperature clamped to at least -200 degrees.
#[inline(always)]
pub fn effective_density(chem: &Chem, material: u8, temp: f32) -> f32 {
    let density = chem.density[material as usize];
    if chem.state[material as usize] == GAS {
        warm_density(density, temp)
    } else {
        density
    }
}
