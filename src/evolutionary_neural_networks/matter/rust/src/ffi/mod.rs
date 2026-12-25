//! The handlers that XLA calls: arrays in, worlds split over threads, arrays out.

mod sense;
mod ticks;
mod turn;

use std::sync::{Arc, Mutex, PoisonError};

use crate::chem::Chem;
use crate::grid::{Flow, World};
use crate::step::{Schedule, PASSES};
use crate::xla::{Array, Call, Element};

/// One cell field: the array to read and the array to write.
struct Field<'a, T> {
    before: Array<'a, T>,
    after: Array<'a, T>,
}

impl<'a, T: Element> Field<'a, T> {
    /// Copy world `index` to the output and return it.
    ///
    /// SAFETY: call this one time for each world.
    unsafe fn load(&self, index: usize) -> &'a mut [T] {
        let world = self.after.world_mut(index);
        world.copy_from_slice(self.before.world(&self.after, index));
        world
    }

    /// `load` for a field that the world may not have. Python passes such a field with zero cells.
    unsafe fn load_optional(&self, index: usize) -> Option<&'a mut [T]> {
        Some(self.load(index)).filter(|world| !world.is_empty())
    }
}

/// Every cell field, in the order of `CELL_FIELDS` and `FLOW_FIELDS` in `native.py`.
struct Fields<'a> {
    material: Field<'a, u8>,
    temp: Field<'a, u16>,
    charge: Field<'a, i8>,
    burn: Field<'a, u8>,
    age: Field<'a, u8>,
    light: Field<'a, u16>,
    odor: Field<'a, u16>,
    sound: Field<'a, u16>,
    dig_progress: Field<'a, u8>,
    moisture: Field<'a, u8>,
    pressure_pa: Field<'a, f32>,
    velocity_m_s: Field<'a, f32>,
    displacement: Field<'a, f32>,
    exchange_m_s: Field<'a, f32>,
    exchange_displacement: Field<'a, f32>,
}

/// Take the outputs and the inputs of every field of a struct.
macro_rules! take_fields {
    ($fields:ident, $call:ident, $($name:ident: $rank:literal),* $(,)?) => {{
        $(let $name = $call.output($rank)?;)*
        $fields { $($name: Field { before: $call.input($rank)?, after: $name }),* }
    }};
}

use take_fields;

impl<'a> Fields<'a> {
    fn take(call: &mut Call<'a>) -> Result<Self, String> {
        Ok(take_fields!(
            Fields, call, material: 3, temp: 3, charge: 3, burn: 3, age: 3, light: 3, odor: 3, sound: 3, dig_progress: 3,
            moisture: 3, pressure_pa: 3, velocity_m_s: 4, displacement: 4, exchange_m_s: 3, exchange_displacement: 3
        ))
    }

    /// The output that holds the batch shape of the call.
    fn batch(&self) -> &Array<'a, u8> {
        &self.material.after
    }

    fn check_grid(&self) -> Result<(), String> {
        let shape: [usize; 3] = self.batch().core();
        if shape.iter().any(|&size| size < 4 || size % 2 != 0) {
            return Err(format!("the grid sizes must be even and at least 4, not {shape:?}"));
        }
        Ok(())
    }

    /// SAFETY: call this one time for each world.
    unsafe fn world(&self, index: usize) -> World<'a> {
        let [nx, ny, nz] = self.batch().core();
        World {
            nx,
            ny,
            nz,
            material: self.material.load(index),
            temp: self.temp.load(index),
            charge: self.charge.load(index),
            burn: self.burn.load(index),
            age: self.age.load(index),
            light: self.light.load(index),
            odor: self.odor.load(index),
            sound: self.sound.load(index),
            dig_progress: self.dig_progress.load_optional(index),
            moisture: self.moisture.load_optional(index),
            flow: self.pressure_pa.load_optional(index).map(|pressure_pa| Flow {
                pressure_pa,
                velocity_m_s: self.velocity_m_s.load(index),
                displacement: self.displacement.load(index),
                exchange_m_s: self.exchange_m_s.load(index),
                exchange_displacement: self.exchange_displacement.load(index),
            }),
        }
    }
}

/// The tables of the last call, and the arrays they came from.
struct Unpacked {
    n: usize,
    ints: Vec<i32>,
    /// Bits, so that a NaN equals itself.
    floats: Vec<u32>,
    chem: Arc<Chem>,
}

/// Unpack the chemistry, or return the tables of the last call when the arrays are the same. Unpacking and the pair
/// tables take longer than some passes.
fn unpack_cached(n: usize, ints: &[i32], floats: &[f32]) -> Result<Arc<Chem>, String> {
    static LAST: Mutex<Option<Unpacked>> = Mutex::new(None);
    let same = |last: &Unpacked| {
        last.n == n && last.ints == ints && last.floats.iter().copied().eq(floats.iter().map(|value| value.to_bits()))
    };
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(last) = last.as_ref().filter(|last| same(last)) {
        return Ok(last.chem.clone());
    }
    let chem = Arc::new(Chem::unpack(n, ints, floats).ok_or("the chemistry tables have a wrong size")?);
    let floats = floats.iter().map(|value| value.to_bits()).collect();
    *last = Some(Unpacked { n, ints: ints.to_vec(), floats, chem: chem.clone() });
    Ok(chem)
}

/// The passes, their rates and the number of ticks, the same for every world, and the tick counters of each world.
struct Plan<'a> {
    passes: &'a [i32],
    rates: &'a [i32],
    ticks: i32,
    starts: Array<'a, i32>,
    rate_ticks: Array<'a, i32>,
}

impl<'a> Plan<'a> {
    fn take(call: &mut Call<'a>) -> Result<Self, String> {
        let (starts, rate_ticks) = (call.input(0)?, call.input(0)?);
        let ticks = call.input::<i32>(0)?.shared()?[0];
        let (passes, rates) = (call.input::<i32>(1)?.shared()?, call.input::<i32>(1)?.shared()?);
        if passes.len() != rates.len() || rates.iter().any(|&rate| rate < 1) {
            return Err("each pass needs a rate of at least 1".into());
        }
        if passes.iter().any(|&pass| !(0..PASSES.len() as i32).contains(&pass)) {
            return Err(format!("the pass numbers {passes:?} are not all in the pass table"));
        }
        Ok(Self { passes, rates, ticks, starts, rate_ticks })
    }

    fn schedule(&self, fields: &Fields, index: usize) -> Schedule<'a> {
        Schedule {
            passes: self.passes,
            rates: self.rates,
            start_tick: self.starts.world(fields.batch(), index)[0],
            rate_tick: self.rate_ticks.world(fields.batch(), index)[0],
            ticks: self.ticks,
        }
    }
}

/// Take the chemistry tables of `native.chem_inputs`.
fn take_chem(call: &mut Call) -> Result<Arc<Chem>, String> {
    let (ints, floats) = (call.input::<i32>(1)?.shared()?, call.input::<f32>(1)?.shared()?);
    let materials = call.input::<i32>(0)?.shared()?[0];
    unpack_cached(materials as usize, ints, floats)
}
