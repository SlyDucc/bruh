//! The handlers that XLA calls: arrays in, worlds split over threads, arrays out.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::thread::available_parallelism;

use crate::chem::Chem;
use crate::grid::{Flow, World};
use crate::sight::{sense, Optics, Rays, Scene, SightLines};
use crate::step::{run_ticks, Schedule, PASSES};
use crate::xla::{handle, Array, Call, CallFrame, Element};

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

macro_rules! take_fields {
    ($call:ident, $($name:ident: $rank:literal),*) => {{
        $(let $name = $call.output($rank)?;)*
        Fields { $($name: Field { before: $call.input($rank)?, after: $name }),* }
    }};
}

impl<'a> Fields<'a> {
    fn take(call: &mut Call<'a>) -> Result<Self, String> {
        Ok(take_fields!(
            call, material: 3, temp: 3, charge: 3, burn: 3, age: 3, light: 3, odor: 3, sound: 3, dig_progress: 3,
            moisture: 3, pressure_pa: 3, velocity_m_s: 4, displacement: 4, exchange_m_s: 3, exchange_displacement: 3
        ))
    }

    /// SAFETY: call this one time for each world.
    unsafe fn world(&self, index: usize) -> World<'a> {
        let [nx, ny, nz] = self.material.after.core();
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

/// Run physics ticks. `run_native_ticks` in `native.py` lists the arrays.
///
/// # Safety
///
/// Only XLA may call this.
#[no_mangle]
pub unsafe extern "C" fn matter_run_ticks(frame: *mut CallFrame) -> *mut c_void {
    handle(frame, |mut call| {
        let fields = Fields::take(&mut call)?;
        let (ints, floats) = (call.input::<i32>(1)?.shared()?, call.input::<f32>(1)?.shared()?);
        let (keys, starts, rate_ticks) = (call.input::<u32>(1)?, call.input::<i32>(0)?, call.input::<i32>(0)?);
        let (ticks, materials) = (call.input::<i32>(0)?.shared()?[0], call.input::<i32>(0)?.shared()?[0]);
        let (passes, rates) = (call.input::<i32>(1)?.shared()?, call.input::<i32>(1)?.shared()?);

        let chem = Chem::unpack(materials as usize, ints, floats).ok_or("the chemistry tables have a wrong size")?;
        let shape: [usize; 3] = fields.material.after.core();
        if shape.iter().any(|&size| size < 4 || size % 2 != 0) {
            return Err(format!("the grid sizes must be even and at least 4, not {shape:?}"));
        }
        if passes.len() != rates.len() || rates.iter().any(|&rate| rate < 1) {
            return Err("each pass needs a rate of at least 1".into());
        }
        if passes.iter().any(|&pass| !(0..PASSES.len() as i32).contains(&pass)) {
            return Err(format!("the pass numbers {passes:?} are not all in the pass table"));
        }
        let after = &fields.material.after;
        share_worlds(after.worlds(), |index| {
            let schedule = Schedule {
                passes,
                rates,
                start_tick: starts.world(after, index)[0],
                rate_tick: rate_ticks.world(after, index)[0],
                ticks,
            };
            let key = keys.world(after, index);
            // SAFETY: `share_worlds` gives each world one time.
            run_ticks(&mut unsafe { fields.world(index) }, &chem, [key[0], key[1]], &schedule);
        });
        Ok(())
    })
}

/// The line-of-sight tables, which are the same for every call.
static LINES: OnceLock<SightLines> = OnceLock::new();

/// Fill the view of every body. `native_sight` in `agents/native_sight.py` lists the arrays.
///
/// # Safety
///
/// Only XLA may call this.
#[no_mangle]
pub unsafe extern "C" fn matter_sense(frame: *mut CallFrame) -> *mut c_void {
    handle(frame, |mut call| {
        let (spatial, aim) = (call.output::<f32>(3)?, call.output::<f32>(2)?);
        let material = call.input::<u8>(3)?;
        let [temp, light, odor, sound] =
            [call.input::<u16>(3)?, call.input::<u16>(3)?, call.input::<u16>(3)?, call.input::<u16>(3)?];
        let (moisture, features) = (call.input::<u8>(3)?, call.input::<f32>(2)?);
        let (position, facing, alive) = (call.input::<i32>(2)?, call.input::<i32>(1)?, call.input::<u8>(1)?);
        let (transparent, empty) = (call.input::<u8>(1)?.shared()?, call.input::<u8>(1)?.shared()?);
        let (temp_table, tanh_table) = (call.input::<f32>(1)?.shared()?, call.input::<f32>(1)?.shared()?);
        let (interior, edges, vertices) = (call.input::<i32>(1)?, call.input::<i32>(1)?, call.input::<i32>(1)?);
        let (interior, edges, vertices) = (interior.shared()?, edges.shared()?, vertices.shared()?);
        let (offsets, proximity) = (call.input::<i32>(4)?.shared()?, call.input::<f32>(1)?.shared()?);
        let optics = Optics {
            lines: LINES.get_or_init(|| SightLines::new(interior, edges, vertices)),
            rays: (!proximity.is_empty()).then_some(Rays { offsets, proximity }),
            transparent,
            empty,
            temp: temp_table,
            tanh: tanh_table,
        };
        share_worlds(spatial.worlds(), |index| {
            let scene = Scene {
                shape: material.core(),
                material: material.world(&spatial, index),
                temp: temp.world(&spatial, index),
                light: light.world(&spatial, index),
                odor: odor.world(&spatial, index),
                sound: sound.world(&spatial, index),
                moisture: Some(moisture.world(&spatial, index)).filter(|world| !world.is_empty()),
                features: features.world(&spatial, index),
                position: position.world(&spatial, index),
                facing: facing.world(&spatial, index),
                alive: alive.world(&spatial, index),
            };
            // SAFETY: `share_worlds` gives each world one time.
            unsafe { sense(&scene, &optics, spatial.world_mut(index), aim.world_mut(index)) };
        });
        Ok(())
    })
}

/// Call `work` one time for each world, on all CPU cores that this process may use.
fn share_worlds(worlds: usize, work: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    let take = || loop {
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= worlds {
            return;
        }
        work(index);
    };
    let threads = available_parallelism().map_or(1, |count| count.get());
    std::thread::scope(|scope| {
        for _ in 1..threads.min(worlds) {
            scope.spawn(take);
        }
        take();
    });
}
