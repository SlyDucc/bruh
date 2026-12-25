//! The C interface: raw array pointers in, worlds split over threads.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice::{from_raw_parts, from_raw_parts_mut};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::chem::Chem;
use crate::grid::{Flow, World};
use crate::step::{run_ticks, Schedule, PASSES};

const BAD_INPUT: i32 = 1;
const PANICKED: i32 = 2;

/// Pointers to C-ordered arrays with the world as the first axis. The field order is the one in `native.py`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Batch {
    pub worlds: usize,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub material: *mut u8,
    pub temp: *mut u16,
    pub charge: *mut i8,
    pub burn: *mut u8,
    pub age: *mut u8,
    pub light: *mut u16,
    pub odor: *mut u16,
    pub sound: *mut u16,
    /// Null when the world has no such field.
    pub dig_progress: *mut u8,
    /// Null when the world has no such field.
    pub moisture: *mut u8,
    /// The five flow arrays are null together when the block solver moves the fluids.
    pub pressure_pa: *mut f32,
    pub velocity_m_s: *mut f32,
    pub displacement: *mut f32,
    pub exchange_m_s: *mut f32,
    pub exchange_displacement: *mut f32,
    /// Two words per world.
    pub keys: *const u32,
    /// One value per world.
    pub start_ticks: *const i32,
    /// One value per world.
    pub rate_ticks: *const i32,
    pub ticks: i32,
    pub passes: *const i32,
    pub rates: *const i32,
    pub pass_count: usize,
    pub materials: usize,
    pub ints: *const i32,
    pub int_count: usize,
    pub floats: *const f32,
    pub float_count: usize,
    pub threads: usize,
}

// SAFETY: each thread takes different worlds, so no two threads touch the same array elements.
unsafe impl Sync for Batch {}

impl Batch {
    fn valid(&self, passes: &[i32], rates: &[i32]) -> bool {
        let even = [self.nx, self.ny, self.nz].iter().all(|&size| size >= 4 && size % 2 == 0);
        even && rates.iter().all(|&rate| rate >= 1)
            && passes.iter().all(|&pass| (0..PASSES.len() as i32).contains(&pass))
    }

    /// SAFETY: the arrays must hold `worlds` worlds, and no other `World` for `index` may be alive.
    unsafe fn world(&self, index: usize) -> World<'_> {
        unsafe fn part<'a, T>(start: *mut T, index: usize, len: usize) -> &'a mut [T] {
            from_raw_parts_mut(start.add(index * len), len)
        }
        let cells = self.nx * self.ny * self.nz;
        let optional = |start: *mut u8| (!start.is_null()).then(|| part(start, index, cells));
        World {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            material: part(self.material, index, cells),
            temp: part(self.temp, index, cells),
            charge: part(self.charge, index, cells),
            burn: part(self.burn, index, cells),
            age: part(self.age, index, cells),
            light: part(self.light, index, cells),
            odor: part(self.odor, index, cells / 8),
            sound: part(self.sound, index, cells / 8),
            dig_progress: optional(self.dig_progress),
            moisture: optional(self.moisture),
            flow: (!self.pressure_pa.is_null()).then(|| {
                let faces = self.nx * (self.ny - 1) * self.nz;
                Flow {
                    pressure_pa: part(self.pressure_pa, index, cells),
                    velocity_m_s: part(self.velocity_m_s, index, 3 * cells),
                    displacement: part(self.displacement, index, 3 * cells),
                    exchange_m_s: part(self.exchange_m_s, index, faces),
                    exchange_displacement: part(self.exchange_displacement, index, faces),
                }
            }),
        }
    }
}

/// Run the ticks of every world in place. Return 0, or a nonzero code when the input is bad or a pass panicked.
///
/// # Safety
///
/// Every pointer must reach an array of the size that `Batch` documents, and nothing else may use the arrays
/// during the call.
#[no_mangle]
pub unsafe extern "C" fn matter_run_ticks(batch: *const Batch) -> i32 {
    let batch = &*batch;
    let passes = from_raw_parts(batch.passes, batch.pass_count);
    let rates = from_raw_parts(batch.rates, batch.pass_count);
    let ints = from_raw_parts(batch.ints, batch.int_count);
    let floats = from_raw_parts(batch.floats, batch.float_count);
    let Some(chem) = Chem::unpack(batch.materials, ints, floats) else { return BAD_INPUT };
    if !batch.valid(passes, rates) {
        return BAD_INPUT;
    }
    let next = AtomicUsize::new(0);
    let work = || loop {
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= batch.worlds {
            return;
        }
        let key = [*batch.keys.add(2 * index), *batch.keys.add(2 * index + 1)];
        let schedule = Schedule {
            passes,
            rates,
            start_tick: *batch.start_ticks.add(index),
            rate_tick: *batch.rate_ticks.add(index),
            ticks: batch.ticks,
        };
        run_ticks(&mut batch.world(index), &chem, key, &schedule);
    };
    let threads = batch.threads.clamp(1, batch.worlds.max(1));
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        std::thread::scope(|scope| {
            for _ in 1..threads {
                scope.spawn(work);
            }
            work();
        })
    }));
    if outcome.is_ok() {
        0
    } else {
        PANICKED
    }
}
