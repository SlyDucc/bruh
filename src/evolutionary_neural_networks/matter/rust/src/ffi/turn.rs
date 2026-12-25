use std::ffi::c_void;

use super::{take_chem, take_fields, Field, Fields, Plan};
use crate::agents::body::{Bodies, BodyConfig, Matter, Traits};
use crate::pool::share_worlds;
use crate::turn::{take_turn, Report, Rules};
use crate::xla::{handle, Call, CallFrame};

/// Every body field, in the order of `BODY_FIELDS` in `world/native_step.py`.
struct BodyFields<'a> {
    position: Field<'a, i32>,
    facing: Field<'a, i32>,
    energy: Field<'a, f32>,
    health: Field<'a, f32>,
    body_temp: Field<'a, f32>,
    grounded: Field<'a, u8>,
    inv_mat: Field<'a, u8>,
    inv_temp: Field<'a, u16>,
    inv_age: Field<'a, u8>,
    inv_burn: Field<'a, u8>,
    inv_has: Field<'a, u8>,
    alive: Field<'a, u8>,
    signal: Field<'a, f32>,
    oxygen: Field<'a, f32>,
    inv_moisture: Field<'a, u8>,
}

impl<'a> BodyFields<'a> {
    fn take(call: &mut Call<'a>) -> Result<Self, String> {
        Ok(take_fields!(
            BodyFields, call, position: 2, facing: 1, energy: 1, health: 1, body_temp: 1, grounded: 1, inv_mat: 2,
            inv_temp: 2, inv_age: 2, inv_burn: 2, inv_has: 2, alive: 1, signal: 2, oxygen: 1, inv_moisture: 2
        ))
    }

    /// SAFETY: call this one time for each world.
    unsafe fn world(&self, index: usize) -> Bodies<'a> {
        let [_, slots] = self.inv_mat.after.core();
        let [_, voices] = self.signal.after.core();
        Bodies {
            slots,
            voices,
            position: self.position.load(index),
            facing: self.facing.load(index),
            energy: self.energy.load(index),
            health: self.health.load(index),
            body_temp: self.body_temp.load(index),
            grounded: self.grounded.load(index),
            inv_mat: self.inv_mat.load(index),
            inv_temp: self.inv_temp.load(index),
            inv_age: self.inv_age.load(index),
            inv_burn: self.inv_burn.load(index),
            inv_has: self.inv_has.load(index),
            alive: self.alive.load(index),
            signal: self.signal.load(index),
            oxygen: self.oxygen.load(index),
            inv_moisture: self.inv_moisture.load_optional(index),
        }
    }
}

/// Act, run the physics and settle. `native_step` in `world/native_step.py` lists the arrays.
///
/// # Safety
///
/// Only XLA may call this.
#[no_mangle]
pub unsafe extern "C" fn matter_take_turn(frame: *mut CallFrame) -> *mut c_void {
    handle(frame, |mut call| {
        let fields = Fields::take(&mut call)?;
        fields.check_grid()?;
        let bodies = BodyFields::take(&mut call)?;
        let next_keys = call.output::<u32>(1)?;
        let (reward, food, health) = (call.output::<f32>(1)?, call.output::<f32>(1)?, call.output::<f32>(1)?);
        let events = call.output::<i32>(2)?;

        let chem = take_chem(&mut call)?;
        let plan = Plan::take(&mut call)?;
        let (keys, logits) = (call.input::<u32>(1)?, call.input::<f32>(2)?);
        let config = BodyConfig::read(call.input::<f32>(1)?.shared()?)?;
        let traits = Traits::read(chem.n, call.input::<f32>(1)?.shared()?)?;
        let (energy, toxicity) = (call.input::<f32>(1)?, call.input::<f32>(1)?);
        let batch = fields.batch();
        share_worlds(batch.worlds(), |index| {
            let matter = Matter {
                chem: &chem,
                traits: &traits,
                energy: energy.world(batch, index),
                toxicity: toxicity.world(batch, index),
            };
            let key = keys.world(batch, index);
            // SAFETY: `share_worlds` gives each world one time.
            let (mut world, mut bodies, next_key, report) = unsafe {
                let report = Report {
                    reward: reward.world_mut(index),
                    food: food.world_mut(index),
                    health: health.world_mut(index),
                    events: events.world_mut(index),
                };
                (fields.world(index), bodies.world(index), next_keys.world_mut(index), report)
            };
            let rules = Rules { matter, config: &config, schedule: plan.schedule(&fields, index) };
            let next = take_turn(&mut world, &mut bodies, &rules, logits.world(batch, index), [key[0], key[1]], report);
            next_key.copy_from_slice(&next);
        });
        Ok(())
    })
}
