//! What each body sees, hears and smells around it, as `agents/senses.py` and `agents/rays.py`.
//!
//! The patch has 9 cells on each axis of the facing frame (forward, up, right), and the body is at `EYE`.

use crate::bf16::to_f32;

pub const SIDE: usize = 9;
pub const PATCH: usize = SIDE * SIDE * SIDE;
pub const CHANNELS: usize = 10;
pub const RAYS: usize = 27;
const EYE: [usize; 3] = [2, 4, 4];
const FORWARD: [[i32; 2]; 4] = [[1, 0], [0, 1], [-1, 0], [0, -1]];
const RIGHT: [[i32; 2]; 4] = [[0, 1], [-1, 0], [0, -1], [1, 0]];
/// Material features in a table row: color, state, log density.
pub const FEATURES: usize = 5;
const TEMP: usize = 5;
const LIGHT: usize = 6;
const ODOR: usize = 7;
const SOUND: usize = 8;
const PRESENT: usize = 9;

/// Entries per patch cell in the line-of-sight tables of `agents/los.py`. Unused entries name the eye.
pub const INTERIOR: usize = 12;
pub const EDGES: usize = 4 * 2;
pub const VERTICES: usize = 4 * 6 * 2;

/// The cells that must be see-through for each patch cell, without the unused entries.
pub struct SightLines(Vec<Line>);

#[derive(Default)]
struct Line {
    interior: Vec<u16>,
    /// One of the two cells must be see-through.
    edges: Vec<[u16; 2]>,
    /// One of the six two-cell paths must be see-through.
    vertices: Vec<[[u16; 2]; 6]>,
}

impl SightLines {
    pub fn new(interior: &[i32], edges: &[i32], vertices: &[i32]) -> Self {
        let eye = flat(EYE) as i32;
        let line = |cell: usize| {
            let part = |table: &[i32], width: usize| table[cell * width..(cell + 1) * width].to_vec();
            let gates = part(vertices, VERTICES);
            Line {
                interior: part(interior, INTERIOR).iter().filter(|&&c| c != eye).map(|&c| c as u16).collect(),
                edges: (part(edges, EDGES).as_chunks::<2>().0.iter())
                    .filter(|gate| !gate.contains(&eye))
                    .map(|gate| gate.map(|c| c as u16))
                    .collect(),
                vertices: (gates.as_chunks::<2>().0.as_chunks::<6>().0.iter())
                    .filter(|gate| !gate.iter().any(|path| path.iter().all(|&c| c == eye)))
                    .map(|gate| gate.map(|path| path.map(|c| c as u16)))
                    .collect(),
            }
        };
        Self((0..PATCH).map(line).collect())
    }

    fn sees(&self, cell: usize, clear: &[bool; PATCH]) -> bool {
        let open = |&cell: &u16| clear[cell as usize];
        let line = &self.0[cell];
        line.interior.iter().all(open)
            && line.edges.iter().all(|gate| gate.iter().any(open))
            && line.vertices.iter().all(|gate| gate.iter().any(|path| path.iter().all(open)))
    }
}

/// The ray steps of `agents/rays.py`: offsets with shape `(4, RAYS, range, 3)` and one proximity for each step.
pub struct Rays<'a> {
    pub offsets: &'a [i32],
    pub proximity: &'a [f32],
}

/// Values that all worlds share. The tanh tables have one entry for each bfloat16 bit pattern.
pub struct Optics<'a> {
    pub lines: &'a SightLines,
    pub rays: Option<Rays<'a>>,
    pub transparent: &'a [u8],
    pub empty: &'a [u8],
    pub temp: &'a [f32],
    pub tanh: &'a [f32],
}

/// One world's cells and bodies, read only. Field layouts are those of `grid::World`.
pub struct Scene<'a> {
    pub shape: [usize; 3],
    pub material: &'a [u8],
    pub temp: &'a [u16],
    pub light: &'a [u16],
    pub odor: &'a [u16],
    pub sound: &'a [u16],
    pub moisture: Option<&'a [u8]>,
    /// Shape `(materials, FEATURES)`.
    pub features: &'a [f32],
    /// Shape `(bodies, 3)`.
    pub position: &'a [i32],
    pub facing: &'a [i32],
    pub alive: &'a [u8],
}

fn flat([forward, up, right]: [usize; 3]) -> usize {
    (forward * SIDE + up) * SIDE + right
}

impl Scene<'_> {
    fn index(&self, [x, y, z]: [i32; 3]) -> Option<usize> {
        let [nx, ny, nz] = self.shape;
        let inside = (0..nx as i32).contains(&x) && (0..ny as i32).contains(&y) && (0..nz as i32).contains(&z);
        inside.then(|| (x as usize * ny + y as usize) * nz + z as usize)
    }

    fn body(&self, index: usize) -> [i32; 3] {
        [0, 1, 2].map(|axis| self.position[3 * index + axis])
    }

    fn occupied(&self, place: [i32; 3]) -> bool {
        (0..self.alive.len()).any(|index| self.alive[index] != 0 && self.body(index) == place)
    }

    /// Write the channels that a patch cell and a ray hit share: material, temperature and light.
    #[inline]
    fn look(&self, optics: &Optics, cell: usize, out: &mut [f32; CHANNELS]) {
        let row = self.material[cell] as usize * FEATURES;
        out[..FEATURES].copy_from_slice(&self.features[row..row + FEATURES]);
        if let Some(moisture) = self.moisture {
            let shade = 1.0 - 0.35 * (moisture[cell] as f32 * (1.0 / 255.0));
            out[..3].iter_mut().for_each(|color| *color *= shade);
        }
        out[TEMP] = optics.temp[self.temp[cell] as usize];
        out[LIGHT] = to_f32(self.light[cell]);
    }
}

/// The patch of one body, before masks.
struct Patch {
    values: [[f32; CHANNELS]; PATCH],
    inside: [bool; PATCH],
    clear: [bool; PATCH],
}

impl Patch {
    fn read(scene: &Scene, optics: &Optics, body: usize) -> Self {
        let [x, y, z] = scene.body(body);
        let facing = scene.facing[body] as usize;
        let ([fx, fz], [rx, rz]) = (FORWARD[facing], RIGHT[facing]);
        let outside = optics.transparent[0] != 0;
        let mut patch = Self { values: [[0.0; CHANNELS]; PATCH], inside: [false; PATCH], clear: [outside; PATCH] };
        let [_, ny, nz] = scene.shape;
        for f in 0..SIDE {
            for u in 0..SIDE {
                for r in 0..SIDE {
                    let [df, du, dr] = [f as i32 - 2, u as i32 - 4, r as i32 - 4];
                    let place = [x + df * fx + dr * rx, y + du, z + df * fz + dr * rz];
                    let Some(cell) = scene.index(place) else { continue };
                    let at = flat([f, u, r]);
                    patch.inside[at] = true;
                    patch.clear[at] = optics.transparent[scene.material[cell] as usize] != 0;
                    let [cx, cy, cz] = place.map(|p| p as usize / 2);
                    let coarse = (cx * (ny / 2) + cy) * (nz / 2) + cz;
                    let out = &mut patch.values[at];
                    scene.look(optics, cell, out);
                    out[ODOR] = optics.tanh[scene.odor[coarse] as usize];
                    out[SOUND] = optics.tanh[scene.sound[coarse] as usize];
                }
            }
        }
        for other in (0..scene.alive.len()).filter(|&other| scene.alive[other] != 0) {
            let [ox, oy, oz] = scene.body(other);
            let (dx, dz) = (ox - x, oz - z);
            let at = [dx * fx + dz * fz + 2, oy - y + 4, dx * rx + dz * rz + 4];
            if at.iter().all(|axis| (0..SIDE as i32).contains(axis)) {
                patch.values[flat(at.map(|axis| axis as usize))][PRESENT] = 1.0;
            }
        }
        patch.values[flat(EYE)][PRESENT] = 0.0;
        patch.clear[flat(EYE)] = true;
        patch
    }

    /// Return the channel masks of one cell: odor and sound always, temperature and presence by touch, all by sight.
    fn mask(&self, lines: &SightLines, [f, u, r]: [usize; 3]) -> [bool; CHANNELS] {
        let sees = f >= EYE[0] && lines.sees(flat([f, u, r]), &self.clear);
        let touches = f.abs_diff(EYE[0]) + u.abs_diff(EYE[1]) + r.abs_diff(EYE[2]) <= 1;
        std::array::from_fn(|channel| match channel {
            ODOR | SOUND => true,
            TEMP | PRESENT => sees || touches,
            _ => sees,
        })
    }
}

/// Write the 27 near cells at full detail, then the 27 means over 3x3x3 blocks, and the aimed cell.
fn sense_patch(scene: &Scene, optics: &Optics, body: usize, out: &mut [f32], aim: &mut [f32]) {
    let patch = Patch::read(scene, optics, body);
    let mut sums = [[0.0f32; CHANNELS]; RAYS];
    let mut counts = [[0.0f32; CHANNELS]; RAYS];
    let (near, far) = out.split_at_mut(RAYS * CHANNELS);
    near.fill(0.0);
    for f in 0..SIDE {
        for u in 0..SIDE {
            for r in 0..SIDE {
                let at = flat([f, u, r]);
                if !patch.inside[at] {
                    continue;
                }
                let mask = patch.mask(optics.lines, [f, u, r]);
                let block = (f / 3 * 3 + u / 3) * 3 + r / 3;
                let seen: [f32; CHANNELS] =
                    std::array::from_fn(|channel| if mask[channel] { patch.values[at][channel] } else { 0.0 });
                for channel in 0..CHANNELS {
                    sums[block][channel] += seen[channel];
                    counts[block][channel] += mask[channel] as u8 as f32;
                }
                if (1..4).contains(&f) && (3..6).contains(&u) && (3..6).contains(&r) {
                    let slot = ((f - 1) * 3 + u - 3) * 3 + r - 3;
                    near[slot * CHANNELS..(slot + 1) * CHANNELS].copy_from_slice(&seen);
                }
            }
        }
    }
    for ((out, sum), count) in far.iter_mut().zip(sums.as_flattened()).zip(counts.as_flattened()) {
        *out = sum / count.max(1.0);
    }
    aim.copy_from_slice(&patch.values[flat([EYE[0] + 1, EYE[1], EYE[2]])]);
}

/// Write the first hit of each ray, or zeros.
fn cast_rays(scene: &Scene, optics: &Optics, rays: &Rays, body: usize, out: &mut [f32]) {
    let start = scene.body(body);
    let range = rays.proximity.len();
    let facing = scene.facing[body] as usize;
    let table = &rays.offsets[facing * RAYS * range * 3..(facing + 1) * RAYS * range * 3];
    for (ray, out) in table.chunks_exact(range * 3).zip(out.as_chunks_mut::<CHANNELS>().0) {
        *out = [0.0; CHANNELS];
        for (offset, &proximity) in ray.as_chunks::<3>().0.iter().zip(rays.proximity) {
            let place = std::array::from_fn(|axis| start[axis] + offset[axis]);
            let Some(cell) = scene.index(place) else { continue };
            let present = place != start && scene.occupied(place);
            if present || optics.empty[scene.material[cell] as usize] == 0 {
                scene.look(optics, cell, out);
                out[ODOR] = proximity;
                out[PRESENT] = present as u8 as f32;
                break;
            }
        }
    }
}

/// Fill `spatial` `(bodies, 54, CHANNELS)` and `aim` `(bodies, CHANNELS)`; a dead body reads zeros.
pub fn sense(scene: &Scene, optics: &Optics, spatial: &mut [f32], aim: &mut [f32]) {
    let views = spatial.as_chunks_mut::<{ 2 * RAYS * CHANNELS }>().0;
    let bodies = views.iter_mut().zip(aim.as_chunks_mut::<CHANNELS>().0);
    for (body, (spatial, aim)) in bodies.enumerate() {
        if scene.alive[body] == 0 {
            spatial.fill(0.0);
            aim.fill(0.0);
            continue;
        }
        sense_patch(scene, optics, body, spatial, aim);
        if let Some(rays) = &optics.rays {
            cast_rays(scene, optics, rays, body, &mut spatial[RAYS * CHANNELS..]);
        }
    }
}
