// Resolve visibility and ray directions in the body's local coordinates.
#pragma once

#include "../observe.h"

namespace bruh::senses {

struct ReadScene {
  const sim::Environment& env;
  sim::ReadCells cells;
  sim::ReadBodies bodies;
  Perception perception;
  size_t color_offset = 0;
};

struct Point {
  int x, y, z;

  SIM_HD bool inside(const sim::Grid& grid) const {
    return x >= 0 && x < grid.nx && y >= 0 && y < grid.ny && z >= 0 && z < grid.nz;
  }
};

struct Frame {
  Point eye{};
  int fx, fz;

  SIM_HD Frame(const sim::ReadBodies& bodies, int agent) {
    const auto* pos = bodies.pos + 3ULL * agent;
    eye = {pos[0], pos[1], pos[2]};
    const int facing = bodies.facing[agent];
    fx = (facing == 0) - (facing == 2);
    fz = (facing == 1) - (facing == 3);
  }

  SIM_HD Point at(int forward, int up, int right) const {
    return {eye.x + forward * fx - right * fz, eye.y + up, eye.z + forward * fz + right * fx};
  }
};

SIM_HD inline bool occupied(const ReadScene& scene, Point target) {
  for (int i = 0; i < scene.env.agents; ++i) {
    const auto* pos = scene.bodies.pos + 3ULL * i;
    if (pos[0] == target.x && pos[1] == target.y && pos[2] == target.z && scene.bodies.alive[i]) return true;
  }
  return false;
}

SIM_HD inline bool transparent(const ReadScene& scene, int site) {
  return scene.env.chem.transparency[scene.env.chem.id(scene.cells.material[site])] > 0.25f;
}

// An edge admits either flank. At a vertex one of the six orders of stepping
// through the three faces must have two transparent intermediate cells.
SIM_HD inline bool gate_open(const ReadScene& scene, int site, int dx, int dy, int dz) {
  if (dx && dy && dz) {
    const bool x = transparent(scene, site + dx);
    const bool y = transparent(scene, site + dy);
    const bool z = transparent(scene, site + dz);
    return ((x || y) && transparent(scene, site + dx + dy)) || ((x || z) && transparent(scene, site + dx + dz)) ||
           ((y || z) && transparent(scene, site + dy + dz));
  }
  if (dx && dy) return transparent(scene, site + dx) || transparent(scene, site + dy);
  if (dx && dz) return transparent(scene, site + dx) || transparent(scene, site + dz);
  if (dy && dz) return transparent(scene, site + dy) || transparent(scene, site + dz);
  return true;
}

// All patch displacements are at most six cells. Measure segment time in
// 120ths so that (2k+1)/(2*abs(delta)) is exact for every plane crossing.
SIM_HD inline int first_crossing(int delta) {
  const int distance = delta < 0 ? -delta : delta;
  return distance ? 60 / distance : 120;
}

SIM_HD inline bool visible(const ReadScene& scene, Point eye, Point target) {
  const auto& grid = scene.env.grid;
  const int x = first_crossing(target.x - eye.x);
  const int y = first_crossing(target.y - eye.y);
  const int z = first_crossing(target.z - eye.z);
  const int sx = target.x < eye.x ? -grid.stride(0) : grid.stride(0);
  const int sy = target.y < eye.y ? -grid.nz : grid.nz;
  const int sz = target.z < eye.z ? -1 : 1;
  int tx = x, ty = y, tz = z;
  int site = grid.index(eye.x, eye.y, eye.z);
  const int end = grid.index(target.x, target.y, target.z);
  while (site != end) {
    const bool cross_x = tx <= ty && tx <= tz;
    const bool cross_y = ty <= tx && ty <= tz;
    const bool cross_z = tz <= tx && tz <= ty;
    const int dx = cross_x ? sx : 0;
    const int dy = cross_y ? sy : 0;
    const int dz = cross_z ? sz : 0;
    if (!gate_open(scene, site, dx, dy, dz)) return false;
    site += dx + dy + dz;
    if (site != end && !transparent(scene, site)) return false;
    if (cross_x) tx += 2 * x;
    if (cross_y) ty += 2 * y;
    if (cross_z) tz += 2 * z;
  }
  return true;
}

struct Ray {
  float forward, up, right;
};

// The three pitch rows are -6, 0 and 6 degrees. Each row spans the signed
// yaw angles 0, 8, 18, 32 and 50 degrees. Match the float32 directions in rays.py.
SIM_HD inline Ray direction(int tile) {
  constexpr Ray kDirections[2][5] = {{{1.f, 0.f, 0.f},
                                      {0.990268052f, 0.f, 0.139173105f},
                                      {0.95105654f, 0.f, 0.309017003f},
                                      {0.848048091f, 0.f, 0.529919267f},
                                      {0.642787635f, 0.f, 0.766044438f}},
                                     {{0.994521916f, 0.104528464f, 0.f},
                                      {0.984843254f, 0.104528464f, 0.138410702f},
                                      {0.945846558f, 0.104528464f, 0.307324171f},
                                      {0.843402386f, 0.104528464f, 0.527016282f},
                                      {0.639266372f, 0.104528464f, 0.761847973f}}};
  const int pitch = tile / 9 - 1;
  const int yaw = tile % 9 - 4;
  Ray ray = kDirections[pitch != 0][yaw < 0 ? -yaw : yaw];
  if (yaw < 0) ray.right = -ray.right;
  if (pitch < 0) ray.up = -ray.up;
  return ray;
}

// Sampling at integer distances can skip a whole voxel (diagonal_rays in senses_test.cpp).
// Each nonzero float32 direction above is larger than 1/16 in magnitude, so scaling
// by 2^27 is exact. From the center of the eye voxel the next face is cells + 1/2 away.
struct RayAxis {
  static constexpr int kScale = 1U << 27U;
  int speed;
  int cells = 0;

  SIM_HD explicit RayAxis(float component) : speed(static_cast<int>(fabsf(component) * kScale)) {}

  SIM_HD bool before(const RayAxis& other) const {
    return int64_t{2 * cells + 1} * other.speed <= int64_t{2 * other.cells + 1} * speed;
  }

  SIM_HD int64_t next_face() const { return int64_t{2 * cells + 1} * (kScale / 2); }
};

}  // namespace bruh::senses
