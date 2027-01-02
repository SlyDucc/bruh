// WebGL2 program and buffer setup for view3d: shader compile and link,
// static mesh buffers, and the dynamic instanced buffers. Pure GL calls
// through the passed context; imported by view3d.js.
import { decodeBase64Bytes } from "../decode.js";

export function uploadFaces(gl, texture, palette) {
  const atlas = palette && palette.textures;
  const side = atlas?.side ?? 1;
  const data = atlas ? decodeBase64Bytes(atlas.data) : new Uint8Array([255]);
  const layers = atlas ? palette.names.length : 1;
  const target = gl.TEXTURE_2D_ARRAY;
  gl.bindTexture(target, texture);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage3D(target, 0, gl.R8, side, side, layers, 0, gl.RED, gl.UNSIGNED_BYTE, data);
  gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.NEAREST_MIPMAP_LINEAR);
  gl.generateMipmap(target);
}

export function createProgram(gl, vertSrc, fragSrc) {
  function compile(type, src) {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, src); gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) { gl.deleteShader(shader); return null; }
    return shader;
  }
  const vs = compile(gl.VERTEX_SHADER, vertSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fragSrc);
  let prog = null;
  if (vs && fs) {
    prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      prog = null;
    }
  }
  if (vs) gl.deleteShader(vs);
  if (fs) gl.deleteShader(fs);
  return prog;
}

function makeStaticBuffer(gl, data) {
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  return buf;
}

export function makeMesh(gl, positions, normals) {
  return { buffers: [makeStaticBuffer(gl, positions), makeStaticBuffer(gl, normals)], vertices: positions.length / 3 };
}

export function createDynamicBuffers(gl, cube, capsule, bindInstances) {
  const dyn = {};
  for (const name of ["opaque", "translucent", "mOpaque", "mTrans", "ghost", "bodies"]) {
    const mesh = name === "bodies" ? capsule : cube;
    const buf = gl.createBuffer(), vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    for (let loc = 0; loc < 2; loc++) {
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffers[loc]);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    }
    bindInstances(buf);
    dyn[name] = { buf, vao, vertices: mesh.vertices };
  }
  gl.bindVertexArray(null);
  return dyn;
}
