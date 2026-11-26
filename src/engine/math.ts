import type { Mat3, Vec2, Vec3 } from '../types/index.ts';

export const GRAVITY_STD_MPS2 = 9.80665;

export function wrapAngle(rad: number): number {
  let a = rad % (2.0 * Math.PI);
  if (a <= -Math.PI) a += 2.0 * Math.PI;
  if (a > Math.PI) a -= 2.0 * Math.PI;
  return a;
}

export function clamp(val: number, min: number, max: number): number {
  return val < min ? min : val > max ? max : val;
}

export function dot3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function norm3(v: Vec3): number {
  return Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

export function normalize3(v: Vec3): Vec3 {
  const n = norm3(v);
  if (n < 1e-12) return { x: 0, y: 0, z: 1 };
  return { x: v.x / n, y: v.y / n, z: v.z / n };
}

export function mulMat3Vec3(m: Mat3, v: Vec3): Vec3 {
  return {
    x: m[0] * v.x + m[1] * v.y + m[2] * v.z,
    y: m[3] * v.x + m[4] * v.y + m[5] * v.z,
    z: m[6] * v.x + m[7] * v.y + m[8] * v.z,
  };
}

/**
 * Computes the exact minimum-angle Rodrigues rotation matrix R_LS in SO(3)
 * mapping unit vector `upInSensor` -> [0, 0, 1]^T.
 */
export function buildLevelingRotation(upInSensor: Vec3): Mat3 {
  const u = normalize3(upInSensor);
  const ux = u.x;
  const uy = u.y;
  const uz = u.z;
  const s = Math.hypot(ux, uy);

  if (s < 1e-8) {
    if (uz >= 0) {
      return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    }
    // 180-deg flip about X axis (det = +1)
    return [1, 0, 0, 0, -1, 0, 0, 0, -1];
  }

  // Axis k = (u x e_z) / s = [uy/s, -ux/s, 0]
  const kx = uy / s;
  const ky = -ux / s;
  const oneMinusC = 1.0 - uz;

  return [
    1.0 - oneMinusC * ky * ky,
    oneMinusC * kx * ky,
    s * ky,
    oneMinusC * kx * ky,
    1.0 - oneMinusC * kx * kx,
    -s * kx,
    -s * ky,
    s * kx,
    uz,
  ];
}

/**
 * Rotates a 2D vector [x, y] by angle `alphaRad`:
 *   [x'; y'] = [cos(a) -sin(a); sin(a) cos(a)] * [x; y]
 */
export function rotate2D(x: number, y: number, alphaRad: number): Vec2 {
  const c = Math.cos(alphaRad);
  const s = Math.sin(alphaRad);
  return {
    x: c * x - s * y,
    y: s * x + c * y,
  };
}
