// Argoverse 2 stores LiDAR x, y and z as IEEE 754 binary16. Arrow JS exposes the raw 16-bit words,
// so sweeps are widened through a table: one lookup per coordinate, no per-value branching.

let halfToFloat: Float32Array | undefined;

function getHalfToFloatTable(): Float32Array {
  if (halfToFloat) return halfToFloat;
  const table = new Float32Array(65536);
  for (let word = 0; word < 65536; word++) {
    const sign = word & 0x8000 ? -1 : 1;
    const exponent = (word >> 10) & 0x1f;
    const fraction = word & 0x3ff;
    if (exponent === 0) table[word] = sign * 2 ** -14 * (fraction / 1024);
    else if (exponent === 31) table[word] = fraction ? Number.NaN : sign * Infinity;
    else table[word] = sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
  }
  halfToFloat = table;
  return table;
}

/** Writes `source.length` widened values into `target`, `stride` apart, starting at `offset`. */
export function widenHalfFloats(
  source: Uint16Array,
  target: Float32Array,
  offset: number,
  stride: number
): void {
  const table = getHalfToFloatTable();
  for (let index = 0; index < source.length; index++) {
    target[offset + index * stride] = table[source[index]];
  }
}
