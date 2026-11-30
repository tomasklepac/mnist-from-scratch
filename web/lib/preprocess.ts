/**
 * Turn a drawing into a 28x28 input that looks like an MNIST digit.
 *
 * MNIST digits were size-normalised to fit a 20x20 box (keeping the aspect
 * ratio) and then centred in a 28x28 image by their centre of mass. A model
 * trained on MNIST works much better on drawings that go through the same
 * steps.
 */

export const SIZE = 28;
export const BOX = 20;

/** A grayscale image, row-major, values in [0, 1] (0 = background). */
export type Gray = { data: Float32Array; width: number; height: number };

/** Bounding box of all pixels brighter than `threshold`, or null if empty. */
export function boundingBox(img: Gray, threshold = 0.05) {
  let x0 = img.width;
  let y0 = img.height;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < img.width; x++) {
      if (img.data[y * img.width + x] > threshold) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return null;
  return { x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1 };
}

/**
 * Weights for an area-average resize along one axis: entry [t][s] is the
 * part of target pixel t that is covered by source pixel s.
 */
function areaWeights(src: number, dst: number): number[][] {
  const scale = src / dst;
  const weights: number[][] = [];
  for (let t = 0; t < dst; t++) {
    const start = t * scale;
    const end = start + scale;
    const row = new Array<number>(src).fill(0);
    for (let s = Math.floor(start); s < Math.min(Math.ceil(end), src); s++) {
      const overlap = Math.min(end, s + 1) - Math.max(start, s);
      if (overlap > 0) row[s] = overlap / scale;
    }
    weights.push(row);
  }
  return weights;
}

/** Crop a region and resize it with area averaging (a box filter). */
export function cropResize(
  img: Gray,
  box: { x: number; y: number; width: number; height: number },
  width: number,
  height: number,
): Gray {
  const wx = areaWeights(box.width, width);
  const wy = areaWeights(box.height, height);
  const out = new Float32Array(width * height);
  for (let ty = 0; ty < height; ty++) {
    for (let tx = 0; tx < width; tx++) {
      let sum = 0;
      for (let sy = 0; sy < box.height; sy++) {
        const fy = wy[ty][sy];
        if (fy === 0) continue;
        const rowStart = (box.y + sy) * img.width + box.x;
        for (let sx = 0; sx < box.width; sx++) {
          const fx = wx[tx][sx];
          if (fx !== 0) sum += fy * fx * img.data[rowStart + sx];
        }
      }
      out[ty * width + tx] = sum;
    }
  }
  return { data: out, width, height };
}

/** Centre of mass in pixel-centre coordinates. */
export function centerOfMass(img: Gray): { x: number; y: number } {
  let total = 0;
  let sx = 0;
  let sy = 0;
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < img.width; x++) {
      const v = img.data[y * img.width + x];
      total += v;
      sx += v * (x + 0.5);
      sy += v * (y + 0.5);
    }
  }
  if (total === 0) return { x: img.width / 2, y: img.height / 2 };
  return { x: sx / total, y: sy / total };
}

/**
 * Full MNIST-style preprocessing. Returns 784 values in [0, 1], or null
 * when nothing is drawn.
 */
export function toMnist(img: Gray): Float32Array | null {
  const box = boundingBox(img);
  if (!box) return null;

  // 1. Fit the digit into a 20x20 box and keep the aspect ratio.
  const scale = BOX / Math.max(box.width, box.height);
  const w = Math.max(1, Math.round(box.width * scale));
  const h = Math.max(1, Math.round(box.height * scale));
  const digit = cropResize(img, box, w, h);

  // 2. Put it in a 28x28 image so that its centre of mass is in the middle.
  const com = centerOfMass(digit);
  const clamp = (v: number, max: number) => Math.min(Math.max(v, 0), max);
  const offX = clamp(Math.round(SIZE / 2 - com.x), SIZE - w);
  const offY = clamp(Math.round(SIZE / 2 - com.y), SIZE - h);

  const out = new Float32Array(SIZE * SIZE);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      out[(y + offY) * SIZE + x + offX] = Math.min(1, digit.data[y * w + x]);
    }
  }
  return out;
}

/** Numerically stable softmax. */
export function softmax(logits: ArrayLike<number>): number[] {
  const values = Array.from(logits);
  const max = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}
