import { describe, expect, it } from "vitest";
import {
  boundingBox,
  centerOfMass,
  cropResize,
  type Gray,
  SIZE,
  softmax,
  toMnist,
} from "./preprocess";

function blank(width = 280, height = 280): Gray {
  return { data: new Float32Array(width * height), width, height };
}

function fillRect(img: Gray, x: number, y: number, w: number, h: number, v = 1) {
  for (let yy = y; yy < y + h; yy++) {
    for (let xx = x; xx < x + w; xx++) img.data[yy * img.width + xx] = v;
  }
  return img;
}

function asGray(data: Float32Array): Gray {
  return { data, width: SIZE, height: SIZE };
}

describe("boundingBox", () => {
  it("returns null for an empty image", () => {
    expect(boundingBox(blank())).toBeNull();
  });

  it("finds the drawn region", () => {
    const img = fillRect(blank(), 30, 40, 10, 50);
    expect(boundingBox(img)).toEqual({ x: 30, y: 40, width: 10, height: 50 });
  });
});

describe("cropResize", () => {
  it("keeps the mean value of a uniform region", () => {
    const img = fillRect(blank(), 0, 0, 280, 280, 0.6);
    const out = cropResize(img, { x: 0, y: 0, width: 280, height: 280 }, 20, 20);
    for (const v of out.data) expect(v).toBeCloseTo(0.6, 5);
  });

  it("averages over the covered area", () => {
    // Left half white, right half black, shrunk to one pixel.
    const img = fillRect(blank(4, 4), 0, 0, 2, 4);
    const out = cropResize(img, { x: 0, y: 0, width: 4, height: 4 }, 1, 1);
    expect(out.data[0]).toBeCloseTo(0.5, 6);
  });
});

describe("toMnist", () => {
  it("returns null when nothing is drawn", () => {
    expect(toMnist(blank())).toBeNull();
  });

  it("returns 784 values in [0, 1]", () => {
    const out = toMnist(fillRect(blank(), 100, 60, 40, 150))!;
    expect(out).toHaveLength(784);
    expect(Math.min(...out)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...out)).toBeLessThanOrEqual(1);
  });

  it("fits the longer side to 20 px and keeps the aspect ratio", () => {
    const out = toMnist(fillRect(blank(), 100, 20, 30, 240))!;
    const box = boundingBox(asGray(out))!;
    expect(box.height).toBe(20);
    expect(box.width).toBeGreaterThanOrEqual(2);
    expect(box.width).toBeLessThanOrEqual(4);
  });

  it("centres the digit by its centre of mass", () => {
    const out = toMnist(fillRect(blank(), 10, 10, 60, 90))!;
    const com = centerOfMass(asGray(out));
    expect(Math.abs(com.x - SIZE / 2)).toBeLessThanOrEqual(0.5);
    expect(Math.abs(com.y - SIZE / 2)).toBeLessThanOrEqual(0.5);
  });

  it("does not depend on where the digit is drawn", () => {
    const a = toMnist(fillRect(blank(), 10, 10, 50, 120))!;
    const b = toMnist(fillRect(blank(), 200, 140, 50, 120))!;
    expect(Array.from(a)).toEqual(Array.from(b));
  });
});

describe("softmax", () => {
  it("sums to one and is stable for large logits", () => {
    const p = softmax([1000, 1000, -1000]);
    expect(p[0]).toBeCloseTo(0.5);
    expect(p[1]).toBeCloseTo(0.5);
    expect(p.reduce((a, b) => a + b)).toBeCloseTo(1);
  });
});
