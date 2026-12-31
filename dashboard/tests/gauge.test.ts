import { expect, test } from "bun:test";
import { arcFraction, decodeFace } from "../src/lib/gauge";

test("decode uses the next face at a tick ceiling and caps at 800", () => {
  expect(decodeFace(99).at(-1)).toBe(100);
  expect(decodeFace(100).at(-1)).toBe(200);
  expect(decodeFace(400).at(-1)).toBe(800);
  expect(decodeFace(900).at(-1)).toBe(800);
});

test("arc interpolates within uneven ticks and clamps the endpoints", () => {
  const ticks = decodeFace(50);
  expect(arcFraction(-1, ticks)).toBe(0);
  expect(arcFraction(25, ticks)).toBe(0.5);
  expect(arcFraction(37.5, ticks)).toBeCloseTo(3.5 / 6);
  expect(arcFraction(110, ticks)).toBe(1);
});
