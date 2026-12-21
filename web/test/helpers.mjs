import { readFileSync } from 'node:fs';
import { loadModels } from '../js/net.js';

const here = new URL('.', import.meta.url);
export const fixtures = JSON.parse(readFileSync(new URL('fixtures.json', here)));
export const models = await loadModels(async (file) => {
  const b = readFileSync(new URL(`../models/${file}`, here));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
});
export const NAMES = (() => {
  const v = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];
  return ['S', 'H', 'D', 'C'].flatMap((s) => v.map((x) => `${x}_of_${s}`));
})();
export const id = (name) => NAMES.indexOf(name);
