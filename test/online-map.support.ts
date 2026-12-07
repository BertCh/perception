// Browser-only diagnostic images for the replay. World rows increase north; PNG rows go south.

import {commands} from 'vitest/browser';
import type {OnlineMapSnapshot} from '../src/stages/online-map';
import type {MapXY, OnlineMapGrid} from '../src/stages/online-map-grid';
import type {OnlineMapReference} from '../src/stages/online-map-reference';
import {ONLINE_MAP_LINE_KIND} from '../src/stages/online-map-vectorise';

type RGB = readonly [number, number, number];
const VOID: RGB = [18, 20, 24];
const clamp = (value: number) => Math.max(0, Math.min(1, value));

async function base64PNG(canvas: OffscreenCanvas): Promise<string> {
  const blob = await canvas.convertToBlob({type: 'image/png'});
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const chunks: string[] = [];
  for (let i = 0; i < bytes.length; i += 16384) chunks.push(String.fromCharCode(...bytes.subarray(i, i + 16384)));
  return btoa(chunks.join(''));
}

export async function writeOnlineMapImages(
  prefix: string, grid: OnlineMapGrid, map: OnlineMapSnapshot, reference: OnlineMapReference,
  trajectory: readonly ArrayLike<number>[], midpoint: ArrayLike<number>
): Promise<void> {
  const canvas = new OffscreenCanvas(grid.width, grid.height);
  const drawing = canvas.getContext('2d');
  if (!drawing) throw new Error('The online map PNGs need an OffscreenCanvas 2D context');
  const context = drawing;
  const {width, height, cellSize, origin} = grid;
  const z = map.elevation.filter(Number.isFinite).sort();
  const low = z[Math.floor(0.02 * (z.length - 1))];
  const span = Math.max(0.1, z[Math.floor(0.98 * (z.length - 1))] - low);

  const cropWidth = Math.min(width, Math.round(40 / cellSize));
  const cropHeight = Math.min(height, Math.round(60 / cellSize));
  const cropLeft = Math.round(Math.max(0, Math.min(width - cropWidth, (midpoint[3] - origin[0]) / cellSize - cropWidth / 2)));
  const cropTop = Math.round(Math.max(0, Math.min(height - cropHeight, height - (midpoint[7] - origin[1]) / cellSize - cropHeight / 2)));
  const crop = new OffscreenCanvas(4 * cropWidth, 4 * cropHeight);
  const cropContext = crop.getContext('2d');
  if (!cropContext) throw new Error('The online map crops need an OffscreenCanvas 2D context');
  cropContext.imageSmoothingEnabled = false;

  function annotations(ctx: OffscreenCanvasRenderingContext2D, forCrop: boolean, lines: boolean, overlays: boolean): void {
    const scale = forCrop ? 4 : 1;
    const left = forCrop ? cropLeft : 0;
    const top = forCrop ? cropTop : 0;
    function path(points: readonly MapXY[], colour: string, lineWidth: number, dashed = false): void {
      if (!points.length) return;
      ctx.beginPath();
      ctx.lineWidth = lineWidth;
      ctx.strokeStyle = colour;
      ctx.setLineDash(dashed ? [2 * scale, 3 * scale] : []);
      for (const [i, [x, y]] of points.entries()) {
        const px = ((x - origin[0]) / cellSize - left) * scale;
        const py = (height - (y - origin[1]) / cellSize - top) * scale;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    if (lines) {
      for (const line of map.lines) path(line.path, line.kind === ONLINE_MAP_LINE_KIND.curb ? '#ff535e' : '#eee6ff', forCrop ? 2 : 1);
    }
    if (overlays) {
      const width = forCrop ? 1 : 0.65;
      for (const outline of reference.drivableBoundaries) path(outline, '#50d8ff', width, true);
      for (const marking of reference.paintedBoundaries) path(marking.path, '#ffcc61', width, true);
      path(trajectory.map(pose => [pose[3], pose[7]]), '#d1fb50', width, true);
    }
  }

  const layers: {name: string; colour: (cell: number) => RGB}[] = [
    {name: 'normalised-intensity', colour: cell => {
      const value = map.normalisedIntensity[cell];
      if (!Number.isFinite(value)) return VOID;
      const grey = 24 + 220 * clamp((value + 16) / 64);
      return [grey, grey, grey];
    }},
    {name: 'paint-evidence', colour: cell => {
      const vote = map.paintEvidence[cell];
      if (!Number.isFinite(vote)) return VOID;
      return [35 + vote * 180, 30 + vote * 63, 35 + vote * 175];
    }},
    {name: 'road-surface', colour: cell => map.roadSurface[cell] ? [48, 166, 132] : [49, 48, 53]},
    {name: 'elevation-curbs', colour: cell => {
      if (map.curbMask[cell]) return [255, 72, 78];
      const value = clamp((map.elevation[cell] - low) / span);
      return [24 + 196 * value, 60 + 108 * value, 154 - 110 * value];
    }},
    {name: 'polylines', colour: cell => map.roadSurface[cell] ? [38, 56, 54] : [32, 33, 38]}
  ];
  for (const {name, colour} of layers) {
    const image = context.createImageData(width, height);
    for (let cell = 0; cell < width * height; cell++) {
      const pixel = (height - 1 - Math.floor(cell / width)) * width + cell % width;
      const rgb = map.observed[cell] ? colour(cell) : VOID;
      image.data.set([rgb[0], rgb[1], rgb[2], 255], 4 * pixel);
    }
    for (const overlays of [false, true]) {
      const suffix = overlays ? '' : '-clean';
      context.putImageData(image, 0, 0);
      cropContext.drawImage(canvas, cropLeft, cropTop, cropWidth, cropHeight, 0, 0, crop.width, crop.height);
      annotations(context, false, name === 'polylines', overlays);
      annotations(cropContext, true, name === 'polylines', overlays);
      await commands.writeFile(`.vitest/online-map/${prefix}-${name}${suffix}.png`, await base64PNG(canvas), 'base64');
      await commands.writeFile(`.vitest/online-map/${prefix}-${name}${suffix}-crop.png`, await base64PNG(crop), 'base64');
    }
  }
}
