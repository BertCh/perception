import {describe, expect, it} from 'vitest';
import {getCityFrame, getCityFromMapArchive, projectToUTM} from '../src/argoverse/city-frame';

describe('Argoverse city frames', () => {
  it('projects the Pittsburgh origin to the UTM coordinates the tile build documents', () => {
    // spatiotemporal-tiles argoverse_extract.py: PIT E0=583710.0070 N0=4477259.9999 (EPSG:32617).
    const [easting, northing] = projectToUTM(-80.01294377242584, 40.44177902989321, 17);
    expect(easting).toBeCloseTo(583710.007, 2);
    expect(northing).toBeCloseTo(4477259.9999, 2);
  });

  it('recovers a city-frame position from the longitude and latitude the tiles publish', () => {
    // First ego pose of log 02678d04: city (6769.383, 1589.976). The hosted scene path starts at
    // this longitude and latitude, rounded to 1e-7 degrees (about a centimetre).
    const [x, y] = getCityFrame('PIT').fromLongitudeLatitude(-79.9329096, 40.4553918);
    expect(Math.abs(x - 6769.383)).toBeLessThan(0.02);
    expect(Math.abs(y - 1589.976)).toBeLessThan(0.02);
  });

  it('places the central meridian on the false easting and the equator at zero northing', () => {
    const [easting, northing] = projectToUTM(-81, 0, 17);
    expect(easting).toBeCloseTo(500000, 6);
    expect(northing).toBeCloseTo(0, 6);
  });

  it('reads the city code from a map archive name', () => {
    expect(getCityFromMapArchive('log_map_archive_02678d04____PIT_city_71109.json')).toBe('PIT');
    expect(getCityFromMapArchive(null)).toBeNull();
    expect(() => getCityFrame('XYZ')).toThrow(/Unknown/);
  });
});
