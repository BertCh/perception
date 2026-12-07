// Argoverse 2 city frames are UTM metres measured from a per-city origin. The hosted STT tiles of
// the same logs are in longitude and latitude, so this converts them back to the city frame.

/** UTM zone and WGS84 origin of each Argoverse 2 city frame, from the av2 API (`av2.geometry.utm`). */
const CITIES: Record<string, {zone: number; originLatitude: number; originLongitude: number}> = {
  ATX: {zone: 14, originLatitude: 30.27464237939507, originLongitude: -97.7404457407424},
  DTW: {zone: 17, originLatitude: 42.29993066912924, originLongitude: -83.17555750783717},
  MIA: {zone: 17, originLatitude: 25.77452579915163, originLongitude: -80.19656914449405},
  PAO: {zone: 10, originLatitude: 37.416065, originLongitude: -122.13571963362166},
  PIT: {zone: 17, originLatitude: 40.44177902989321, originLongitude: -80.01294377242584},
  WDC: {zone: 18, originLatitude: 38.889377, originLongitude: -77.0355047439081}
};

// WGS84 ellipsoid and the UTM projection constants.
const SEMI_MAJOR_AXIS = 6378137;
const FLATTENING = 1 / 298.257223563;
const SCALE_FACTOR = 0.9996;
const FALSE_EASTING = 500000;

const THIRD_FLATTENING = FLATTENING / (2 - FLATTENING);
const RECTIFYING_RADIUS =
  (SEMI_MAJOR_AXIS / (1 + THIRD_FLATTENING)) *
  (1 + THIRD_FLATTENING ** 2 / 4 + THIRD_FLATTENING ** 4 / 64);
// Krüger series coefficients, to third order in the third flattening: well under a millimetre.
const ALPHA = [
  THIRD_FLATTENING / 2 - (2 / 3) * THIRD_FLATTENING ** 2 + (5 / 16) * THIRD_FLATTENING ** 3,
  (13 / 48) * THIRD_FLATTENING ** 2 - (3 / 5) * THIRD_FLATTENING ** 3,
  (61 / 240) * THIRD_FLATTENING ** 3
];

/** Northern-hemisphere UTM easting and northing of a WGS84 position. */
export function projectToUTM(
  longitude: number,
  latitude: number,
  zone: number
): [easting: number, northing: number] {
  const latitudeRadians = (latitude * Math.PI) / 180;
  const longitudeOffset = ((longitude - (zone * 6 - 183)) * Math.PI) / 180;
  const eccentricity = (2 * Math.sqrt(THIRD_FLATTENING)) / (1 + THIRD_FLATTENING);
  const sine = Math.sin(latitudeRadians);
  const conformal = Math.sinh(Math.atanh(sine) - eccentricity * Math.atanh(eccentricity * sine));
  const xi = Math.atan2(conformal, Math.cos(longitudeOffset));
  const eta = Math.atanh(Math.sin(longitudeOffset) / Math.hypot(1, conformal));
  let easting = eta;
  let northing = xi;
  for (const [index, coefficient] of ALPHA.entries()) {
    const order = 2 * (index + 1);
    easting += coefficient * Math.cos(order * xi) * Math.sinh(order * eta);
    northing += coefficient * Math.sin(order * xi) * Math.cosh(order * eta);
  }
  return [
    FALSE_EASTING + SCALE_FACTOR * RECTIFYING_RADIUS * easting,
    SCALE_FACTOR * RECTIFYING_RADIUS * northing
  ];
}

export type CityFrame = {
  city: string;
  /** City-frame x and y in metres of a WGS84 position. */
  fromLongitudeLatitude(longitude: number, latitude: number): [x: number, y: number];
};

export function getCityFrame(city: string): CityFrame {
  const entry = CITIES[city];
  if (!entry) throw new Error(`Unknown Argoverse 2 city ${city}`);
  const origin = projectToUTM(entry.originLongitude, entry.originLatitude, entry.zone);
  return {
    city,
    fromLongitudeLatitude(longitude, latitude) {
      const [easting, northing] = projectToUTM(longitude, latitude, entry.zone);
      return [easting - origin[0], northing - origin[1]];
    }
  };
}

/** City code from a log's map archive name, such as `…____PIT_city_71109.json`. */
export function getCityFromMapArchive(mapArchive: string | null): string | null {
  return mapArchive?.match(/____([A-Z]{3})_city_/)?.[1] ?? null;
}
