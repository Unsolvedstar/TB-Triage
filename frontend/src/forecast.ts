export interface ForecastInput {
  filmsPerDay: number;
  reviewsPerDay: number;
  flaggedRate: number; // 0..1
  horizonDays?: number;
}

export interface Forecast {
  backlogFilms: number;
  fifoWaitDays: number;
  flaggedWaitDays: number;
  unflaggedWaitDays: number; // Infinity when priority films use every read
  overCapacity: boolean;
}

/**
 * Deterministic fluid model of a single review queue over `horizonDays`.
 * FIFO: every film waits behind the whole backlog. Triaged: flagged films
 * jump the queue and share capacity first; unflagged films absorb the rest.
 * Assumes steady arrival rates and that the current batch's flag rate holds.
 */
export function forecastQueue({
  filmsPerDay,
  reviewsPerDay,
  flaggedRate,
  horizonDays = 30,
}: ForecastInput): Forecast {
  const arrivals = Math.max(0, filmsPerDay);
  const capacity = Math.max(1e-9, reviewsPerDay);
  const flaggedLoad = arrivals * Math.min(1, Math.max(0, flaggedRate));
  const unflaggedLoad = arrivals - flaggedLoad;

  const backlogFilms = Math.max(0, (arrivals - capacity) * horizonDays);
  const fifoWaitDays = backlogFilms / capacity;

  const flaggedBacklog = Math.max(0, (flaggedLoad - capacity) * horizonDays);
  const flaggedWaitDays = flaggedBacklog / capacity;

  const spare = capacity - flaggedLoad;
  const unflaggedBacklog = Math.max(0, (unflaggedLoad - Math.max(0, spare)) * horizonDays);
  // When priority films use every read, routine films are never reached: report that as Infinity.
  const unflaggedWaitDays = unflaggedBacklog === 0 ? 0 : spare <= 0 ? Infinity : unflaggedBacklog / spare;

  return {
    backlogFilms,
    fifoWaitDays,
    flaggedWaitDays,
    unflaggedWaitDays,
    overCapacity: arrivals > capacity,
  };
}
