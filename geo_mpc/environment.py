"""Step-wise optical simulation driven by 5-degree local azimuth/elevation commands per sensor."""
from dataclasses import dataclass

import numpy as np

from .optics import (Optics, boresights, detections, initial_pointing, keepout,
                     legal_pointings, observable)
from .simulator import keplerian_states, rk4
from .tracking import Catalog, Tracking


@dataclass(frozen=True)
class Detection:
    target_id: int
    sensor_id: int
    time_s: float
    ra_rad: float
    dec_rad: float
    magnitude: float


class Environment:
    def __init__(self, ephemeris, *, measurement_seed=0, optics=Optics(), tracking=Tracking()):
        self.ephemeris = ephemeris
        self.optics = optics
        if (optics.exposures_per_step < 1 or optics.exposure_s <= 0
                or optics.noise_arcsec <= 0
                or optics.exposures_per_step * optics.exposure_s > ephemeris.scenario.dt_s):
            raise ValueError("Exposure settings must fit the step and noise must be positive")
        self.k = 0
        measurement_rng, init_rng = np.random.SeedSequence(measurement_seed).spawn(2)
        self.rng = np.random.default_rng(measurement_rng)
        self.init_rng = np.random.default_rng(init_rng)
        self.catalog = Catalog(tracking) if tracking is not None else None
        # Revisit clock uses decision boundaries. Events retain their exposure timestamps.
        self.last_seen_s = {int(i): ephemeris.time_s[0] for i in np.flatnonzero(ephemeris.known)}
        self.pointing_deg = initial_pointing(
            ephemeris.sensors[0], ephemeris.sun_km[0], ephemeris.moon_km[0], optics
        )
        if self.catalog is not None:
            for i in self.last_seen_s:
                self.catalog.initialize(i, ephemeris.targets[0, i], self.init_rng)

    @property
    def done(self):
        return self.k == self.ephemeris.scenario.steps

    def _commands(self, az_el_deg):
        commands = np.asarray(az_el_deg, dtype=float)
        if commands.shape != (self.ephemeris.scenario.sensors, 2) or not np.isfinite(commands).all():
            raise ValueError("Provide one finite [azimuth, elevation] pair in degrees per sensor")
        return commands

    def legal_actions(self, az_el_deg):
        """Check one discrete azimuth/elevation command per sensor."""
        commands = self._commands(az_el_deg)
        ep, k = self.ephemeris, self.k
        if self.done:
            return np.zeros(len(commands), dtype=bool)
        return legal_pointings(ep.sensors[k], commands, self.pointing_deg, ep.sun_km[k],
                               ep.moon_km[k], self.optics)

    def revisit_ages(self):
        """Stage-based age in seconds, reset to zero by any hit in the last step."""
        now = self.ephemeris.time_s[self.k]
        return {i: now - seen for i, seen in self.last_seen_s.items()}

    def exposure_geometry(self, stage, target_ids=None):
        """Yield offset, sensor states, target states, Sun and Moon at each exposure."""
        ep = self.ephemeris
        targets = ep.targets[stage] if target_ids is None else ep.targets[stage, target_ids]
        ns = ep.scenario.sensors
        states = np.concatenate((ep.sensors[stage], targets))
        offsets = self.optics.exposure_offsets_s()
        exposures = (keplerian_states(states, offsets) if ep.scenario.propagator == "ssapy"
                     else (rk4(states, offset) for offset in offsets))
        for offset, sample in zip(offsets, exposures, strict=True):
            fraction = offset / ep.scenario.dt_s
            sun = (1 - fraction) * ep.sun_km[stage] + fraction * ep.sun_km[stage+1]
            moon = (1 - fraction) * ep.moon_km[stage] + fraction * ep.moon_km[stage+1]
            yield offset, sample[:ns], sample[ns:], sun, moon

    def step(self, az_el_deg):
        """Apply pointings and return detections and catalog, or timestamps and ages with tracking=None."""
        if self.done:
            raise RuntimeError("Episode is complete")
        ep, k = self.ephemeris, self.k
        commands = self._commands(az_el_deg)
        if not self.legal_actions(commands).all():
            raise ValueError("One or more pointings violate the 5-degree grid, pointing bounds, slew, or keepouts")

        self.pointing_deg = commands.copy()
        dt = ep.scenario.dt_s
        last = 0.0
        batch = []
        reset_time_s = ep.time_s[k+1]
        for offset, sensor_states, target_states, sun, moon in self.exposure_geometry(k):
            if self.catalog is not None:
                self.catalog.predict(offset - last)
            last = offset
            time_s = ep.time_s[k] + offset
            for sensor_id, (state, pointing) in enumerate(zip(sensor_states, self.pointing_deg, strict=True)):
                observer = state[:3]
                direction = boresights(state, pointing)
                if not keepout(direction, observer, sun, moon, self.optics):
                    continue
                if self.catalog is None:
                    visible, _ = observable(observer, target_states[:, :3], direction, sun,
                                            moon, self.optics)
                    for i in np.flatnonzero(visible):
                        self.last_seen_s[int(i)] = reset_time_s
                        batch.append((int(i), sensor_id, time_s))
                    continue
                ids, angles, magnitudes = detections(observer, target_states[:, :3], direction, sun,
                                                     moon, self.rng, self.optics)
                for i, measurement, magnitude in zip(ids, angles, magnitudes, strict=True):
                    object_id = int(i)
                    self.last_seen_s[object_id] = reset_time_s
                    if object_id not in self.catalog.mean:
                        self.catalog.initialize(object_id, target_states[i], self.init_rng)
                    self.catalog.update(object_id, observer, measurement, self.optics.noise_arcsec, time_s)
                    batch.append(Detection(object_id, sensor_id, time_s, *measurement, magnitude))
        if self.catalog is not None:
            self.catalog.predict(dt - last)
        self.k += 1
        return batch, self.catalog.snapshot() if self.catalog is not None else self.revisit_ages()
