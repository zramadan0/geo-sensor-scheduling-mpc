"""Step-wise optical simulation driven by local unit boresight vectors per sensor."""
from dataclasses import dataclass

import numpy as np

from .optics import (Optics, detections, inertial_boresights, initial_local_boresight,
                     keepout, legal_pointings, observable, unit)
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
        self.last_seen_s = {int(i): ephemeris.time_s[0] for i in np.flatnonzero(ephemeris.known)}
        self.local_boresight = initial_local_boresight(ephemeris.sensors[0], ephemeris.sun_km[0])
        self.previous = inertial_boresights(ephemeris.sensors[0], self.local_boresight)
        if self.catalog is not None:
            for i in self.last_seen_s:
                self.catalog.initialize(i, ephemeris.targets[0, i], self.init_rng)

    @property
    def done(self):
        return self.k == self.ephemeris.scenario.steps

    def _commands(self, local_boresight):
        commands = np.asarray(local_boresight, dtype=float)
        if commands.shape != (self.ephemeris.scenario.sensors, 3) or not np.isfinite(commands).all():
            raise ValueError("Provide one finite [nadir, forward, normal] vector per sensor")
        return commands

    def legal_actions(self, local_boresight):
        """Check one local boresight vector per sensor."""
        commands = self._commands(local_boresight)
        ep, k = self.ephemeris, self.k
        if self.done:
            return np.zeros(len(commands), dtype=bool)
        return legal_pointings(ep.sensors[k], commands, self.previous, ep.sun_km[k],
                               ep.moon_km[k], self.optics)

    def revisit_ages(self):
        """Age in seconds at the current decision boundary, by known object ID."""
        now = self.ephemeris.time_s[self.k]
        return {i: now - seen for i, seen in self.last_seen_s.items()}

    def step(self, local_boresight):
        """Apply pointings and return detections and catalog, or timestamps and ages with tracking=None."""
        if self.done:
            raise RuntimeError("Episode is complete")
        ep, k = self.ephemeris, self.k
        commands = self._commands(local_boresight)
        if not self.legal_actions(commands).all():
            raise ValueError("One or more pointings violate unit length, rectangle, slew, or keepout constraints")

        self.local_boresight = unit(commands)
        dt, exposure, count = ep.scenario.dt_s, self.optics.exposure_s, self.optics.exposures_per_step
        centers = dt - count * exposure + (np.arange(count) + 0.5) * exposure
        decision_states = np.concatenate((ep.sensors[k], ep.targets[k]))
        if ep.scenario.propagator == "ssapy":
            exposure_states = keplerian_states(decision_states, centers)
        else:
            exposure_states = [rk4(decision_states, offset) for offset in centers]
        last = 0.0
        batch = []
        for offset, states in zip(centers, exposure_states, strict=True):
            if self.catalog is not None:
                self.catalog.predict(offset - last)
            last = offset
            fraction = offset / dt
            sun = (1 - fraction) * ep.sun_km[k] + fraction * ep.sun_km[k+1]
            moon = (1 - fraction) * ep.moon_km[k] + fraction * ep.moon_km[k+1]
            sensor_states = states[:ep.scenario.sensors]
            target_states = states[ep.scenario.sensors:]
            time_s = ep.time_s[k] + offset
            for sensor_id, (state, pointing) in enumerate(zip(sensor_states, self.local_boresight, strict=True)):
                observer = state[:3]
                direction = inertial_boresights(state, pointing)
                if not keepout(direction, observer, sun, moon, self.optics):
                    continue
                if self.catalog is None:
                    visible, _ = observable(observer, target_states[:, :3], direction, sun,
                                            moon, self.optics)
                    for i in np.flatnonzero(visible):
                        self.last_seen_s[int(i)] = time_s
                        batch.append((int(i), sensor_id, time_s))
                    continue
                ids, angles, magnitudes = detections(observer, target_states[:, :3], direction, sun,
                                                     moon, self.rng, self.optics)
                for i, measurement, magnitude in zip(ids, angles, magnitudes, strict=True):
                    object_id = int(i)
                    self.last_seen_s[object_id] = time_s
                    if object_id not in self.catalog.mean:
                        self.catalog.initialize(object_id, target_states[i], self.init_rng)
                    self.catalog.update(object_id, observer, measurement, self.optics.noise_arcsec, time_s)
                    batch.append(Detection(object_id, sensor_id, time_s, *measurement, magnitude))
        if self.catalog is not None:
            self.catalog.predict(dt - last)
        self.k += 1
        self.previous = inertial_boresights(ep.sensors[self.k], self.local_boresight)
        return batch, self.catalog.snapshot() if self.catalog is not None else self.revisit_ages()
