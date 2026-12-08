"""Seeded, policy-independent orbital truth in geocentric inertial axes (km, s)."""
from dataclasses import asdict, dataclass, fields
from importlib.metadata import version
from pathlib import Path
import argparse
import json
import os
import tempfile

import numpy as np
from ssapy import KeplerianPropagator, Orbit, rv
from ssapy.constants import EARTH_MU, EARTH_RADIUS, RGEO

MU = EARTH_MU / 1e9
GEO = RGEO / 1000
INCLINATION_EDGES_DEG = (0, 5, 10, 15)
INCLINATION_PROBABILITIES = (0.70, 0.25, 0.05)


@dataclass(frozen=True)
class Scenario:
    steps: int = 120
    dt_s: float = 60.0
    sensors: int = 8
    targets: int = 100
    known: int = 80
    sensor_offset_km: float = 1000.0
    epoch_year: int = 2025
    target_eccentricity: float = 0.01
    propagator: str = "ssapy"
    sensor_eccentricity: float = 0.01

    def __post_init__(self):
        if min(self.steps, self.sensors, self.targets) < 1 or self.dt_s <= 0:
            raise ValueError("Counts and time step must be positive")
        if not 0 <= self.known <= self.targets:
            raise ValueError("known must be between zero and targets")
        for a, e in ((GEO, self.target_eccentricity),
                     (GEO + self.sensor_offset_km, self.sensor_eccentricity)):
            if not 0 <= e < 1 or a * (1 - e) <= EARTH_RADIUS / 1000:
                raise ValueError("Orbits must be elliptic with periapsis above Earth")
        if self.propagator not in {"ssapy", "rk4"}:
            raise ValueError("propagator must be ssapy or rk4")


@dataclass(frozen=True)
class Ephemeris:
    scenario: Scenario
    seed: int
    epoch_utc: str
    time_s: np.ndarray
    sensors: np.ndarray
    targets: np.ndarray
    sun_km: np.ndarray
    moon_km: np.ndarray
    inclination_deg: np.ndarray
    target_raan_rad: np.ndarray
    target_initial_mean_anomaly_rad: np.ndarray
    known: np.ndarray
    body_ephemeris: str = "Astropy builtin"

    def save(self, path):
        """Atomically write a versioned archive with no pickled objects."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = json.dumps(dict(version=2, scenario=asdict(self.scenario),
                                   seed=self.seed, epoch_utc=self.epoch_utc,
                                   frame="geocentric, GCRS-aligned", units="km, km/s, s",
                                   body_ephemeris=self.body_ephemeris,
                                   packages={name: version(name) for name in
                                             ("llnl-ssapy", "ssatk", "astropy", "numpy")}))
        arrays = {field.name: getattr(self, field.name) for field in fields(self)[3:-1]}
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            try:
                np.savez_compressed(temporary, metadata=metadata, **arrays)
                temporary.close()
                os.replace(temporary.name, path)
            finally:
                Path(temporary.name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive["metadata"].item())
            if meta["version"] not in (1, 2):
                raise ValueError("Unsupported ephemeris version")
            if meta["version"] == 1:
                meta["scenario"]["propagator"] = "rk4"
            meta["scenario"].setdefault("sensor_eccentricity", 0.0)
            meta["scenario"].setdefault("target_eccentricity", 0.0)
            arrays = {field.name: archive[field.name] for field in fields(cls)[3:-1]}
        return cls(Scenario(**meta["scenario"]), meta["seed"], meta["epoch_utc"],
                   **arrays, body_ephemeris=meta.get("body_ephemeris", "Astropy builtin"))


def dynamics(state):
    r = state[..., :3]
    a = -MU * r / np.linalg.norm(r, axis=-1, keepdims=True)**3
    return np.concatenate((state[..., 3:], a), axis=-1)


def rk4(state, dt_s):
    k1 = dynamics(state)
    k2 = dynamics(state + dt_s / 2 * k1)
    k3 = dynamics(state + dt_s / 2 * k2)
    k4 = dynamics(state + dt_s * k3)
    return state + dt_s / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def initial_state(a, inclination, node, mean_anomaly, eccentricity=0.0):
    """Set argument of periapsis to zero and rotate perifocal states into inertial axes."""
    anomaly = np.array(mean_anomaly, copy=True)
    for _ in range(12):
        anomaly -= (anomaly - eccentricity * np.sin(anomaly) - mean_anomaly) / (
            1 - eccentricity * np.cos(anomaly))
    beta = np.sqrt(1 - eccentricity**2)
    true_anomaly = np.arctan2(beta * np.sin(anomaly), np.cos(anomaly) - eccentricity)
    orbit = Orbit.fromKeplerianElements(a * 1000, eccentricity, inclination, 0.0,
                                        node, true_anomaly, 0.0, mu=MU * 1e9)
    return np.concatenate((orbit.r, orbit.v), axis=-1) / 1000


def keplerian_states(initial, offsets_s):
    """Propagate an object-by-six array to offsets, returning time-by-object-by-six."""
    # Two-body motion is autonomous. Use a zero reference epoch for elapsed seconds.
    orbit = Orbit(initial[:, :3] * 1000, initial[:, 3:] * 1000, 0.0, mu=MU * 1e9)
    r, v = rv(orbit, offsets_s, propagator=KeplerianPropagator())
    return np.swapaxes(np.concatenate((r, v), axis=-1), 0, 1) / 1000


def simulate(scenario=Scenario(), *, seed=0, epoch_utc=None):
    """Return K+1 state samples including reset and terminal state."""
    from astropy import units as u
    from astropy.coordinates import get_body
    from astropy.time import Time

    rng = np.random.default_rng(seed)
    n = scenario.targets
    bins = rng.choice(3, n, p=INCLINATION_PROBABILITIES)
    edges = np.asarray(INCLINATION_EDGES_DEG)
    inclination = rng.uniform(edges[bins], edges[bins + 1]) * rng.choice([-1, 1], n)
    node, phase = rng.uniform(0, 2 * np.pi, (2, n))
    known = rng.permutation(n) < scenario.known
    years = Time([f"{scenario.epoch_year}-01-01", f"{scenario.epoch_year+1}-01-01"])
    day = int(rng.integers(round((years[1] - years[0]).to_value(u.day))))
    epoch = years[0] + day * u.day if epoch_utc is None else Time(epoch_utc, scale="utc")
    time_s = np.arange(scenario.steps + 1) * scenario.dt_s
    times = epoch + time_s * u.s

    ns = scenario.sensors
    states = np.empty((len(time_s), ns + n, 6))
    phases = np.linspace(0, 2 * np.pi, ns, endpoint=False)
    states[0, :ns] = initial_state(GEO + scenario.sensor_offset_km, np.zeros(ns),
                                   np.zeros(ns), phases, scenario.sensor_eccentricity)
    states[0, ns:] = initial_state(GEO, np.deg2rad(inclination), node, phase,
                                   scenario.target_eccentricity)
    if scenario.propagator == "ssapy":
        from ssapy.body import MoonPosition, SunPosition
        from ssapy.ephemeris import get_planetary_ephemeris

        states = keplerian_states(states[0], time_s)
        body_ephemeris = f"SSAPy {get_planetary_ephemeris().upper()}"
        with SunPosition() as sun_position, MoonPosition() as moon_position:
            sun = sun_position(times.gps).T / 1000
            moon = moon_position(times.gps).T / 1000
    else:
        body_ephemeris = "Astropy builtin"
        for k in range(scenario.steps):
            states[k+1] = rk4(states[k], scenario.dt_s)
        sun, moon = (get_body(body, times, ephemeris="builtin").cartesian.xyz.to_value(u.km).T
                     for body in ("sun", "moon"))
    return Ephemeris(scenario, int(seed), epoch.utc.isot, time_s, states[:, :ns],
                     states[:, ns:], sun, moon, inclination, node, phase, known, body_ephemeris)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epoch", help="Override the seeded UTC epoch")
    parser.add_argument("--propagator", choices=("ssapy", "rk4"), default="ssapy")
    args = parser.parse_args()
    episode = simulate(Scenario(propagator=args.propagator), seed=args.seed, epoch_utc=args.epoch)
    episode.save(args.output)
    print(f"{args.output}: {len(episode.time_s)} samples from {episode.epoch_utc} UTC")


if __name__ == "__main__":
    main()
