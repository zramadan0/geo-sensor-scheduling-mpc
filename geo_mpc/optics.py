"""Golovich V-band photometry and Mortlock geometry in inertial Cartesian axes."""
from dataclasses import dataclass

import numpy as np
from astropy.constants import au
from ssapy.constants import EARTH_RADIUS, MOON_RADIUS
from ssatk.compute.lambertian_magnitude import lambert_sphere_phase
from ssatk.coordinates.sky import gcrf_to_radec

AU_KM = au.to_value("km")
EARTH_RADIUS_KM = EARTH_RADIUS / 1000
MOON_RADIUS_KM = MOON_RADIUS / 1000
POINTING_LIMITS_DEG = (90.0, 35.0)
POINTING_STEP_DEG = 5.0
BORESIGHT_TOL = 1e-8


@dataclass(frozen=True)
class Optics:
    aperture_m: float = 0.25
    fov_deg: float = 6.0
    limiting_mag: float = 20.2
    noise_arcsec: float = 1.0
    exposures_per_step: int = 4
    exposure_s: float = 10.0
    radius_m: float = 0.10
    albedo: float = 0.20
    earth_albedo: float = 0.30
    moon_albedo: float = 0.12
    sun_cut_deg: float = 45.0
    earth_margin_deg: float = 20.0
    moon_margin_deg: float = 15.0
    slew_deg: float = 15.0

    def exposure_offsets_s(self):
        """Midpoints of the consecutive exposures at the start of a step."""
        return (np.arange(self.exposures_per_step) + 0.5) * self.exposure_s


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / norm(x)[..., None]


def angle(a, b):
    u, v = unit(a), unit(b)
    return np.arctan2(norm(np.cross(u, v)), np.sum(u * v, axis=-1))


def phase(alpha):
    # SSATK uses a 2/3 full-phase factor. Golovich uses unit full phase.
    return np.where(alpha >= np.pi, 0.0, np.clip(1.5 * lambert_sphere_phase(alpha), 0, 1))


def apparent_magnitude(observer, target, sun, moon, optics=Optics()):
    """Use Golovich eqs. (1–5), with a shared direct-solar target phase factor."""
    toward_observer = observer - target
    s = sun - target
    earthshine = (AU_KM / norm(sun))**2 * optics.earth_albedo * phase(
        angle(sun, target)) * (EARTH_RADIUS_KM / norm(target))**2
    moonshine = (AU_KM / norm(sun - moon))**2 * optics.moon_albedo * phase(
        angle(sun - moon, target - moon)) * (MOON_RADIUS_KM / norm(target - moon))**2
    # Irradiance normalized by the solar irradiance at 1 AU.
    irradiance = (AU_KM / norm(s))**2 + earthshine + moonshine
    flux = optics.albedo * (optics.radius_m / (1000 * norm(toward_observer)))**2
    flux = flux * phase(angle(s, toward_observer)) * irradiance
    with np.errstate(divide="ignore"):
        return -26.74 - 2.5 * np.log10(flux)


def local_frame(state):
    """Rows are nadir, prograde transverse and orbit normal."""
    r, v = state[..., :3], state[..., 3:]
    radial, normal = unit(r), unit(np.cross(r, v))
    return np.stack((-radial, np.cross(normal, radial), normal), axis=-2)


def az_el_to_local_boresight(az_el_deg):
    """Convert local azimuth/elevation in degrees to unit boresights."""
    az, el = np.moveaxis(np.deg2rad(az_el_deg), -1, 0)
    return np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1)


def boresights(state, az_el_deg):
    local = az_el_to_local_boresight(az_el_deg)
    return np.einsum("...i,...ij->...j", local, local_frame(state))


def pointing_grid():
    """Return the allowed local [azimuth, elevation] commands in degrees."""
    az_max, el_max = POINTING_LIMITS_DEG
    step = POINTING_STEP_DEG
    az, el = np.meshgrid(np.arange(-az_max, az_max + step, step),
                         np.arange(-el_max, el_max + step, step), indexing="ij")
    return np.column_stack((az.ravel(), el.ravel()))


def initial_pointing(state, sun, moon, optics=Optics()):
    """Start near the nominal anti-Sun azimuth with the full FOV clear."""
    sun_forward = np.sum(local_frame(state)[..., 1, :] * (sun - state[..., :3]), axis=-1)
    nominal = np.stack((np.where(sun_forward >= 0, -75.0, 75.0),
                        np.zeros_like(sun_forward)), axis=-1)
    clear = keepout(boresights(state, nominal), state[..., :3], sun, moon, optics)
    if np.all(clear):
        return nominal

    grid = pointing_grid()
    candidates = az_el_to_local_boresight(grid)
    frames = local_frame(state)
    directions = np.einsum("gi,...ij->...gj", candidates, frames)
    observer = state[..., None, :3]
    valid = keepout(directions, observer, np.asarray(sun)[..., None, :],
                    np.asarray(moon)[..., None, :], optics)
    if not np.all(valid.any(axis=-1)):
        raise ValueError("No grid pointing clears the full field-of-view keepouts at reset")
    nominal_cos = az_el_to_local_boresight(nominal) @ candidates.T
    best = np.where(valid, nominal_cos, -np.inf).argmax(axis=-1)
    return np.where(clear[..., None], nominal, grid[best])


def keepout(direction, observer, sun, moon, optics=Optics()):
    """Check clearance of the full circular field of view around a boresight."""
    half_fov = optics.fov_deg / 2
    moon_vector = moon - observer
    earth_limb = angle(direction, -observer) - np.arcsin(EARTH_RADIUS_KM / norm(observer))
    moon_limb = angle(direction, moon_vector) - np.arcsin(MOON_RADIUS_KM / norm(moon_vector))
    return ((np.rad2deg(angle(direction, sun - observer)) >= optics.sun_cut_deg + half_fov)
            & (np.rad2deg(earth_limb) >= optics.earth_margin_deg + half_fov)
            & (np.rad2deg(moon_limb) >= optics.moon_margin_deg + half_fov))


def legal_pointings(state, az_el_deg, previous_az_el_deg, sun, moon, optics=Optics()):
    """Check the pointing grid, keepouts and great-circle slew."""
    in_box = (np.abs(az_el_deg) <= POINTING_LIMITS_DEG).all(axis=-1)
    on_grid = np.isclose(az_el_deg, POINTING_STEP_DEG * np.round(az_el_deg / POINTING_STEP_DEG),
                         rtol=0, atol=BORESIGHT_TOL).all(axis=-1)
    directions = boresights(state, az_el_deg)
    previous = boresights(state, previous_az_el_deg)
    slew_cos = np.sum(directions * previous, axis=-1)
    return (in_box & on_grid & keepout(directions, state[..., :3], sun, moon, optics)
            & (slew_cos >= np.cos(np.deg2rad(optics.slew_deg)) - BORESIGHT_TOL))


def observable(observer, targets, boresight, sun, moon, optics=Optics()):
    """Return feasibility and apparent V magnitude for an externally supplied pointing."""
    relative = targets - observer
    mag = apparent_magnitude(observer, targets, sun, moon, optics)
    visible = (keepout(boresight, observer, sun, moon, optics)
               & (np.rad2deg(angle(relative, boresight)) <= optics.fov_deg / 2)
               & (mag <= optics.limiting_mag))
    return visible, mag


def radec(relative):
    ra_deg, dec_deg = gcrf_to_radec(np.moveaxis(relative, -1, 0))
    return np.deg2rad(np.stack(((ra_deg + 180) % 360 - 180, dec_deg), axis=-1))


def detections(observer, targets, boresight, sun, moon, rng, optics=Optics()):
    """Return truth-associated IDs, noisy angular pairs (rad), and V magnitudes."""
    mask, mag = observable(observer, targets, boresight, sun, moon, optics)
    ids = np.flatnonzero(mask)
    angles = radec(targets[ids] - observer)
    angles += rng.normal(0, np.deg2rad(optics.noise_arcsec / 3600), angles.shape)
    angles[:, 0] = (angles[:, 0] + np.pi) % (2 * np.pi) - np.pi
    return ids, angles, mag[ids]
