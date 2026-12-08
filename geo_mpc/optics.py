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


def boresights(state, az_el_deg):
    az, el = np.moveaxis(np.deg2rad(az_el_deg), -1, 0)
    local = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1)
    return inertial_boresights(state, local)


def inertial_boresights(state, local_boresight):
    """Rotate local [nadir, forward, normal] vectors into inertial axes."""
    return np.einsum("...i,...ij->...j", local_boresight, local_frame(state))


def local_boresight_to_az_el(local_boresight):
    """Convert [..., nadir/forward/normal] directions to [..., az/el] in degrees.

    The input components are in the sensor's local frame. Leading dimensions
    are preserved, so this also accepts arrays of sensors or planning stages.
    """
    direction = np.asarray(local_boresight, dtype=float)
    if direction.ndim == 0 or direction.shape[-1] != 3 or not np.isfinite(direction).all():
        raise ValueError("Provide finite local boresight vectors with three components each")

    nadir, forward, normal = np.moveaxis(direction, -1, 0)
    in_plane = np.hypot(nadir, forward)
    if np.any((in_plane == 0) & (normal == 0)):
        raise ValueError("A zero vector has no boresight direction")

    azimuth = np.arctan2(forward, nadir)
    elevation = np.arctan2(normal, in_plane)
    return np.rad2deg(np.stack((azimuth, elevation), axis=-1))


def initial_pointing(state, sun):
    return local_boresight_to_az_el(initial_local_boresight(state, sun))


def initial_local_boresight(state, sun):
    sun_forward = np.sum(local_frame(state)[..., 1, :] * (sun - state[..., :3]), axis=-1)
    azimuth = np.deg2rad(np.where(sun_forward >= 0, -75, 75))
    return np.stack((np.cos(azimuth), np.sin(azimuth), np.zeros_like(azimuth)), axis=-1)


def keepout(direction, observer, sun, moon, optics=Optics()):
    moon_vector = moon - observer
    earth_limb = angle(direction, -observer) - np.arcsin(EARTH_RADIUS_KM / norm(observer))
    moon_limb = angle(direction, moon_vector) - np.arcsin(MOON_RADIUS_KM / norm(moon_vector))
    return ((np.rad2deg(angle(direction, sun - observer)) >= optics.sun_cut_deg)
            & (np.rad2deg(earth_limb) >= optics.earth_margin_deg)
            & (np.rad2deg(moon_limb) >= optics.moon_margin_deg))


def legal_pointings(state, local_boresight, previous_boresight, sun, moon, optics=Optics()):
    """Check local unit vectors against the pointing rectangle, keepouts and slew."""
    length = norm(local_boresight)
    is_unit = np.abs(length - 1) <= BORESIGHT_TOL
    # Use a harmless direction for invalid rows so geometric checks stay defined.
    safe = np.where(is_unit[..., None], local_boresight, [1.0, 0.0, 0.0])
    local = unit(safe)
    in_box = ((local[..., 0] >= -BORESIGHT_TOL)
              & (np.abs(local[..., 2]) <= np.sin(np.deg2rad(POINTING_LIMITS_DEG[1])) + BORESIGHT_TOL))
    directions = inertial_boresights(state, local)
    slew_cos = np.sum(directions * previous_boresight, axis=-1)
    return (is_unit & in_box & keepout(directions, state[..., :3], sun, moon, optics)
            & (slew_cos >= np.cos(np.deg2rad(optics.slew_deg)) - BORESIGHT_TOL))


def observable(observer, targets, boresight, sun, moon, optics=Optics()):
    """Return feasibility and apparent V magnitude for an externally supplied pointing."""
    relative = targets - observer
    mag = apparent_magnitude(observer, targets, sun, moon, optics)
    visible = (keepout(relative, observer, sun, moon, optics)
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
