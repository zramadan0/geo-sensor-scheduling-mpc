"""Cartesian EKF and truth-associated catalog for synthetic experiments."""
from dataclasses import dataclass

import casadi as ca
import numpy as np

from .optics import radec
from .simulator import MU


@dataclass(frozen=True)
class Tracking:
    initial_position_trace_km2: float = 1.0
    custody_trace_km2: float = 10.0
    initial_velocity_sigma_km_s: float = 1e-3
    accel_psd_km2_s3: float = 1e-12


def transition_model():
    """Symbolic RK4 map and Jacobian, shared by the EKF and future MPC experiments."""
    x = ca.SX.sym("x", 6)
    dt = ca.SX.sym("dt")

    def dynamics(state):
        r = state[:3]
        return ca.vertcat(state[3:], -MU * r / ca.norm_2(r)**3)

    k1 = dynamics(x)
    k2 = dynamics(x + dt / 2 * k1)
    k3 = dynamics(x + dt / 2 * k2)
    k4 = dynamics(x + dt * k3)
    next_state = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return ca.Function("transition", [x, dt], [next_state, ca.jacobian(next_state, x)],
                       ["x", "dt"], ["next_state", "stm"])


def measurement_jacobian(relative):
    x, y, z = relative
    rho2 = x*x + y*y
    rho = np.sqrt(rho2)
    r2 = rho2 + z*z
    return np.array([[-y / rho2, x / rho2, 0, 0, 0, 0],
                     [-x*z / (rho*r2), -y*z / (rho*r2), rho / r2, 0, 0, 0]])


class Catalog:
    """Estimates available by object ID after initialization or discovery."""

    def __init__(self, settings=Tracking()):
        self.settings = settings
        self.mean = {}
        self.cov = {}
        self.last_seen_s = {}
        self.transition = transition_model()

    def initialize(self, object_id, truth, rng):
        variance = np.repeat([self.settings.initial_position_trace_km2 / 3,
                              self.settings.initial_velocity_sigma_km_s**2], 3)
        self.mean[object_id] = truth + rng.normal(size=6) * np.sqrt(variance)
        self.cov[object_id] = np.diag(variance)

    def predict(self, dt):
        q = self.settings.accel_psd_km2_s3 * np.kron(
            [[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(3))
        for object_id, mean in self.mean.items():
            next_state, stm = self.transition(mean, dt)
            f = np.asarray(stm)
            self.mean[object_id] = np.asarray(next_state).ravel()
            self.cov[object_id] = f @ self.cov[object_id] @ f.T + q

    def update(self, object_id, observer, measurement, noise_arcsec, time_s):
        mean, p = self.mean[object_id], self.cov[object_id]
        relative = mean[:3] - observer
        h = measurement_jacobian(relative)
        r = np.deg2rad(noise_arcsec / 3600)**2 * np.eye(2)
        gain = np.linalg.solve(h @ p @ h.T + r, h @ p).T
        residual = measurement - radec(relative)
        residual[0] = (residual[0] + np.pi) % (2 * np.pi) - np.pi
        self.mean[object_id] = mean + gain @ residual
        ikh = np.eye(6) - gain @ h
        posterior = ikh @ p @ ikh.T + gain @ r @ gain.T
        self.cov[object_id] = (posterior + posterior.T) / 2
        self.last_seen_s[object_id] = time_s

    def snapshot(self):
        scores = {i: np.trace(p[:3, :3]) for i, p in self.cov.items()}
        return {i: dict(state=self.mean[i].copy(), covariance=self.cov[i].copy(),
                        last_seen_s=self.last_seen_s.get(i),
                        position_trace_km2=score, in_custody=bool(
                            score <= self.settings.custody_trace_km2))
                for i, score in scores.items()}
