"""Support code for the notebook: solver setup, bookkeeping, metrics, and plots.

The controller itself (pointing graph, MILP, receding-horizon loop, terminal set and
reference search) is defined in ``geo_mpc_project.ipynb``. Nothing here makes a
control decision.
"""
import ctypes
import json
import os
import re
import sys
import io
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from .environment import Environment
from .optics import EARTH_RADIUS_KM, az_el_to_local_boresight, boresights, keepout, observable
from .simulator import Ephemeris, Scenario, simulate

# tab10 without red (used for overdue/stale) and gray (used for targets)
SENSOR_COLORS = plt.get_cmap("tab10")([0, 1, 2, 4, 5, 6, 8, 9, 3, 7])


# ----------------------------------------------------------------------------- solvers

def configure_gurobi(library=None):
    """Load a Gurobi shared library so CasADi's conic plugin can find it."""
    library = library or os.environ.get("GUROBI_LIBRARY")
    if library is not None:
        candidates = [Path(library).expanduser()]
    else:
        pattern = "libgurobi*.dylib" if sys.platform == "darwin" else "libgurobi*.so"
        candidates = []
        if root := os.environ.get("GUROBI_HOME"):
            candidates.extend((Path(root) / "lib").glob(pattern))
        wheel = find_spec("gurobipy")
        if wheel and wheel.submodule_search_locations:
            for root in wheel.submodule_search_locations:
                candidates.extend(Path(root).rglob(pattern))
        if sys.platform == "darwin":
            candidates.extend(Path("/Library").glob(f"gurobi*/macos_universal2/lib/{pattern}"))
    found = [(p, m[1]) for p in candidates if p.is_file()
             and (m := re.fullmatch(r"libgurobi(\d+)\.(?:dylib|so)", p.name))]
    if not found:
        if library is None and ca.has_conic("gurobi"):
            return "system library"
        raise RuntimeError("Install Gurobi or set GUROBI_LIBRARY to its shared library.")
    path, version = max(found, key=lambda item: int(item[1]))
    os.environ["GUROBI_VERSION"] = version
    ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_GLOBAL)
    if not ca.has_conic("gurobi"):
        raise RuntimeError(f"CasADi could not load Gurobi from {path}.")
    return str(path)


def pick_solver(preferred="gurobi"):
    """Return 'gurobi' if it loads and is licensed, otherwise 'highs'."""
    if preferred == "gurobi":
        try:
            configure_gurobi()
            with quiet_native_output():
                opti = ca.Opti("conic")
                x = opti.variable()
                opti.set_domain(x, "integer")
                opti.subject_to(opti.bounded(0, x, 1))
                opti.minimize(x)
                opti.solver("gurobi", {"error_on_fail": True, "gurobi": {"OutputFlag": 0}})
                opti.solve()
            return "gurobi"
        except Exception as error:  # noqa: BLE001 - any failure means fall back
            print(f"Gurobi unavailable ({error.__class__.__name__}); using HiGHS.")
    return "highs"


@contextmanager
def quiet_native_output():
    """Silence solver chatter inside the block: C-level output (license banners) and
    messages CasADi forwards to Python's stdout (Bonmin's per-node log)."""
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        with _quiet_file_descriptors():
            yield


@contextmanager
def _quiet_file_descriptors():
    flush = ctypes.CDLL(None).fflush
    flush.argtypes = [ctypes.c_void_p]
    flush(None)
    saved = []
    try:
        with open(os.devnull, "wb") as sink:
            for fd in (1, 2):
                saved.append((fd, os.dup(fd)))
                os.dup2(sink.fileno(), fd)
            try:
                yield
            finally:
                flush(None)
    finally:
        for fd, original in saved:
            os.dup2(original, fd)
            os.close(original)


# ----------------------------------------------------------------------------- episodes

def load_episode(seed, *, scenario=Scenario(), directory="data/episodes"):
    """Load the ephemeris for a seed, simulating and saving it on first use."""
    path = Path(directory) / f"seed_{seed}.npz"
    if not path.is_file():
        print(f"Simulating seed {seed} (first use) ...")
        simulate(scenario, seed=seed).save(path)
    episode = Ephemeris.load(path)
    return episode if episode.scenario == scenario else simulate(scenario, seed=seed)


def select_targets(episode, count=10):
    return np.flatnonzero(episode.known)[:count]


def initial_ages(count, deadline_s, *, stagger=True, uniform_age_s=0.5, seed=0):
    if stagger:
        return np.random.default_rng(seed).uniform(0, deadline_s, size=count)
    return np.full(count, uniform_age_s)


def make_experiment_env(episode, ids, ages_s, *, optics=None):
    env = Environment(episode, tracking=None, **({} if optics is None else dict(optics=optics)))
    for target, age in zip(ids, np.broadcast_to(ages_s, np.shape(ids)), strict=True):
        env.last_seen_s[int(target)] = episode.time_s[0] - age
    return env


def replay_commands(env, ids, commands):
    """Step a fresh environment through commands; return boundary ages and hit events."""
    ages = [[env.revisit_ages()[j] for j in ids]]
    events = []
    for command in commands:
        if not np.all(env.legal_actions(command)):
            raise ValueError(f"Illegal command at stage {env.k}")
        k = env.k
        hits, boundary = env.step(command)
        events.extend((k, int(t), int(s)) for t, s, _ in hits)
        ages.append([boundary[j] for j in ids])
    return np.asarray(ages), events


def earliest_reachable_detection(env, ids, max_stage):
    """First stage (1-based) in which each target could be detected by some sensor from a
    grid pointing within k slew limits of its current pointing (geometry only; inf if none)."""
    from .optics import pointing_grid
    optics = env.optics
    grid = pointing_grid()
    local = az_el_to_local_boresight(grid)
    held = az_el_to_local_boresight(env.pointing_deg)
    first = np.full(len(ids), np.inf)
    for k in range(max_stage):
        reach = np.cos(np.deg2rad(min(180.0, optics.slew_deg * (k + 1)))) - 1e-9
        for _, sensors, targets, sun, moon in env.exposure_geometry(env.k + k, ids):
            for i, state in enumerate(sensors):
                candidates = grid[local @ held[i] >= reach]
                directions = boresights(state, candidates)
                clear = keepout(directions, state[:3], sun, moon, optics)
                hits, _ = observable(state[:3], targets[None, :, :3], directions[clear, None, :],
                                     sun, moon, optics)
                newly = hits.any(axis=0) & np.isinf(first)
                first[newly] = k + 1
    return first


def pick_urgent_targets(env, ids, due_stages=(1, 2, 3)):
    """Choose one target per due stage that geometry allows to be seen by then."""
    first = earliest_reachable_detection(env, ids, max(due_stages))
    chosen = []
    for due in due_stages:
        options = [j for j, f in zip(ids, first) if f <= due and j not in chosen]
        if options:
            chosen.append(int(options[0]))
    return chosen


# ----------------------------------------------------------------------------- metrics

def slew_cost(held_deg, commands_deg):
    path = np.concatenate((np.asarray(held_deg)[None], np.asarray(commands_deg)), axis=0)
    local = az_el_to_local_boresight(path)
    return float(np.square(np.diff(local, axis=0)).sum())


def summarize_run(ages, ids, deadline_s, *, held=None, commands=None, solves=None,
                  miss_cost=10.0):
    """Metrics computed from simulator ages (row 0 is the initial state)."""
    executed = np.asarray(ages)[1:]
    late = executed > deadline_s + 1e-6
    out = dict(
        executed=int(len(executed)),
        late_targets=[int(j) for j in np.asarray(ids)[late.any(axis=0)]],
        never_observed=[int(j) for j in np.asarray(ids)[~(executed == 0).any(axis=0)]],
        overdue_target_steps=int(late.sum()),
        mean_age_min=float(executed.mean() / 60),
        max_age_min=float(executed.max() / 60),
    )
    if commands is not None and held is not None:
        out["slew"] = slew_cost(held, commands)
        out["score"] = out["slew"] + miss_cost * out["overdue_target_steps"]
    if solves:
        times = np.array([s["solve_s"] for s in solves])
        out.update(mean_solve_s=float(times.mean()), max_solve_s=float(times.max()),
                   limit_statuses=int(sum("LIMIT" in str(s["status"]).upper() for s in solves)))
    return out


# ----------------------------------------------------------------------------- storage

def save_run(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in arrays.items() if not isinstance(v, np.ndarray)}
    data = {k: v for k, v in arrays.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(path, meta=json.dumps(meta, default=_json_default), **data)


def load_run(path):
    with np.load(path, allow_pickle=False) as saved:
        out = {k: saved[k] for k in saved.files if k != "meta"}
        out.update(json.loads(saved["meta"].item()))
    return out


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, default=_json_default, separators=(",", ":")) + "\n")


def load_json(path):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------- plots

def plot_episode(ep):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    ax = axes[0]
    ax.add_patch(plt.Circle((0, 0), EARTH_RADIUS_KM, color="0.85"))
    ax.plot(ep.sensors[:, :, 0], ep.sensors[:, :, 1], color="tab:blue", alpha=0.5, lw=1)
    ax.scatter(ep.targets[0, :, 0], ep.targets[0, :, 1], s=7, color="tab:orange",
               label="Targets at reset")
    for i, (x, y) in enumerate(ep.sensors[0, :, :2]):
        ax.scatter(x, y, s=30, color=SENSOR_COLORS[i], zorder=3)
        ax.annotate(f"S{i}", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set(xlabel="Inertial x (km)", ylabel="Inertial y (km)", aspect="equal",
           title="Constellation at reset (blue: sensor tracks over 2 h)")
    ax.legend(loc="lower left", fontsize=8)
    axes[1].hist(ep.inclination_deg, bins=np.arange(-15, 16, 2.5), color="tab:orange")
    axes[1].set(xlabel="Signed inclination (deg)", ylabel="Targets", title="Target inclinations")
    plt.show()


def plot_pointing_graph(graph, ids, sensor=0, stages=(0, 2, 5, 9)):
    """Reachable grid nodes for one sensor at several layers, colored by coverage."""
    fig, axes = plt.subplots(1, len(stages), figsize=(3.3 * len(stages), 3.0),
                             sharey=True, layout="constrained")
    all_az_el = graph.az_el_deg
    for ax, k in zip(np.atleast_1d(axes), stages):
        layer = graph.layers[k][sensor]
        az_el = all_az_el[layer.grid_ids]
        covered = layer.visible.sum(axis=1)
        ax.scatter(all_az_el[:, 0], all_az_el[:, 1], s=2, color="0.88")
        sc = ax.scatter(az_el[:, 0], az_el[:, 1], c=covered, s=10, cmap="viridis",
                        vmin=0, vmax=max(2, covered.max()))
        ax.set(title=f"Layer {k + 1}: {len(layer.grid_ids)} nodes", xlabel="Azimuth (deg)",
               xlim=(-95, 95), ylim=(-38, 38))
    np.atleast_1d(axes)[0].set_ylabel("Elevation (deg)")
    fig.colorbar(sc, ax=axes, label="Scheduled targets covered")
    fig.suptitle(f"Sensor {sensor}: reachable pointings grow by one 15° slew per layer "
                 "(gray = full 5° grid)")
    plt.show()


def plot_observation_timeline(ages, events, ids, deadline_s, dt_s, n_sensors, title=""):
    """Target-by-time age heatmap with each detection marked by the observing sensor."""
    ages = np.asarray(ages)
    fig, ax = plt.subplots(figsize=(12, 0.32 * len(ids) + 1.8), layout="constrained")
    minutes = ages.T / 60
    image = ax.imshow(minutes, aspect="auto", interpolation="nearest", cmap="Greys",
                      vmin=0, vmax=max(deadline_s / 60 * 1.6, minutes.max()),
                      extent=(-0.5, ages.shape[0] - 0.5, len(ids) - 0.5, -0.5))
    late_r, late_c = np.nonzero(minutes > deadline_s / 60 + 1e-9)
    ax.scatter(late_c, late_r, marker="s", s=16, color="tab:red", alpha=0.55, lw=0,
               label="Over deadline")
    row = {int(j): r for r, j in enumerate(ids)}
    seen = {}
    for k, target, sensor in events:
        if target in row:
            seen.setdefault((k, target), sensor)
    for (k, target), sensor in seen.items():
        ax.scatter(k + 1, row[target], marker="o", s=18, color=SENSOR_COLORS[sensor],
                   edgecolor="black", lw=0.3, zorder=3)
    ax.set(yticks=np.arange(len(ids)), yticklabels=[f"T{j}" for j in ids],
           xlabel=f"Decision boundary (×{dt_s:g} s)", title=title)
    handles = [Line2D([], [], marker="o", ls="", color=SENSOR_COLORS[i], markeredgecolor="k",
                      label=f"S{i}") for i in range(n_sensors)]
    handles.append(Line2D([], [], marker="s", ls="", color="tab:red", alpha=0.55,
                          label="Overdue"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8,
              title="Detected by")
    fig.colorbar(image, ax=ax, label="Revisit age (min)", location="bottom", shrink=0.5,
                 pad=0.02)
    plt.show()


def plot_orbit_snapshots(ep, commands, events, ids, ages, deadline_s, steps, ray_km=30000):
    """Inertial XY snapshots: sensor boresights, the targets they detect, and stale targets."""
    commands, ages = np.asarray(commands), np.asarray(ages)
    fig, axes = plt.subplots(1, len(steps), figsize=(4.2 * len(steps), 4.6),
                             layout="constrained")
    hits = {}
    for k, target, sensor in events:
        hits.setdefault(k, []).append((target, sensor))
    for ax, k in zip(np.atleast_1d(axes), steps):
        sensors = ep.sensors[k]
        targets = ep.targets[k, ids, :3]
        rays = boresights(sensors, commands[k])
        ax.add_patch(plt.Circle((0, 0), EARTH_RADIUS_KM, color="0.85", zorder=0))
        ax.plot(*ep.sensors[: k + 1, :, :2].transpose(2, 0, 1), color="0.8", lw=0.8)
        stale = ages[k] > 0.75 * deadline_s
        ax.scatter(*targets[~stale, :2].T, s=14, color="0.45", zorder=2, label="Target")
        ax.scatter(*targets[stale, :2].T, s=28, color="tab:red", zorder=2,
                   label="Target, age > 75% of deadline")
        for i, (state, ray) in enumerate(zip(sensors, rays)):
            end = state[:2] + ray_km * ray[:2]
            ax.plot([state[0], end[0]], [state[1], end[1]], color=SENSOR_COLORS[i], lw=1.4)
            ax.scatter(*state[:2], color=SENSOR_COLORS[i], s=26, zorder=4)
        for target, sensor in hits.get(k, []):
            if target in ids:
                pos = ep.targets[k, target, :2]
                ax.plot([sensors[sensor, 0], pos[0]], [sensors[sensor, 1], pos[1]], ls=":",
                        color=SENSOR_COLORS[sensor], lw=1)
                ax.scatter(*pos, marker="*", s=110, color=SENSOR_COLORS[sensor],
                           edgecolor="k", lw=0.4, zorder=5)
        ax.set(aspect="equal", xlim=(-50000, 50000), ylim=(-50000, 50000),
               title=f"Stage {k} ({k * ep.scenario.dt_s / 60:g} min): "
                     f"{len({t for t, _ in hits.get(k, []) if t in ids})} detected",
               xlabel="Inertial x (km)")
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel("Inertial y (km)")
    handles = [Line2D([], [], color=SENSOR_COLORS[i], lw=2, label=f"S{i} boresight")
               for i in range(ep.scenario.sensors)]
    handles += [Line2D([], [], marker="*", ls="", color="0.3", markersize=10,
                       label="Detected this stage"),
                Line2D([], [], marker="o", ls="", color="tab:red", label="Stale target")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=8)
    plt.show()


def plot_sensor_workload(held, commands, events, ids, n_sensors):
    commands = np.asarray(commands)
    local = az_el_to_local_boresight(np.concatenate((np.asarray(held)[None], commands)))
    step_deg = np.rad2deg(np.arccos(np.clip(np.sum(local[1:] * local[:-1], axis=-1), -1, 1)))
    stages = len(commands)
    detections = np.zeros(n_sensors)
    useful = np.zeros((stages, n_sensors), dtype=bool)
    distinct = [set() for _ in range(n_sensors)]
    idset = {int(j) for j in ids}
    for k, target, sensor in events:
        if target in idset:
            detections[sensor] += 1
            useful[k, sensor] = True
            distinct[sensor].add(target)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), layout="constrained")
    x = np.arange(n_sensors)
    axes[0].bar(x, useful.mean(axis=0) * 100, color=SENSOR_COLORS[:n_sensors])
    axes[0].set(ylabel="Stages with a scheduled detection (%)", xlabel="Sensor",
                title="Utilization")
    axes[1].bar(x, [len(d) for d in distinct], color=SENSOR_COLORS[:n_sensors])
    axes[1].set(ylabel="Distinct scheduled targets seen", xlabel="Sensor",
                title="Who observes how many targets")
    axes[2].bar(x, step_deg.sum(axis=0), color=SENSOR_COLORS[:n_sensors])
    axes[2].set(ylabel="Total slew (deg)", xlabel="Sensor", title="Slew effort")
    for ax in axes:
        ax.set_xticks(x, [f"S{i}" for i in x])
    plt.show()


def coverage_opportunities(env, ids, stages):
    """Count, per stage and target, the sensors with any legal grid pointing that sees it."""
    from .optics import pointing_grid
    ep, optics = env.ephemeris, env.optics
    grid = pointing_grid()
    counts = np.zeros((stages, len(ids)), dtype=int)
    for k in range(stages):
        seen = np.zeros((ep.scenario.sensors, len(ids)), dtype=bool)
        for _, sensor_states, targets, sun, moon in env.exposure_geometry(k, ids):
            for i, state in enumerate(sensor_states):
                directions = boresights(state, grid)
                clear = keepout(directions, state[:3], sun, moon, optics)
                hits, _ = observable(state[:3], targets[None, :, :3], directions[clear, None, :],
                                     sun, moon, optics)
                seen[i] |= hits.any(axis=0)
        counts[k] = seen.sum(axis=0)
    return counts


def plot_opportunity_vs_observed(opportunities, ages, ids, deadline_s):
    """Observed and overdue stages per target, against how many sensors could see it."""
    ages = np.asarray(ages)[1:]
    observed = (ages == 0).sum(axis=0)
    late = (ages > deadline_s + 1e-6).sum(axis=0)
    mean_sensors = opportunities.mean(axis=0)
    x = np.arange(len(ids))
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), layout="constrained",
                             gridspec_kw=dict(width_ratios=(2, 1)))
    ax = axes[0]
    ax.bar(x - 0.2, observed, width=0.4, color="tab:blue", label="Stages observed")
    ax.bar(x + 0.2, late, width=0.4, color="tab:red", label="Overdue boundaries")
    ax.set(xticks=x, xticklabels=[f"T{j}\n{m:.1f}" for j, m in zip(ids, mean_sensors)],
           ylabel="Stages (of %d)" % len(ages),
           title="Per target (second label row: mean number of sensors able to see it)")
    ax.legend(fontsize=8, loc="upper right")
    axes[1].scatter(mean_sensors, late, s=40, color="tab:red")
    for xi, (m, n) in enumerate(zip(mean_sensors, late)):
        if n:
            axes[1].annotate(f"T{ids[xi]}", (m, n), fontsize=8, xytext=(4, 2),
                             textcoords="offset points")
    axes[1].set(xlabel="Mean number of sensors able to see the target",
                ylabel="Overdue boundaries", title="Scarce targets are the late ones")
    plt.show()


def plot_solve_times(solves, time_limit_s, title="Solve time per replan"):
    times = np.array([s["solve_s"] for s in solves])
    builds = np.array([s["wall_s"] - s["solve_s"] for s in solves])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2), layout="constrained",
                             gridspec_kw=dict(width_ratios=(3, 1)))
    stages = np.array([s["stage"] for s in solves])
    axes[0].bar(stages, builds, color="0.7", label="Graph + model build")
    axes[0].bar(stages, times, bottom=builds, color="tab:blue", label="Solver call")
    axes[0].axhline(time_limit_s, color="tab:red", ls="--", lw=1, label="Solver time limit")
    axes[0].axhline(60, color="k", ls=":", lw=1, label="Sampling period (60 s)")
    axes[0].set(xlabel="Stage", ylabel="Wall time (s)", title=title,
                ylim=(0, max(65, (times + builds).max() * 1.1)))
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].hist(times + builds, bins=20, color="tab:blue")
    axes[1].set(xlabel="Total time per replan (s)", ylabel="Replans")
    plt.show()


def plot_recursive_feasibility(reference_ages, mpc_ages, reference_commands, mpc_commands,
                               held, deadline_s):
    """Max age against the deadline, and cumulative slew, for the reference and the RHC."""
    reference_ages, mpc_ages = np.asarray(reference_ages), np.asarray(mpc_ages)
    k = np.arange(len(mpc_ages))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
    axes[0].plot(k, reference_ages[: len(k)].max(axis=1) / 60, color="0.55",
                 label="Reference (full-horizon witness)")
    axes[0].plot(k, mpc_ages.max(axis=1) / 60, color="tab:blue", label="Hard-terminal RHC")
    axes[0].axhline(deadline_s / 60, color="tab:red", ls="--", label="Deadline")
    axes[0].set(xlabel="Stage", ylabel="Oldest target age (min)",
                title="Deadline met at every boundary")
    axes[0].legend(fontsize=8, loc="lower right")
    for commands, color, label in ((reference_commands, "0.55", "Reference"),
                                   (mpc_commands, "tab:blue", "Hard-terminal RHC")):
        path = np.concatenate((np.asarray(held)[None], np.asarray(commands)[: len(k) - 1]))
        local = az_el_to_local_boresight(path)
        steps = np.square(np.diff(local, axis=0)).sum(axis=(1, 2))
        axes[1].plot(k, np.r_[0, np.cumsum(steps)], color=color, label=label)
    axes[1].set(xlabel="Stage", ylabel=r"Cumulative $\sum\|b_{k}-b_{k-1}\|^2$",
                title="Same guarantee, far less slewing")
    axes[1].legend(fontsize=8)
    plt.show()


def plot_paired_comparison(results, deadline_s):
    """Bars per seed for MPC vs CFTOC, plus age traces for the first seed."""
    seeds = sorted(results, key=int)
    metrics = [("overdue_target_steps", "Overdue target-boundaries"),
               ("mean_age_min", "Mean target age (min)"),
               ("score", "Realized slew + miss cost"),
               ("wall_s", "Total planning wall time (s)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 3.4), layout="constrained")
    x = np.arange(len(seeds))
    for ax, (key, label) in zip(axes, metrics):
        for method, offset, color in (("MPC", -0.2, "tab:blue"), ("CFTOC", 0.2, "tab:orange")):
            vals = [results[s]["methods"].get(method, {}).get(key, np.nan) for s in seeds]
            ax.bar(x + offset, vals, width=0.38, color=color, label=method)
        ax.set(xticks=x, xticklabels=seeds, xlabel="Seed", title=label)
    axes[0].legend(fontsize=8)
    plt.show()


def plot_seed_analysis(results, deadline_s):
    """Per-seed summaries of 120-step MPC runs (results from the analysis cell)."""
    seeds = sorted(results, key=int)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
    ages = [np.asarray(results[s]["ages"])[1:] / 60 for s in seeds]
    axes[0, 0].boxplot([a.ravel() for a in ages], tick_labels=seeds, showfliers=False)
    axes[0, 0].axhline(deadline_s / 60, color="tab:red", ls="--", lw=1)
    axes[0, 0].set(xlabel="Seed", ylabel="Target age (min)", title="Age distribution")
    for s, a in zip(seeds, ages):
        frac = (a > deadline_s / 60 + 1e-9).mean(axis=1) * 100
        axes[0, 1].plot(frac, label=s)
    axes[0, 1].set(xlabel="Stage", ylabel="Targets overdue (%)", title="Overdue fraction over time")
    axes[0, 1].legend(fontsize=8, title="Seed")
    late = [len(results[s]["summary"]["late_targets"]) for s in seeds]
    never = [len(results[s]["summary"]["never_observed"]) for s in seeds]
    x = np.arange(len(seeds))
    axes[1, 0].bar(x - 0.2, late, width=0.4, label="Ever late")
    axes[1, 0].bar(x + 0.2, never, width=0.4, label="Never observed")
    axes[1, 0].set(xticks=x, xticklabels=seeds, xlabel="Seed", ylabel="Targets",
                   title="Coverage failures")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].boxplot([[r["solve_s"] for r in results[s]["solves"]] for s in seeds],
                       tick_labels=seeds, showfliers=True)
    axes[1, 1].set(xlabel="Seed", ylabel="Solver call (s)", title="Online compute")
    plt.show()


def show_table(rows, columns):
    """Print a fixed-width table from a list of dicts."""
    widths = [max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in columns]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(columns, widths)))


def graph_topology_counts(graph):
    """Return cumulative planned-node and interlayer-arc counts."""
    per_layer = [
        (sum(layer.grid_ids.size for layer in stage),
         sum(layer.previous_node.size for layer in stage))
        for stage in graph.layers
    ]
    return np.cumsum(per_layer, axis=0)


def plot_graph_scaling(horizons, horizon_counts, targets, target_counts, *, target_horizon):
    """Compare graph topology and detection-credit counts with no solver call."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.05), layout="constrained",
                             sharey=True)
    for ax, values, counts in zip(axes, (horizons, targets),
                                  (horizon_counts, target_counts), strict=True):
        ax.plot(values, counts[:, 0], "o-", label="Pointing nodes")
        ax.plot(values, counts[:, 1], "s-", label="Slew arcs")
        ax.set_yscale("log")
        ax.set_xticks(values)
        ax.grid(True, which="major", alpha=0.25)
    axes[0].set(xlabel="Prediction horizon (steps)", ylabel="Count (log scale)",
                title="Vary horizon")
    axes[1].plot(targets, target_horizon * targets, "^--", label="Detection credits")
    axes[1].set(xlabel="Scheduled targets", title=f"Vary targets (N = {target_horizon})")
    axes[1].legend(fontsize="small")
    return fig
