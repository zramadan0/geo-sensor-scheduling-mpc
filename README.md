# Receding-Horizon Tasking of GEO Optical Sensors

**ME 231A · Experiential Control Design I**

Eight space-based optical sensors choose where to point every minute to revisit objects near geosynchronous orbit. The scheduler balances revisit deadlines against the cost of slewing while respecting camera pointing limits, keepout regions, and predicted visibility.

The project represents legal 5° azimuth and elevation commands as nodes in a layered graph, with legal slews as edges. A mixed-integer linear program (MILP) selects one path per sensor. The receding-horizon controller plans ten steps ahead, applies only the first command, then replans from the updated pointings and revisit ages. In the hard-deadline case, a verified full-episode schedule supplies a time-dependent terminal set and a backup continuation.

## Results

- **120-step development episode.** The ten-step soft controller observed all ten scheduled targets on seed 231. Four targets exceeded the 30-minute revisit deadline at least once. Mean and maximum solver-call times were 2.76 s and 3.80 s.
- **Hard terminal reference.** Simulator replay verified all 120 commands and all ten revisit deadlines. The recursive-feasibility argument applies to the deterministic episode covered by the verified reference.
- **Five-seed closed-loop study.** On 120-step episodes for seeds 100, 120, 140, 231, and 280, the ten-step soft controller observed every scheduled target on every seed. Between one and four targets per seed exceeded the deadline at least once. Mean solver-call times ranged from 2.56 s to 4.32 s per seed. Seed 140 used a time-limited incumbent on 17 calls, with a longest call of 13.4 s.
- **Five-seed paired comparison.** Over matched 12-step episodes, full-interval constrained finite-time optimal control (CFTOC) accumulated 28 overdue target-steps versus 33 for MPC. MPC achieved a lower mean revisit age, 5.78 minutes versus 10.02 minutes. Full-grid 120-step CFTOC remains a larger, memory-intensive benchmark.

## Run the notebook

From the repository root:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt jupyterlab
.venv/bin/jupyter lab mpc_development.ipynb
```

The notebook uses Gurobi when a working installation and license are available and otherwise selects HiGHS. The default settings load the saved seed-231 results. Change `SEED`, `N_TARGETS`, or `STEPS` to explore a different case. Use `RERUN` to recompute cached runs, `RUN_PAIRED` to rerun the short MPC–CFTOC comparison, or `RUN_SEEDS` for the longer multi-seed study.

For Google Colab, bring the repository into the runtime, change into its root, and install `requirements-colab.txt`. The notebook needs the local `geo_mpc/` package and the `data/` directory.

## Project files

| File or folder | Contents |
|---|---|
| [Active notebook](mpc_development.ipynb) | Problem formulation, controller, experiments, and plots |
| [Simulator package](geo_mpc/) | Orbital propagation, optical geometry, tracking, and notebook helpers |
| [Data and saved results](data/) | Ephemerides, hard reference commands, and experiment outputs |
