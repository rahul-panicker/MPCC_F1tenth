# MPCC for F1TENTH

<!--
  TEMPLATE GUIDE
  - HTML comments like this one are guidance for you. It does not render on GitHub. Delete it as you go.
  - [TODO] marks things to fill in or confirm.
  - Sections marked "(after Lesson N)" depend on Docker work we haven't finished yet. Leave them as placeholders until then.
-->

<!-- One or two sentences: what this is and who it's for. A reader decides in ~10 seconds whether to keep reading. -->
Model Predictive Contouring Control (MPCC) for autonomous racing on the [F1TENTH](https://f1tenth.org) 1/10-scale race car, implemented as a ROS 1 Noetic package with the [acados](https://github.com/acados/acados) optimal control framework. Runs in a 2D simulator or on the real car, packaged in Docker so it runs on any machine.

<!-- A GIF or screenshot of the car driving in RViz is the single most effective thing in a README. Record one once Lesson 7 works.
     Put images in a docs/ or media/ folder in the repo and link them relatively. -->
![MPCC driving the simulated car on the Monza track](docs/demo.gif)

<!-- Optional: if this came from a thesis, say so here. It tells readers where to find the theory. -->
This work was developed as part of my Master's thesis, *[TODO: thesis title]*, at [TODO: university / institute], [TODO: year].

---

## Contents
- [Overview](#overview)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [Development workflow](#development-workflow)
- [Pinned versions](#pinned-versions)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Overview

<!-- Explain MPCC in plain language first, then the specifics. Aim for someone who knows what MPC is but hasn't read your thesis. -->

**What MPCC does:** [TODO: 2–4 sentences. e.g. instead of tracking a fixed trajectory, MPCC maximizes progress along a reference path while keeping the contouring and lag errors small, trading off speed against path accuracy through cost weights.]

**Features:**
- [TODO: confirm] Kinematic bicycle and dynamic (Pacejka tire) vehicle models
- [TODO: confirm] Real-time solving with acados (SQP, HPIPM QP solver, IRK integrator)
- [TODO: confirm] Localization with AMCL, or odometry / particle filter on the real car
- Bundled race tracks: Monza, Silverstone, Spa, plus lab tracks (`rst_track`, `RST_Hallway`)
- Lightweight 2D simulator with simulated LiDAR, keyboard and joystick control (based on the UPenn F1TENTH simulator)

<!-- Optional but valuable: a simple diagram of the ROS nodes and topics. The original simulator README had one in media/sim_graph_public.png you could adapt. -->

---

## Repository structure

<!-- Only list what a reader needs to find their way around. Keep this in sync if you move things. -->
```
.
├── Dockerfile               # Builds the full environment: ROS Noetic, acados, dependencies, workspace
├── requirements.txt         # pip-only Python dependencies (pinned)
├── ros_ws/                  # catkin workspace
│   └── src/f1tenth_mpc/
│       ├── launch/          # Simulator, AMCL and racecar model launch files
│       ├── maps/            # Track maps (.yaml + image)
│       ├── node/, src/      # C++ simulator, mux and behavior controller nodes
│       ├── scripts/
│       │   ├── MPCC.py      # Entry point: the MPCC controller node
│       │   ├── Controller.py   # OCP formulation with acados
│       │   └── Helper_scripts/ # Vehicle models, reference path parsing, visualization
│       └── params.yaml      # Simulator and car parameters
└── README.md
```

---

## Requirements

<!-- Be specific about what the reader needs to install. Most people who give up do so here. -->

| Platform | What you need |
|---|---|
| Linux | [Docker Engine](https://docs.docker.com/engine/install/) and the Docker Compose plugin |
| Windows 10/11 | [WSL2](https://learn.microsoft.com/windows/wsl/install) and [Docker Desktop](https://www.docker.com/products/docker-desktop/) (WSL2 backend) |
| macOS | [TODO: untested. Note the image is x86-64 only; Apple Silicon would need emulation] |

- About **8 GB** of free disk space for the image.
- An x86-64 (Intel/AMD) CPU.

You do **not** need ROS, acados or Python installed on your machine. Everything runs inside the container.

---

## Quick start

<!-- (after Lesson 7) The goal: 3–4 copy-paste commands from nothing to a car driving on screen. Test them on a clean machine if you can. -->

```bash
git clone https://github.com/rahul-panicker/MPCC_F1tenth.git
cd MPCC_F1tenth
```

**Build the image** (takes [TODO: N] minutes the first time, mostly compiling acados):
```bash
docker build -t mpcc:dev .
```

**Run the simulator and controller:**
```bash
# [TODO after Lesson 7: docker compose / docker run command with GUI forwarding]
```

<!-- (after Lesson 9) Once the image is published, add the faster option:
**Or pull the prebuilt image instead of building:**
```bash
docker pull ghcr.io/rahul-panicker/mpcc_f1tenth:[TODO tag]
```
-->

---

## Usage

<!-- (after Lesson 7) Describe what the user sees and how to interact with it. -->

### Choosing a track
[TODO: currently set in `MPCC.py` via `get_reference_path_from_file(track="Monza")`, and the map in `simulator_amcl.launch`. Explain how to change both, or turn them into launch arguments.]

### Choosing the vehicle model
[TODO: `model_type='Kinematic Bicycle'` or `'Dynamic'` in `MPCC.py`.]

### Driving manually
[TODO: keyboard keys from params.yaml, and how to switch between manual and MPCC control via the mux.]

### Running on the real car
[TODO: what changes: `simulation=False`, the drive topic `/vesc/low_level/ackermann_cmd_mux/input/navigation`, localization source.]

---

## Configuration

<!-- List the knobs people will actually want to turn, and where they are. -->

| What | Where | Notes |
|---|---|---|
| Car and simulator parameters | `ros_ws/src/f1tenth_mpc/params.yaml` | wheelbase, max speed, LiDAR, topics |
| MPCC cost weights | `scripts/MPCC.py` (`weights = [...]`) | [TODO: explain the trade-off each weight controls] |
| Horizon length and shooting nodes | `scripts/MPCC.py` (`Tf`, `N`) | [TODO] |
| Track width | `scripts/MPCC.py` (`track.width`) | [TODO] |
| Solver options | `scripts/Controller.py` | QP solver, NLP solver type, integrator |

---

## Development workflow

<!-- (after Lesson 7) How to edit code without rebuilding the image each time: mount ros_ws/src into the container. -->
[TODO: bind-mount command, and when you do need to rebuild (C++ changes → catkin_make; new dependencies → rebuild image).]

**Adding a dependency:**
- ROS package or a Python library available through apt → add it to `package.xml`; rosdep installs it during the build.
- Python library only available through pip → add it to `requirements.txt` with a pinned version.

---

## Pinned versions

<!-- This section is what makes the project reproducible. Keep it accurate whenever you change a version. -->

| Component | Version | Why this version |
|---|---|---|
| Ubuntu | 20.04 (Focal) | Required by ROS Noetic |
| ROS | Noetic | Original development platform (end-of-life May 2025) |
| Python | 3.8 | Ubuntu 20.04 default |
| acados | v0.3.0 | Matches the thesis setup; newer versions change the Python API |
| CasADi | 3.6.4 | Version used to generate the original solvers |
| tera_renderer (`t_renderer`) | 0.0.34 | Version expected by acados v0.3.0 |
| setuptools_scm | 7.1.0 | Newer versions are incompatible with Ubuntu 20.04's setuptools |

---

## Troubleshooting

<!-- Add every problem you hit while building this. If it happened to you, it'll happen to someone else. -->

**`Could not connect to archive.ubuntu.com` during the build**
[TODO: the mirror build argument, once added to the Dockerfile.]

**RViz window doesn't appear**
[TODO after Lesson 7: WSLg on Windows, X11 permissions on Linux.]

**`src/CMakeLists.txt` parse error after cloning on Windows**
This file is a symlink that `catkin_make` creates automatically; it's no longer tracked in git. If you see it, delete `ros_ws/src/CMakeLists.txt` and rebuild.

---

## Roadmap

- [ ] Publish a prebuilt image to GitHub Container Registry
- [ ] Migrate to ROS 2 (Humble) using [`f1tenth_gym_ros`](https://github.com/f1tenth/f1tenth_gym_ros) as the simulator
- [ ] [TODO: other plans]

---

## Citation

<!-- Optional. If someone uses this in research, tell them how to credit you. -->
```bibtex
@mastersthesis{panicker[TODO:year],
  author = {Rahul Panicker},
  title  = {[TODO]},
  school = {[TODO]},
  year   = {[TODO]}
}
```

---

## Acknowledgements

- The simulator, mux and behavior controller nodes are adapted from the [UPenn F1TENTH simulator](https://github.com/f1tenth/f1tenth_simulator) (MIT License).
- Optimal control problems are solved with [acados](https://github.com/acados/acados) and modeled with [CasADi](https://web.casadi.org).
- [TODO: supervisors, lab, anyone else]

---

## License

<!-- (Lesson 9) The repo currently has a GPLv3 LICENSE file, but package.xml says MIT. Decide which you want and make both match.
     Either way, the UPenn simulator code is MIT-licensed and its copyright notice must be kept. -->
[TODO: MIT or GPLv3. See the LICENSE file.]
