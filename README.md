# MPCC for F1TENTH

<!--
  TEMPLATE GUIDE
  - HTML comments like this one are guidance for you. It does not render on GitHub. Delete it as you go.
  - [TODO] marks things to fill in or confirm.
  - The commented-out "pull the prebuilt image" block in Quick start gets enabled once the image is published.
-->

<!-- One or two sentences: what this is and who it's for. A reader decides in ~10 seconds whether to keep reading. -->
Model Predictive Contouring Control (MPCC) for autonomous racing on the [F1TENTH](https://f1tenth.org) 1/10-scale race car, implemented as a ROS 1 Noetic package with the [acados](https://github.com/acados/acados) optimal control framework. 
<!-- 
A screenshot or GIF of the car driving in RViz. Save it as docs/demo.png (or .gif) and it will show here.
![MPCC driving the simulated car on the RST_Hallway track](docs/demo.png) -->

<!-- Optional: if this came from a thesis, say so here. It tells readers where to find the theory. -->
This work was developed as part of my Master's thesis, *Model Predictive Contouring Control of the F1tenth Racecar*, at the Institute for Roboterforschung (IRF) in Technische Universität Dortmund, 2024.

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
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Overview

<!-- Explain MPCC in plain language first, then the specifics. Aim for someone who knows what MPC is but hasn't read your thesis. -->

**MPCC:** Unlike traditional tracking MPC, Model Predictive Contouring Control (MPCC) maximizes progress along a reference path while keeping the contouring and lag errors small, trading off speed against path accuracy through cost weights.

**Features:**
- Kinematic bicycle model
- Acados (SQP, HPIPM QP solver, IRK integrator)
- Localization with AMCL in simulation (or odometry / particle filter on the real car)
- Bundled race tracks: Monza, Silverstone, Spa, plus lab tracks (`rst_track`, `RST_Hallway`)
- Lightweight 2D simulator with simulated LiDAR, keyboard and joystick control (based on the UPenn F1TENTH simulator)

<!-- Optional but valuable: a simple diagram of the ROS nodes and topics. The original simulator README had one in media/sim_graph_public.png you could adapt. -->

---

## Repository structure

<!-- Only list what a reader needs to find their way around. Keep this in sync if you move things. -->
```
.
├── Dockerfile               # Builds the full environment: ROS Noetic, acados, dependencies, workspace
├── compose.yaml             # Runs the container with display forwarding and the source bind mount
├── docker/
│   └── ros_entrypoint.sh    # Sources ROS and the workspace before every command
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
- An x86-64 (Intel/AMD) CPU. The controller has to run in real time (about 15 Hz) alongside the simulator and RViz, so a reasonably fast multi-core CPU helps. See [Troubleshooting](#troubleshooting).

---

## Quick start

> **Windows only for now.** `compose.yaml` connects to the display through WSLg, which only exists with Docker Desktop on Windows. Linux support is planned.

**1. Clone the repository**
```bash
git clone https://github.com/rahul-panicker/MPCC_F1tenth.git
cd MPCC_F1tenth
```

**2. Build the image** (about [TODO: N] minutes the first time, mostly compiling acados; later builds reuse the cache):
```bash
docker compose build
```

**3. Start everything**
```bash
docker compose up
```
This starts the simulator, AMCL localization, the MPCC controller and RViz on the `RST_Hallway` track. An RViz window opens on your desktop, and after a few seconds (while acados generates and compiles the solver) the car starts driving.

Stop with `Ctrl+C`, then clean up with `docker compose down`.

<!-- (after Lesson 9) Once the image is published, add the faster option:
**Or pull the prebuilt image instead of building:**
```bash
docker pull ghcr.io/rahul-panicker/mpcc_f1tenth:[TODO tag]
```
-->

---

## Usage

Everything is started by one launch file, `launch/simulator_amcl.launch`, which is the container's default command.

### What runs
| Node | Role |
|---|---|
| `f1tenth_mpc` (simulator) | 2D car simulation with simulated LiDAR |
| `map_server`, `amcl` | Loads the track map and localizes the car on it |
| `MPCC` (`scripts/MPCC.py`) | The controller: publishes driving commands to `/drive` |
| `mux_controller`, `behavior_controller`, `keyboard` | Manual driving, switching between control sources, collision detection |
| `rviz` | Visualization: map, car, LiDAR scan, reference and predicted paths |

The controller runs for `stop_time` seconds (60 s by default, set in `MPCC.py`), or until a solve fails, then plots the driven path against the reference.

### Choosing a track
The default is `RST_Hallway`, a 28 × 10 m oval. The track is set in three places, which must match:
1. **The map:** the `map` argument in `simulator_amcl.launch`.
2. **The reference line and width:** `get_reference_path_from_file(track="...")` and `track.width` in `scripts/MPCC.py`.
3. **The starting pose:** the `start_x`, `start_y` and `start_yaw` arguments in `simulator_amcl.launch`, so the car starts on the track facing the right way. Use the first point of the track's centreline (`scripts/Helper_scripts/Additional_maps/<track>/<track>_centerline.csv`), and `start_yaw = atan2(y₁ − y₀, x₁ − x₀)` from its first two points.

| Track | Map | `track.width` | `start_x`, `start_y`, `start_yaw` |
|---|---|---|---|
| `RST_Hallway` (default) | `maps/RST_Hallway_4cm.yaml` | 3 | 0.122, −6.740, 3.069 |
| `Monza` | `maps/Monza_map.yaml` | 1.75 | 0.0, 0.0, 1.473 |

`RST_Hallway_4cm` is the hallway map downsampled from 0.008 to 0.04 m/pixel; the original is too large for AMCL to process in real time.

Launch arguments can be changed without editing files, for example for Monza (after changing `MPCC.py`):
```bash
docker compose run --rm sim roslaunch f1tenth_mpc simulator_amcl.launch map:=/home/ros_ws/src/f1tenth_mpc/maps/Monza_map.yaml start_x:=0.0 start_y:=0.0 start_yaw:=1.473
```

### Driving manually
Keyboard input only reaches the container when it's attached to your terminal, so start it with `run` instead of `up`:
```bash
docker compose run --rm sim
```
Then, with the terminal focused:

| Key | Action |
|---|---|
| `k` | Toggle keyboard control on/off |
| `w` / `s` | Forward / backward |
| `a` / `d` | Steer left / right |
| `space` | Stop |
| `b` | Toggle the brake channel |

Speed and steering angle for keyboard driving are set by `keyboard_speed` and `keyboard_steer_ang` in `params.yaml`.

> The MPCC node publishes directly to `/drive`, the same topic the mux uses. Driving manually while the controller is running sends conflicting commands.

You can also place the car anywhere with RViz's **2D Pose Estimate** tool: click on the track and drag in the direction the car should face.


---

## Configuration

<!-- List the knobs people will actually want to turn, and where they are. -->

| What | Where | Notes |
|---|---|---|
| Car and simulator parameters | `ros_ws/src/f1tenth_mpc/params.yaml` | wheelbase, max speed, LiDAR, topics |
| MPCC cost weights | `scripts/MPCC.py` (`weights = [1e-2, 1, 1]`) | [TODO: explain the trade-off each weight controls] |
| Input rate weights | `scripts/MPCC.py` (`R`) | Penalty on changes in the control inputs |
| Prediction horizon | `scripts/MPCC.py` (`Tf = 3`, `N = 45`) | 3 s horizon with 45 shooting nodes, so a sampling time of `Tf/N` ≈ 0.067 s (about 15 Hz) |
| Run duration | `scripts/MPCC.py` (`stop_time = 60`) | The controller stops after this many seconds |
| Track width | `scripts/MPCC.py` (`track.width`) | Width used for the track boundary constraints, in metres |
| Starting pose | `launch/simulator_amcl.launch` (`start_x`, `start_y`, `start_yaw`) | See [Choosing a track](#choosing-a-track) |
| Solver options | `scripts/Controller.py` | SQP with the HPIPM QP solver and an IRK integrator |

---

## Development workflow

`compose.yaml` mounts your local `ros_ws/src` into the container, so the container always runs your current files. What you need to do after an edit depends on what you changed:

| You changed | What to do |
|---|---|
| Python scripts, launch files, `params.yaml`, maps | Restart: `Ctrl+C`, then `docker compose up` |
| C++ (`node/`, `src/`), `msg/`, `CMakeLists.txt` | Rebuild the workspace in the running container: `docker compose exec sim /ros_entrypoint.sh bash -c "cd /home/ros_ws && catkin_make"`, or rebuild the image |
| `package.xml`, `requirements.txt`, `Dockerfile` | Rebuild the image: `docker compose build` |

To run a node by hand in the running container (for example, the controller on its own), use a second terminal:
```bash
docker compose exec sim /ros_entrypoint.sh rosrun f1tenth_mpc MPCC.py
```
`exec` skips the container's entrypoint, so the command is wrapped in `/ros_entrypoint.sh` to source the workspace.

---

## Pinned versions

<!-- This section is what makes the project reproducible. Keep it accurate whenever you change a version. -->

| Component | Version | Why |
|---|---|---|
| Ubuntu | 20.04 (Focal) | Required by ROS Noetic |
| ROS | Noetic | Original development platform (end-of-life May 2025) |
| Python | 3.8 | Ubuntu 20.04 default |
| acados | v0.3.0 |  |
| CasADi | 3.6.4 | Version used to generate the original solvers |
| tera_renderer (`t_renderer`) | 0.0.34 | Version expected by acados v0.3.0 |
| setuptools_scm | 7.1.0 | Newer versions are incompatible with Ubuntu 20.04's setuptools |

---

## Troubleshooting

<!-- Add every problem you hit while building this. If it happened to you, it'll happen to someone else. -->

<!-- **The controller fails early (`acados returned status 4`) and the car stops**
A known limitation of this version of the controller loop:
- progress along the track is integrated from the controller's own plan (`s += v_s * t_samp`) rather than measured from the car's position, so the reference can run ahead of the car;
- the car's pose comes from `/amcl_pose`, which AMCL only publishes after the car has moved about 0.2 m, so the controller often acts on a pose that is several steps old;
- the loop assumes it runs every 0.067 s (about 15 Hz). A busy CPU, mostly RViz rendering in software through WSLg, makes the mismatch worse.

When the gap between the car and the reference grows too large, typically in the first tight corner, the solver fails and the run ends. Running without RViz usually gets further. Fixing the loop is planned for the ROS 2 version (see the [roadmap](#roadmap)). -->

**`Could not connect to archive.ubuntu.com` during the build**
Ubuntu's main package servers are occasionally unreachable. The Dockerfile has an optional `UBUNTU_MIRROR` build argument that switches apt to a mirror. Build the image with it, then start as usual:
```bash
docker build --build-arg UBUNTU_MIRROR=mirrors.edge.kernel.org -t mpcc:dev .
docker compose up
```
Any Ubuntu mirror works. A list of mirrors can be found at [launchpad.net/ubuntu/+archivemirrors](https://launchpad.net/ubuntu/+archivemirrors). Switching between a mirror and the default servers rebuilds the image from the start.

**RViz window doesn't appear**
- Check that WSL2 is installed and up to date (`wsl --update`) 
- Check that the volume paths in `compose.yaml` start with `/run/desktop/...` and that `DISPLAY` is `:0` (with the colon).

**`src/CMakeLists.txt` parse error after cloning on Windows**
This file is a symlink that `catkin_make` creates automatically; it's no longer tracked in git. If you see it, delete `ros_ws/src/CMakeLists.txt` and rebuild.

**`package 'f1tenth_simulator' not found` in the log**
Harmless. The behavior controller still looks for the original simulator package when it writes a collision log, so collision logs aren't saved.

---

## Acknowledgements

- The simulator, mux and behavior controller nodes are adapted from the [UPenn F1TENTH simulator](https://github.com/f1tenth/f1tenth_simulator) (MIT License).
- Optimal control problems are solved with [acados](https://github.com/acados/acados) and modeled with [CasADi](https://web.casadi.org).

---

## License

<!-- (Lesson 9) The repo currently has a GPLv3 LICENSE file, but package.xml says MIT. Decide which you want and make both match.
Either way, the UPenn simulator code is MIT-licensed and its copyright notice must be kept. -->
[TODO: MIT or GPLv3. See the LICENSE file.]
