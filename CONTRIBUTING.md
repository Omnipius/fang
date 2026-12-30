# Contributing to Vac'Ra

Thank you for helping improve **Vac'Ra**! Whether you are adding a vacuum model preset, refining coverage planning, fixing a mobile UI glitch, or wiring up a new board or rooted-vacuum shim, this guide covers everything needed to get changes merged cleanly.

## Local Development Setup

### Prerequisites

- **Python 3.11+**
- **Node.js 20+** (CI runs Node 22)
- **Git**

### Install Development Dependencies

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install numpy pillow scipy PyYAML coverage mkdocs-material
```

No global `npm install` is required — `test_ui_app.mjs` uses Node's built-in test runner (`node --test`), and coverage runs via `npx --yes c8`.

## Repository Layout

| Path | Purpose |
|---|---|
| `vacra/app/` | Python add-on backend, ROS 2/Nav2 driver, coverage planner, MQTT bridge, and `static/` Web UI |
| `vacra/tests/` | Python `unittest` suite, code-quality gates (`test_code_quality.py`), and `test_ui_app.mjs` |
| `firmware/esp32_bridge/parts/` | Modular C++ source headers for the ESP32 bridge |
| `firmware/esp32_bridge/vacra_bridge.h` | **Generated** single-file header bundled from `parts/*.h` |
| `firmware/esphome/` | Standalone ESPHome template (`vacra-neato.yaml`) and board presets (`boards/*.yaml`) |
| `firmware/rooted_vacuum_bridge/` | Zero-dependency Python 3 TCP:9100 bridge daemon for rooted Linux vacuums |
| `scripts/bundle_vacra_bridge.py` | Deterministic bundler and byte-for-byte checker for `vacra_bridge.h` |
| `docs/` & `mkdocs.yml` | GitHub Pages documentation (Material for MkDocs) |

## Editing ESP32 Firmware

**Never edit `firmware/esp32_bridge/vacra_bridge.h` directly.** Always edit the modular headers under `firmware/esp32_bridge/parts/*.h`, then regenerate and verify the bundle:

```bash
python scripts/bundle_vacra_bridge.py
python scripts/bundle_vacra_bridge.py --check
```

`vacra/tests/test_code_quality.py` enforces that the bundle matches `parts/*.h`.

## Running Tests & Coverage

Run the Python test suite with branch coverage from `vacra/`:

```bash
cd vacra
PYTHONDONTWRITEBYTECODE=1 coverage erase
PYTHONDONTWRITEBYTECODE=1 coverage run --branch --source=app -m unittest discover -s tests -p "test_*.py"
coverage xml -o coverage.xml
```

Run the JavaScript UI test suite with `c8` coverage from `vacra/`:

```bash
cd vacra
npx --yes c8 --reporter=lcov --reporter=text-summary --reports-dir=coverage-js --all --include="app/static/**/*.js" node --test tests/test_ui_app.mjs
cp coverage-js/lcov.info lcov.info
```

Build the documentation strictly from the repository root:

```bash
mkdocs build --strict
```

Clean up transient artifacts (`.coverage`, `vacra/coverage.xml`, `vacra/lcov.info`, `vacra/coverage-js/`, `site/`) before committing (all are listed in `.gitignore`).

## Code Quality Gates

Automated checks in `vacra/tests/test_code_quality.py` and CI enforce strict ceilings:

- **Cyclomatic complexity:** `CC <= 5` (`MAX_CC = 5`) for every Python function in `vacra/`.
- **Cognitive complexity:**
  - Python: `COG <= 5` (`MAX_COG = 5`).
  - JavaScript (`vacra/app/static/app.js`): `COG <= 6` (`MAX_JS_COG = 6`).
- **File length:**
  - `<= 500` lines for every `.py` file under `vacra/app/` and `vacra/tests/`.
  - `<= 1000` lines for `.py` files outside those directories.
- **Semantic & functional naming:** Name files, modules, classes, functions, tests, and comments after the subsystem or behavior they implement — never after version numbers, waves, passes, iterations, sprints, reviews, tickets, or PR numbers.
- **No tracked bytecode:** Run Python with `PYTHONDONTWRITEBYTECODE=1`; zero `.pyc` files may be tracked in Git.
- **No hardcoded version assertions in tests:** Tests must not assert literal `0.0.1-alpha.*` strings.
- **Firmware bundle sync:** `vacra_bridge.h` must always match `scripts/bundle_vacra_bridge.py`.
- **DOM safety in Web UI:** Avoid `innerHTML`; construct UI nodes and inline SVGs via DOM APIs (`document.createElement`, `document.createElementNS`, `textContent`).

## SonarQube (Local & GitHub Actions CI)

Vac'Ra uses [`sonar-project.properties`](./sonar-project.properties) for static analysis and coverage tracking (`vacra/coverage.xml` and `vacra/lcov.info`).

### Running SonarQube Locally

If you run a local SonarQube Docker container on `http://localhost:9000`:

1. Generate `vacra/coverage.xml` (branch coverage) and `vacra/lcov.info` as shown above.
2. When scanning from a Dockerized `sonar-scanner-cli` mounting the repo at `/usr/src`, ensure the `<source>` tag in `vacra/coverage.xml` matches `/usr/src/vacra`.
3. Pass an ephemeral analysis token via `SONAR_TOKEN` (never commit tokens or write them to `sonar-project.properties`).
4. Target zero bugs, zero vulnerabilities, zero code smells, zero security hotspots, and `0.0%` duplicated lines.

### Enabling Your Local SonarQube in GitHub Actions CI

The `sonarqube` job in [`.github/workflows/ci.yml`](./.github/workflows/ci.yml) runs automatically after `test` passes whenever SonarQube secrets/variables are configured (and skips cleanly on forks without secrets).

In your GitHub repository **Settings → Secrets and variables → Actions**:

1. Add **Secret** `SONAR_TOKEN` (a project analysis token from your SonarQube instance).
2. Add **Variable** (or Secret) `SONAR_HOST_URL` — e.g. `http://localhost:9000` when using a self-hosted runner on the same host, or your private HTTPS URL / tunnel if using GitHub-hosted runners.
3. Add **Variable** `SONAR_RUNNER` set to `self-hosted` if your SonarQube server is only reachable on your local network (install a GitHub Actions self-hosted runner on that machine). Leave `SONAR_RUNNER` unset for publicly reachable SonarQube / SonarCloud instances.

## Adding a New Vacuum Model Preset

1. Add an entry to `VACUUM_MODEL_PRESETS` in `vacra/app/robot_profiles.py` with measured `chassis_shape` (`d_shape`, `round`, or `rect`), `kinematics`, and default `tuning`.
2. Verify any new backend behavior stays within `CommonRobotBackend` (`esp32_bridge` or `ros2_cmd_vel`).
3. Add functional unit tests covering preset loading, shape transition, and tuning defaults.
4. Update the compatibility table in `docs/installation/hardware.md` and `docs/installation/configuration.md`.

## Adding a Rooted-Vacuum Hardware Shim

The rooted-vacuum bridge (`firmware/rooted_vacuum_bridge/`) accepts any executable speaking newline-delimited JSON on stdin/stdout via `--hw-cmd`. See [`firmware/rooted_vacuum_bridge/README.md`](./firmware/rooted_vacuum_bridge/README.md) for the exact command and telemetry schema, and test first with `--adapter sim`.

## Pull Request Checklist

- [ ] Focused, logically grouped changes following repository conventions
- [ ] All Python, JS, bundle, complexity, and `mkdocs build --strict` checks pass
- [ ] Documentation updated if user-facing options, UI controls, or wiring change
- [ ] PR template filled out cleanly (include hardware test notes when touching motion/firmware)
