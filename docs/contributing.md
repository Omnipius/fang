# Contributing to Vac'Ra

Thank you for helping improve **Vac'Ra**! Whether you are adding a vacuum model preset, refining coverage planning, fixing a mobile UI glitch, or wiring up a new board or rooted-vacuum shim, this guide covers everything needed to get changes merged cleanly.

## Local Development Setup

### Prerequisites

- **Python 3.11+**
- **Node.js 20+** (CI runs Node 22)
- **Git**

### Install Dependencies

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

## Editing ESP32 Firmware

**Never edit `firmware/esp32_bridge/vacra_bridge.h` directly.** Always edit the modular headers under `firmware/esp32_bridge/parts/*.h`, then regenerate and verify the bundle:

```bash
python scripts/bundle_vacra_bridge.py
python scripts/bundle_vacra_bridge.py --check
```

## Running Tests, Coverage & Docs Build

From `vacra/`:

```bash
PYTHONDONTWRITEBYTECODE=1 coverage erase
PYTHONDONTWRITEBYTECODE=1 coverage run --branch --source=app -m unittest discover -s tests -p "test_*.py"
coverage xml -o coverage.xml

npx --yes c8 --reporter=lcov --reporter=text-summary --reports-dir=coverage-js --all --include="app/static/**/*.js" node --test tests/test_ui_app.mjs
cp coverage-js/lcov.info lcov.info
```

From the repository root:

```bash
mkdocs build --strict
```

## Code Quality Gates

Automated checks in `vacra/tests/test_code_quality.py` enforce:

- **Cyclomatic complexity:** `CC <= 5` (`MAX_CC = 5`) for every Python function in `vacra/`.
- **Cognitive complexity:** Python `COG <= 5`, JavaScript (`app.js`) `COG <= 6`.
- **File length:** `<= 500` lines for every `.py` file under `vacra/app/` and `vacra/tests/` (`<= 1000` outside).
- **Semantic & functional naming:** Never name files, classes, functions, tests, or comments after version numbers, waves, passes, iterations, sprints, reviews, tickets, or PR numbers.
- **No tracked bytecode:** Run Python with `PYTHONDONTWRITEBYTECODE=1`.
- **No hardcoded version assertions in tests:** Never assert literal `0.0.1-alpha.*` strings.
- **Firmware bundle sync:** `vacra_bridge.h` must always match `scripts/bundle_vacra_bridge.py`.
- **DOM safety in Web UI:** Build elements and inline SVGs via DOM APIs (`createElement`, `createElementNS`, `textContent`) rather than `innerHTML`.

## SonarQube (Local & CI)

The `sonarqube` job in [`.github/workflows/ci.yml`](https://github.com/Omnipius/vacra/blob/main/.github/workflows/ci.yml) runs automatically after `test` when SonarQube secrets are configured (and skips cleanly on forks without secrets).

To connect your **local Docker SonarQube** instance to GitHub Actions (**Settings → Secrets and variables → Actions**):

1. Add **Secret** `SONAR_TOKEN` (project analysis token).
2. Add **Variable** (or Secret) `SONAR_HOST_URL` (e.g., `http://localhost:9000` for a self-hosted runner on the same machine, or your HTTPS tunnel URL).
3. Add **Variable** `SONAR_RUNNER` set to `self-hosted` if SonarQube is only reachable on your local network.

## Adding a Vacuum Model Preset

1. Add an entry to `VACUUM_MODEL_PRESETS` in `vacra/app/robot_profiles.py` with measured `chassis_shape`, `kinematics`, and default `tuning`.
2. Add unit tests covering preset loading, shape transition, and tuning defaults.
3. Update the compatibility tables in [Hardware Installation](installation/hardware.md) and [Multi-Floor & Multi-Robot](user-guide/multi-floor-and-robots.md).

## Adding a Rooted-Vacuum Hardware Shim

Any executable speaking newline-delimited JSON on stdin/stdout works with `--hw-cmd`. See [`firmware/rooted_vacuum_bridge/README.md`](https://github.com/Omnipius/vacra/blob/main/firmware/rooted_vacuum_bridge/README.md) and test with `--adapter sim` first.
