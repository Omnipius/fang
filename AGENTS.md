# Repository Quality Standards (`cordysweeps`)

- **Cyclomatic complexity ceiling (hard gate):** **`CC <= 5`** (`MAX_CC = 5` in `cordysweeps/tests/test_code_quality.py`).
- **Cognitive complexity ceiling (hard gate):** **`Python COG <= 5`**, **`JS COG <= 6`** (`MAX_COG = 5`, `MAX_JS_COG = 6`).
- **File length limit (hard gate):** **`<= 500` lines** for every `.py` file under `cordysweeps/app/` and `cordysweeps/tests/` (`<= 1000` lines outside those directories).
- **Semantic & functional naming:** Never name files, classes, functions, tests, or comments after versions, waves, passes, iterations, sprints, reviews, or tickets (`test_semantic_test_naming`).
- **Firmware bundle sync:** Edit parts under `firmware/esp32_bridge/parts/*.h` and regenerate `firmware/esp32_bridge/cordysweeps_bridge.h` via `scripts/bundle_cordysweeps_bridge.py`.
- **Hygiene:** Zero tracked `.pyc` files (run Python with `PYTHONDONTWRITEBYTECODE=1`) and zero hardcoded version assertions in tests.
- **Reviews:** Fix all blocking and non-blocking findings from adversarial code reviews before committing/deploying.
