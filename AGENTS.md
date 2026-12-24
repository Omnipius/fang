# Repository Quality Standards (`neato_nav2`)

- **Cyclomatic complexity ceiling (hard gate):** **`CC <= 10`** (`MAX_CC = 10` in `neato_nav2/tests/test_code_quality.py`).
- **Cyclomatic complexity target:** **`CC <= 5`** (`TARGET_CC = 5`) for all new and refactored functions.
- **File length limit (hard gate):** **`<= 500` lines** for every `.py` file under `neato_nav2/app/` and `neato_nav2/tests/` (`<= 1000` lines outside those directories).
- **Hygiene:** Zero tracked `.pyc` files (run Python with `PYTHONDONTWRITEBYTECODE=1`) and zero hardcoded version assertions in tests.
- **Reviews:** Fix all blocking and non-blocking findings from adversarial code reviews before committing/deploying.
