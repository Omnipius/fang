## Summary

Describe what changed and why.

## Type of Change

- [ ] Bug fix
- [ ] New feature or UI improvement
- [ ] Firmware (`firmware/esp32_bridge/` or `firmware/esphome/`)
- [ ] Documentation (`docs/`, `README.md`, `vacra/DOCS.md`)
- [ ] Refactor / tests / CI

## Checklist

- [ ] `python scripts/bundle_vacra_bridge.py --check` passes (if firmware parts were edited, regenerate `vacra_bridge.h`)
- [ ] Python tests pass (`PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p "test_*.py"` from `vacra/`)
- [ ] JavaScript UI tests pass (`node --test tests/test_ui_app.mjs` from `vacra/`)
- [ ] Quality gates respected: `CC <= 5`, `Python COG <= 5`, `JS COG <= 6`, `<= 500` lines/file under `vacra/app/` and `vacra/tests/`
- [ ] Semantic and functional naming used everywhere (no version, wave, pass, review, or ticket tokens)
- [ ] `mkdocs build --strict` passes if documentation files or `mkdocs.yml` changed
- [ ] Zero tracked `.pyc` files and no secrets or credentials included
