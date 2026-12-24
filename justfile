# The task runner. `just ci` runs every step of .github/workflows/python.yml; keep the two in sync.

# List recipes.
default:
    @just --list

# Every CI step, in order.
ci: sync lint fmt test

# Install the locked dependencies. GMT isn't needed: only `memsnav preprocess --getmaps` uses it.
sync:
    uv sync --frozen

# ruff: lint.
lint:
    uv run ruff check

# ruff: check formatting.
fmt:
    uv run ruff format --check

# Apply formatting (not a CI step; the fix for a failing `fmt`).
fmt-fix:
    uv run ruff format

# pytest
test:
    uv run pytest -q
