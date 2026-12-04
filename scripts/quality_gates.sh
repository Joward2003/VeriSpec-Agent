#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
python_bin="${SPECAUDIT_PYTHON:-$project_root/.venv/bin/python}"

if [[ ! -x "$python_bin" ]]; then
    printf '%s\n' '找不到项目 Python。请先按 QUALITY_GATES.md 初始化测试环境。' >&2
    exit 1
fi

printf '\n%s\n' '第 1 关 | Ruff'
"$python_bin" -m ruff check .

printf '\n%s\n' '第 1 关 | mypy'
"$python_bin" -m mypy

printf '\n%s\n' '第 2–5 关 | 冒烟、单元、护栏、回归及 core 覆盖率'
"$python_bin" -m pytest tests \
    --cov=core --cov-branch --cov-report=term-missing --cov-fail-under=80

printf '\n%s\n' 'PASS | 五道质量关卡全部通过'
