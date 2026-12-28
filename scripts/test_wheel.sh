#!/bin/bash
# Test a built wheel package with the 2.0 Python API.
#
# pip selects the wheel in wheelhouse/ compatible with the test interpreter;
# the traj-dist-rs install is restricted to the local wheelhouse (no index or
# network lookup). Override PYTHON to choose the interpreter and WHEELHOUSE to
# point at a wheel directory outside the project root.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CALLER_PWD="$(pwd)"

echo "==================================="
echo "测试 traj-dist-rs wheel 包"
echo "==================================="

if [ -n "${WHEELHOUSE:-}" ]; then
    case "$WHEELHOUSE" in
        /*) ;;
        *) WHEELHOUSE="$CALLER_PWD/$WHEELHOUSE" ;;
    esac
else
    WHEELHOUSE="$PROJECT_ROOT/wheelhouse"
fi

if [ -n "${PYTHON:-}" ]; then
    if [ -x "$PYTHON" ]; then
        case "$PYTHON" in
            /*) ;;
            *) PYTHON="$CALLER_PWD/$PYTHON" ;;
        esac
    elif command -v "$PYTHON" > /dev/null 2>&1; then
        PYTHON="$(command -v "$PYTHON")"
    else
        echo "错误: 指定的 PYTHON 不可执行或不在 PATH 中: $PYTHON" >&2
        exit 1
    fi
elif command -v python3 > /dev/null 2>&1; then
    PYTHON=python3
elif command -v python > /dev/null 2>&1; then
    PYTHON=python
else
    echo "错误: 未找到 Python" >&2
    exit 1
fi

cd "$PROJECT_ROOT"

# 检查 wheelhouse 目录是否存在
if [ ! -d "$WHEELHOUSE" ]; then
    echo "错误: wheelhouse 目录不存在: $WHEELHOUSE"
    echo "请先运行构建脚本: bash scripts/build_wheels.sh"
    exit 1
fi

# 检查是否有 wheel 包（Bash 3.2 兼容，不使用 mapfile/数组展开）
WHEEL_COUNT=0
for wheel in "$WHEELHOUSE"/*.whl; do
    if [ -e "$wheel" ]; then
        WHEEL_COUNT=$((WHEEL_COUNT + 1))
    fi
done
if [ "$WHEEL_COUNT" -eq 0 ]; then
    echo "错误: wheelhouse 目录中没有 wheel 包: $WHEELHOUSE"
    exit 1
fi

echo "找到以下 wheel 包:"
ls -lh "$WHEELHOUSE"/*.whl
echo ""

echo "测试解释器: $("$PYTHON" --version 2>&1)"
echo ""

# 创建临时虚拟环境（位于系统临时目录，退出时清理）
TEST_ENV="$(mktemp -d "${TMPDIR:-/tmp}/traj-dist-rs-wheel-test.XXXXXX")"
cleanup() {
    rm -rf "$TEST_ENV"
}
trap cleanup EXIT
echo "创建临时虚拟环境: $TEST_ENV"

"$PYTHON" -m venv "$TEST_ENV"

echo ""
echo "安装运行时依赖 numpy..."
# 先满足 wheel 的 numpy 依赖（可使用本机缓存/索引，以便下面的
# --no-index 本地 wheel 安装无需访问网络）。
"$TEST_ENV/bin/python" -m pip install --quiet --disable-pip-version-check "numpy>=1.21.6"

echo ""
echo "从本地 wheelhouse 安装兼容 wheel 包（无网络/无索引）..."
"$TEST_ENV/bin/python" -m pip install --disable-pip-version-check \
    --no-index --no-cache-dir --find-links "$WHEELHOUSE" traj-dist-rs

echo ""
echo "已安装包信息:"
"$TEST_ENV/bin/python" -m pip show traj-dist-rs | grep -E '^(Name|Version|Location):'

echo ""
echo "运行导入测试..."
"$TEST_ENV/bin/python" - <<'PY'
import pathlib
import traj_dist_rs

print(f"✓ 导入成功: {pathlib.Path(traj_dist_rs.__file__).resolve()}")
PY

echo ""
echo "运行简单功能测试..."
"$TEST_ENV/bin/python" - <<'PY'
import numpy as np
import traj_dist_rs

# DTW returns DpResult; coordinate calls take keyword-only distance_type.
t1 = np.array([[0.0, 0.0], [1.0, 1.0]])
t2 = np.array([[0.0, 1.0], [1.0, 0.0]])
result = traj_dist_rs.dtw(t1, t2, distance_type="euclidean")
assert result.distance >= 0.0
print(f"✓ DTW 距离: {result.distance}")

# Spherical coordinates are [longitude, latitude] in degrees.
geo_t1 = np.array([[-122.4194, 37.7749], [-122.2711, 37.8044]])
geo_t2 = np.array([[-122.4094, 37.7849], [-122.3811, 37.7944]])
distance_m = traj_dist_rs.sspd(geo_t1, geo_t2, distance_type="spherical")
assert np.isfinite(distance_m) and distance_m >= 0.0
print(f"✓ SSPD 球面距离: {distance_m:.3f} m ({distance_m / 1000:.3f} km)")

print("✓ 所有测试通过")
PY

echo ""
echo "==================================="
echo "测试完成！"
echo "==================================="
echo "wheel 包测试成功！"
