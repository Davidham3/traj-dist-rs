#!/bin/bash
# Test a built wheel package with the 2.0 Python API.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

echo "==================================="
echo "测试 traj-dist-rs wheel 包"
echo "==================================="

# 检查 wheelhouse 目录是否存在
if [ ! -d "wheelhouse" ]; then
    echo "错误: wheelhouse 目录不存在"
    echo "请先运行构建脚本: bash scripts/build_wheels.sh"
    exit 1
fi

# 检查是否有 wheel 包
mapfile -t WHEEL_FILES < <(find wheelhouse -maxdepth 1 -name "*.whl" | sort)
if [ "${#WHEEL_FILES[@]}" -eq 0 ]; then
    echo "错误: wheelhouse 目录中没有 wheel 包"
    exit 1
fi

echo "找到以下 wheel 包:"
ls -lh "${WHEEL_FILES[@]}"
echo ""

# 获取第一个 wheel 包用于测试
FIRST_WHEEL="${WHEEL_FILES[0]}"
echo "测试 wheel 包: $FIRST_WHEEL"
echo ""

# 检测 Python 版本
if command -v python3 > /dev/null 2>&1; then
    PYTHON=python3
elif command -v python > /dev/null 2>&1; then
    PYTHON=python
else
    echo "错误: 未找到 Python"
    exit 1
fi

# 创建临时虚拟环境（位于系统临时目录，退出时清理）
TEST_ENV="$(mktemp -d "${TMPDIR:-/tmp}/traj-dist-rs-wheel-test.XXXXXX")"
cleanup() {
    rm -rf "$TEST_ENV"
}
trap cleanup EXIT
echo "创建临时虚拟环境: $TEST_ENV"

"$PYTHON" -m venv "$TEST_ENV"

echo ""
echo "安装 wheel 包..."
"$TEST_ENV/bin/python" -m pip install --quiet "$FIRST_WHEEL"

echo ""
echo "运行导入测试..."
"$TEST_ENV/bin/python" -c 'import traj_dist_rs; print("✓ 导入成功")'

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
