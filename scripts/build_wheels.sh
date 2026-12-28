#!/bin/bash
# Build wheel packages locally with cibuildwheel.
# Covers CPython 3.10-3.14 plus free-threaded cp314t, excluding musllinux.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

if [ ! -f "Cargo.toml" ] || [ ! -f "pyproject.toml" ]; then
    echo "错误: 请在 traj-dist-rs 项目根目录运行此脚本" >&2
    exit 1
fi

# Keep in sync with .github/workflows/build-wheels-reusable.yml.
# The [uv] extra provides uv for pyproject.toml's build-frontend = "build[uv]"
# on macOS/Windows; Linux manylinux images provide uv inside the container.
CIBW_VERSION="3.3.1"
CIBW_PACKAGE="cibuildwheel[uv]==${CIBW_VERSION}"

echo "==================================="
echo "本地构建 traj-dist-rs wheel 包"
echo "==================================="
echo "cibuildwheel 包: ${CIBW_PACKAGE}"

# 检查是否安装了 cibuildwheel
if ! command -v cibuildwheel > /dev/null 2>&1; then
    echo "cibuildwheel 未安装，正在安装 ${CIBW_PACKAGE}..."
    if command -v python3 > /dev/null 2>&1 && python3 -m pip --version > /dev/null 2>&1; then
        python3 -m pip install "${CIBW_PACKAGE}"
    elif command -v pip > /dev/null 2>&1; then
        pip install "${CIBW_PACKAGE}"
    else
        echo "错误: 未找到 pip 或 python3，无法安装 ${CIBW_PACKAGE}" >&2
        exit 1
    fi
fi

# 检测当前操作系统和架构
OS="$(uname -s)"
MACHINE_ARCH="$(uname -m)"
case "${OS}" in
    Linux*)
        PLATFORM=linux
        case "${MACHINE_ARCH}" in
            aarch64|arm64)
                ARCHS=aarch64
                ;;
            *)
                ARCHS=x86_64
                ;;
        esac
        ;;
    Darwin*)
        PLATFORM=macos
        case "${MACHINE_ARCH}" in
            arm64)
                ARCHS=arm64
                ;;
            *)
                ARCHS=x86_64
                ;;
        esac
        ;;
    *)
        echo "错误: 不支持的操作系统 ${OS}"
        echo "Linux 和 macOS 支持 cibuildwheel 本地构建"
        echo "Windows 用户请在 GitHub Actions 中构建"
        exit 1
        ;;
esac

echo "当前操作系统: ${OS} (${MACHINE_ARCH})"
echo "平台: ${PLATFORM}"
echo "架构: ${ARCHS}"

# Linux 本地构建使用 Docker 容器；macOS 使用本机工具链。
if [ "${PLATFORM}" = "linux" ]; then
    if ! command -v docker > /dev/null 2>&1 || ! docker info > /dev/null 2>&1; then
        echo "错误: Docker 未运行或未安装" >&2
        echo "请先启动 Docker 服务" >&2
        echo "" >&2
        echo "Linux: sudo systemctl start docker" >&2
        exit 1
    fi
fi

# CPython 3.10-3.14, including the free-threaded cp314t build.
# musllinux is excluded (glibc Linux wheels only), matching pyproject.toml and CI.
PYTHON_VERSIONS="cp310-* cp311-* cp312-* cp313-* cp314-* cp314t-*"
WHEEL_SKIP="*musllinux* cp315*"

echo "Python 版本: ${PYTHON_VERSIONS}"
echo "跳过: ${WHEEL_SKIP}"
echo ""

# 清理旧的 wheel 包
if [ -d "wheelhouse" ]; then
    echo "清理旧的 wheel 包..."
    rm -rf wheelhouse
fi

# 构建 wheel 包。cibuildwheel 通过 CIBW_BUILD/CIBW_SKIP 环境变量选择构建目标。
echo "开始构建 wheel 包..."
echo "这可能需要几分钟时间，请耐心等待..."
echo ""

CIBW_BUILD="${PYTHON_VERSIONS}" CIBW_SKIP="${WHEEL_SKIP}" \
    cibuildwheel \
    --platform "${PLATFORM}" \
    --archs "${ARCHS}" \
    --output-dir wheelhouse

echo ""
echo "==================================="
echo "构建完成！"
echo "==================================="
echo "wheel 包已保存在 wheelhouse/ 目录"

# 列出生成的 wheel 包
ls -lh wheelhouse/

echo ""
echo "测试 wheel 包:"
echo "  bash scripts/test_wheel.sh"
