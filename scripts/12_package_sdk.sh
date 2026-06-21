#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_BASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${A1_BASE_ROOT}/.." && pwd)"
DIST_DIR="${A1_BASE_ROOT}/dist"
PACKAGE_NAME="A1_Base_sdk"
PACKAGE_DIR="${DIST_DIR}/${PACKAGE_NAME}"
PACKAGE_TGZ="${DIST_DIR}/${PACKAGE_NAME}.tar.gz"

rm -rf "${PACKAGE_DIR}" "${PACKAGE_TGZ}"
mkdir -p "${PACKAGE_DIR}"

copy_dir() {
  local src="$1"
  local dst="$2"
  mkdir -p "$(dirname "${dst}")"
  rsync -a \
    --exclude 'build/' \
    --exclude 'dist/' \
    --exclude 'logs/*' \
    --exclude 'superpowers/' \
    --exclude '__pycache__/' \
    "${src}" "${dst}"
}

copy_dir "${A1_BASE_ROOT}/core/" "${PACKAGE_DIR}/core/"
copy_dir "${A1_BASE_ROOT}/sdk/" "${PACKAGE_DIR}/sdk/"
copy_dir "${A1_BASE_ROOT}/standard/" "${PACKAGE_DIR}/standard/"
copy_dir "${A1_BASE_ROOT}/conformance/" "${PACKAGE_DIR}/conformance/"
copy_dir "${A1_BASE_ROOT}/docs/" "${PACKAGE_DIR}/docs/"
copy_dir "${A1_BASE_ROOT}/examples/" "${PACKAGE_DIR}/examples/"
copy_dir "${A1_BASE_ROOT}/scripts/" "${PACKAGE_DIR}/scripts/"
copy_dir "${A1_BASE_ROOT}/config/" "${PACKAGE_DIR}/config/"
copy_dir "${A1_BASE_ROOT}/src_manifest/" "${PACKAGE_DIR}/src_manifest/"
cp "${A1_BASE_ROOT}/README.md" "${PACKAGE_DIR}/README.md"
cp "${A1_BASE_ROOT}/.gitignore" "${PACKAGE_DIR}/.gitignore"
cp "${A1_BASE_ROOT}/VERSION" "${PACKAGE_DIR}/VERSION"
cp "${A1_BASE_ROOT}/CHANGELOG.md" "${PACKAGE_DIR}/CHANGELOG.md"
cp "${A1_BASE_ROOT}/LICENSE" "${PACKAGE_DIR}/LICENSE"

UNITREE_TOOLS_DIR="${PACKAGE_DIR}/src_manifest/unitree_guide_tools"
mkdir -p "${UNITREE_TOOLS_DIR}"
for tool_src in \
  a1_sensor_snapshot_real_demo.cpp \
  a1_standup_trot_real_probe.cpp
do
  if [[ -f "${PROJECT_ROOT}/noetic_ws/src/unitree_guide/unitree_guide/src/tools/${tool_src}" ]]; then
    cp "${PROJECT_ROOT}/noetic_ws/src/unitree_guide/unitree_guide/src/tools/${tool_src}" \
       "${UNITREE_TOOLS_DIR}/${tool_src}"
  fi
done
cat > "${UNITREE_TOOLS_DIR}/README.md" <<'EOF'
# unitree_guide adapter 工具补丁

本目录包含 A1 真机 Unitree/ROS backend adapter 示例源码。它们不是 A1_Base 标准层、core 层或默认 SDK 层依赖。

包含：

```text
a1_sensor_snapshot_real_demo.cpp   只读传感器快照 demo
a1_standup_trot_real_probe.cpp     低层 MotorCmd 起身 + 原地对角踏步 demo
```

安装到已有 `unitree_guide` 工程：

```bash
cp src_manifest/unitree_guide_tools/*.cpp \
  /path/to/noetic_ws/src/unitree_guide/unitree_guide/src/tools/
```

然后在下面文件的 `REAL_ROBOT` 工具列表中加入所需工具 target：

```text
noetic_ws/src/unitree_guide/unitree_guide/CMakeLists.txt
```

使用与 `a1_height_sine_damping_real_probe` 相同的 CMake 结构。例如：

```cmake
elseif(${tool_target} STREQUAL "a1_standup_trot_real_probe")
    add_executable(${tool_target}
        src/tools/a1_standup_trot_real_probe.cpp
        src/common/unitreeLeg.cpp
        src/common/unitreeRobot.cpp
    )
    target_include_directories(${tool_target} PRIVATE include)
```

重新构建：

```bash
bash scripts/02_build_real.sh
```
EOF

cat > "${PACKAGE_DIR}/PACKAGE_README.md" <<'EOF'
# A1_Base SDK 包

版本定位：`v0.1-alpha / developer preview`。

这是仿真到真机一致性开发基础设施，不是完整运动控制器。

先读：

```text
README.md
docs/INTERFACES.md
docs/MUJOCO_QUICKSTART.md
docs/REAL_A1_QUICKSTART.md
standard/README.md
conformance/README.md
```

快速检查：

```bash
bash scripts/00_build_core.sh
bash scripts/11_build_sdk.sh
python3 conformance/check_golden_vectors.py --golden conformance/golden_vectors.json
```

MuJoCo 示例：

```bash
bash scripts/15_setup_mujoco_venv.sh
source .venv-mujoco/bin/activate
bash scripts/14_run_mujoco_example.sh --walk-sec 3.0 --min-distance 0.01
bash scripts/18_run_mujoco_standup_trot.sh
```

可选 RealSense 示例需要 `librealsense2`：

```bash
A1_BASE_SDK_BUILD_REALSENSE=ON bash scripts/11_build_sdk.sh
```

只有显式请求时才运行相机硬件 demo：

```bash
A1_BASE_SDK_BUILD_REALSENSE=ON A1_BASE_RUN_REALSENSE_DEMOS=ON bash scripts/11_build_sdk.sh
```

外部 ROS/Unitree 源码依赖见：

```text
src_manifest/REQUIRED_TOOLS.md
```

实现用户平台适配层并做仿真/真机对齐时，参考：

```text
standard/A1_BASE_STANDARD_v0_1.md
conformance/backend_conformance_checklist.md
conformance/backend_mapping_template.json
conformance/golden_vectors.json
```

真机执行不是第一步。先按下面文档检查：

```text
docs/REAL_A1_QUICKSTART.md
```

真机 standup/trot 是低层位置控制示例，不是生产级步态控制器。
EOF

(
  cd "${DIST_DIR}"
  tar -czf "${PACKAGE_TGZ}" "${PACKAGE_NAME}"
)

echo "package: ${PACKAGE_TGZ}"
echo "source root: ${PROJECT_ROOT}"
