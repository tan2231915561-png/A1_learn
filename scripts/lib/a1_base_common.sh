#!/usr/bin/env bash
set -Eeo pipefail

A1_BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ -f "${A1_BASE_DIR}/config/a1_base.env" ]]; then
    # shellcheck disable=SC1091
    source "${A1_BASE_DIR}/config/a1_base.env"
fi

export PATH=/opt/ros/noetic/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

a1_source_ros()
{
    source /opt/ros/noetic/setup.bash
}

a1_source_ws()
{
    a1_source_ros
    source "${A1_NOETIC_WS}/devel/setup.bash"
}

a1_log_dir()
{
    local name="$1"
    local dir="${A1_BASE_LOG_DIR}/${name}"
    mkdir -p "${dir}"
    echo "${dir}"
}

a1_require_executable()
{
    local path="$1"
    if [[ ! -x "${path}" ]]; then
        echo "Missing executable: ${path}" >&2
        echo "Build the matching target first." >&2
        return 1
    fi
}

a1_print_header()
{
    echo
    echo "== $* =="
}

