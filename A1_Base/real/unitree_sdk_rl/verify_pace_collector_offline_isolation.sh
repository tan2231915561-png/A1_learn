#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -x "$1" ]]; then
  echo "usage: $0 /path/to/pace_collector_offline_check" >&2
  exit 2
fi

binary="$1"
trace_file="$(mktemp)"
trap 'rm -f "$trace_file"' EXIT

if ldd "$binary" | grep -Eiq 'unitree|udp|boost_(system|thread)'; then
  echo "forbidden dynamic dependency" >&2
  exit 1
fi

while IFS= read -r library; do
  case "$library" in
    libstdc++.so.6|libm.so.6|libgcc_s.so.1|libc.so.6) ;;
    *)
      echo "unexpected NEEDED library: $library" >&2
      exit 1
      ;;
  esac
done < <(readelf -d "$binary" |
         sed -n 's/.*Shared library: \[\([^]]*\)\].*/\1/p')

if nm -u "$binary" |
    grep -Eiq 'unitree|udp|(^|[^[:alnum:]_])(socket|send|sendto|sendmsg|sendmmsg|recv|recvfrom|recvmsg|recvmmsg|getaddrinfo|connect|bind|listen|accept|accept4)(@|$)'; then
  echo "forbidden SDK or network symbol" >&2
  exit 1
fi

if nm -a "$binary" |
    grep -Ei 'unitree|udp|(^|[^[:alnum:]_])(socket|send|sendto|sendmsg|sendmmsg|recv|recvfrom|recvmsg|recvmmsg|getaddrinfo|connect|bind|listen|accept|accept4)(@|$)' |
    grep -Eiv 'pace_to_unitree|kPaceToUnitreeMotorIndices' |
    grep -q .; then
  echo "forbidden statically linked SDK or network symbol" >&2
  exit 1
fi

strace -f -e trace=network -o "$trace_file" \
  "$binary" --stress-seconds 30 >/dev/null
if grep -Ev '^([0-9]+ +)?\+\+\+ exited with 0 \+\+\+$' "$trace_file" |
    grep -q .; then
  echo "network syscall observed" >&2
  cat "$trace_file" >&2
  exit 1
fi

echo "pace_collector_offline_isolation passed"
