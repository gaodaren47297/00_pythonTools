#!/usr/bin/env bash
# 下载 YOLO26 ADE20K 语义分割官方权重到本目录
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

download_one() {
  local name="$1"
  local url_gh="https://github.com/ultralytics/assets/releases/download/v8.4.0/${name}"
  local mirrors=(
    "$url_gh"
    "https://ghfast.top/${url_gh}"
    "https://mirror.ghproxy.com/${url_gh}"
  )
  if [[ -f "$name" ]]; then
    local sz
    sz=$(stat -c%s "$name" 2>/dev/null || echo 0)
    if [[ "$sz" -gt 1000000 ]]; then
      echo "skip existing $name ($sz bytes)"
      return 0
    fi
  fi
  for u in "${mirrors[@]}"; do
    echo "TRY $name <- $u"
    if curl -L --connect-timeout 20 --max-time 300 --fail -o "${name}.partial" "$u"; then
      local sz
      sz=$(stat -c%s "${name}.partial" 2>/dev/null || echo 0)
      if [[ "$sz" -gt 1000000 ]]; then
        mv "${name}.partial" "$name"
        echo "OK $name ($sz bytes)"
        return 0
      fi
      rm -f "${name}.partial"
    fi
  done
  echo "FAIL $name"
  return 1
}

download_one yolo26m-sem-ade20k.pt
download_one yolo26n-sem-ade20k.pt
ls -lh "$DIR"/*.pt
echo "done."
