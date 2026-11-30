#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$(uname -s)" in
  Darwin) open site/index.html ;;
  *) xdg-open site/index.html ;;
esac
