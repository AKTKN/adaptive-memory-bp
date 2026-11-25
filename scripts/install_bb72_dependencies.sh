#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
main_python=${BB_PYTHON:-python}
relay_python=${RELAY_PYTHON:-$main_python}
"$main_python" -m pip install -r "$root/requirements.txt" 'tempo-bp @ git+https://github.com/Yomure/tempo-bp.git@2fe0b2e841322b5ede3ec50ba84cf9e41cac4aa1'
"$relay_python" -m pip install 'relay-bp==0.2.2' 'scipy>=1.13,<2'
