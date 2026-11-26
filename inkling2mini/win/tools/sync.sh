#!/bin/sh
# Copy this configuration to mss1 and optionally run a command there in it.
#   tools/sync.sh                     copy only
#   tools/sync.sh build.cmd           copy, then build
# scp/sftp to mss1 do not work (docs/homelab: its sftp subsystem path), so the tree goes as a tar over ssh.
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
dest='C:/Users/andys/projects/inkling395/inkling2mini/win'
ssh mss1 "if not exist C:\\Users\\andys\\projects\\inkling395\\inkling2mini\\win mkdir C:\\Users\\andys\\projects\\inkling395\\inkling2mini\\win" >/dev/null
COPYFILE_DISABLE=1 tar -C "$here" --exclude build --exclude .clangd --exclude __pycache__ -cf - . | ssh mss1 "tar -xf - -C $dest"
if [ $# -gt 0 ]; then
  ssh mss1 "cd /d C:\\Users\\andys\\projects\\inkling395\\inkling2mini\\win && $*"
fi
