#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec sh run.sh --search
