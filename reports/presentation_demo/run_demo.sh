#!/usr/bin/env bash
set -e
cd "$(git rev-parse --show-toplevel)"
python scripts/active_tacto_challenge.py
