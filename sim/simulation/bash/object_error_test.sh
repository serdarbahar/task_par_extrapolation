#!/bin/bash
set -e  # exit if any command fails

echo "---Starting object error testing perfect paired---"
python object_error_perfect_paired.py

echo "---Starting object error testing noisy paired---"
python object_error_noisy_paired.py

echo "---Starting object error testing perfect unpaired---"
python object_error_unpaired.py perfect

echo "---Starting object error testing noisy unpaired---"
python object_error_unpaired.py noisy