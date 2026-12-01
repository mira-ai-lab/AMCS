#!/usr/bin/env bash

python reason/evaluation/evaluate.py \
    --LM "${ACTOR_NAME:?Set ACTOR_NAME to the registered actor name}" \
    --task_name "${TASK_NAME:-MATH}" \
    --temperature 0.0 \
    --max_new_tokens 2048 \
    --save_dir cot_greedy \
    --method cot \
    --num_worker 32 \
    --controller_addr http://0.0.0.0:28777
