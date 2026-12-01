#!/usr/bin/env bash

python reason/evaluation/evaluate.py \
    --LM "${ACTOR_NAME:?Set ACTOR_NAME to the registered actor name}" \
    --RM "${PRM_NAME:?Set PRM_NAME to the registered verifier name}" \
    --task_name "${TASK_NAME:-MATH}" \
    --temperature 0.7 \
    --num_sequence 4 \
    --max_new_tokens 2048 \
    --save_dir best_of_n \
    --method best_of_n \
    --num_worker 60 \
    --controller_addr http://0.0.0.0:28777
