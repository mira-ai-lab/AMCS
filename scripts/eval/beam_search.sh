#!/usr/bin/env bash

python reason/evaluation/evaluate.py \
    --LM "${ACTOR_NAME:?Set ACTOR_NAME to the registered actor name}" \
    --RM "${PRM_NAME:?Set PRM_NAME to the registered verifier name}" \
    --task_name "${TASK_NAME:-MATH}" \
    --temperature 0.7 \
    --max_new_tokens 1024 \
    --num_sequence 2 \
    --tree_max_width 5 \
    --tree_max_depth 40 \
    --save_dir beam_search \
    --method beam_search \
    --num_worker 64 \
    --controller_addr http://0.0.0.0:28777
