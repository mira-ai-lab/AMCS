# Where to Search, How Much to Sample: Adaptive Monte Carlo Tree Search for Process Supervision Data Generation

AMCTS turns question–answer pairs into reasoning trajectories with step-level value annotations. At each reasoning prefix, it uses uncertainty to determine how many rollouts to sample. As the search progresses, it shifts emphasis from exploring alternative paths to expanding promising ones. We use the generated data to train separate process reward models (PRMs) for mathematical reasoning, logical reasoning, and science question answering.

## Data and models

| Task | Seed questions used for generation | Generated supervision | PRM trained on the generated data |
| --- | --- | --- | --- |
| Mathematical reasoning | [MATH](https://github.com/hendrycks/math) and [GSM8K](https://github.com/openai/grade-school-math) training sets | MathSearch-200K | Qwen2.5-Math-7B-PRM-AMCTS |
| Logical reasoning | [LogiQA 2.0](https://github.com/csitfun/LogiQA2.0) English training set | Logical reasoning trajectories with step-level values | AMCTS-PRM-Logi |
| Science question answering | [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) training set | Science question answering trajectories with step-level values | AMCTS-PRM-Sci |

For logical reasoning and science question answering, we use Qwen2.5-7B-Instruct both to generate trajectories and to initialize the two PRMs. The models are trained separately on the supervision generated for their respective tasks. The links above point to the source question sets. The generated training datasets and trained PRM weights are not included in this repository.

## Quick start

Run the examples below from the repository root in a Python 3.10 environment. They cover mathematics generation and inference with the code provided here.

```bash
pip install -r requirements.txt
```

**Generate process supervision.** Supply a JSON or JSONL file containing `problem` and `final_answer` fields. Use a new output file for each run.

```bash
python main/run.py \
  --model_name "<path/to/generation_model>" \
  --question_file "<path/to/seed_questions.jsonl>" \
  --output_file_path "<path/to/generated_rollouts.jsonl>" \
  --k0_adaptive_mc 6 --k_max_node_mc 32 --epsilon_node_confidence_stop 0.1
```

**Train a PRM.** The manuscript describes fitting a PRM to the step-level continuation success estimates. The repository's `gen_rm/fine_tuning.py` is an earlier training example. The training entry point and checkpoints for the reported experiments are not included in this quick start.

**Evaluate on MATH500.** Configure the actor and verifier checkpoint paths in the [model service launcher](reason/llm_service/create_service_qwen2.5_math_vllm.sh). `--LM` and `--RM` are the registered service names. The example uses Best-of-4. Beam search and MCTS are also available through `--method beam_search` and `--method vanila_mcts`, respectively.

```bash
export PYTHONPATH="$PWD"
bash reason/llm_service/create_service_qwen2.5_math_vllm.sh

python -m reason.evaluation.evaluate \
  --LM "<registered_actor_name>" --RM "<registered_prm_name>" \
  --controller_addr http://127.0.0.1:28777 \
  --task_name MATH --method best_of_n --num_sequence 4 --temperature 0.7 \
  --save_dir "<path/to/evaluation_outputs>"
```

## Evaluation overview

The main mathematics evaluation covers AIME, MATH500, Olympiad-Bench, and OmniMATH. We pair the PRMs with four actor models and compare beam search, Best-of-N, and MCTS. The AMCTS-trained PRM achieves the highest four-benchmark mean accuracy in all 12 actor–search configurations.

For logical reasoning and science question answering, Qwen2.5-7B-Instruct generates four candidates (temperature 0.7, top-p 0.9). We score the candidates step by step and select the answer with the highest final-step PRM score. We use the official LogiQA 2.0 English test set (1,572 questions), all [BIG-bench Logical Deduction](https://github.com/google/BIG-bench/tree/main/bigbench/benchmark_tasks/logical_deduction) examples (1,500), and the official test splits of OpenBookQA (500), [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) (1,172), and [SciQ](https://huggingface.co/datasets/allenai/sciq) (1,000).

| Verifier | LogiQA 2.0 | Logical Deduction | OpenBookQA | ARC-C | SciQ | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy (no verifier) | 65.6 | 57.7 | 81.4 | 78.7 | 82.2 | 73.1 |
| Qwen2.5-Math-7B-PRM800K | 65.3 | 57.5 | 83.6 | 79.5 | 83.4 | 73.9 |
| Llama3.1-8B-PRM-Deepseek | 64.4 | 55.4 | 81.6 | 75.6 | 82.3 | 71.9 |
| Math-Shepherd-Mistral-7B | **65.7** | 58.0 | 82.6 | 76.8 | 84.8 | 73.6 |
| AMCTS-PRM | 65.2 | **59.4** | **84.4** | **80.5** | **85.8** | **75.1** |

Scores are accuracy (%). The AMCTS-PRM row uses AMCTS-PRM-Logi for the two logic benchmarks and AMCTS-PRM-Sci for the three science benchmarks.

## Acknowledgments

The code builds on [OpenR](https://github.com/openreasoner/openr).

## Citation

The [earlier mathematics-focused preprint](https://arxiv.org/abs/2509.24351) can be cited as follows.

```bibtex
@misc{ma2025staticdynamicadaptivemonte,
  title         = {From Static to Dynamic: Adaptive Monte Carlo Search for Mathematical Process Supervision},
  author        = {Jie Ma and Shihao Qi and Rui Xing and Ziang Yin and Bifan Wei and Jun Liu and Tongliang Liu},
  year          = {2025},
  eprint        = {2509.24351},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2509.24351}
}
```
