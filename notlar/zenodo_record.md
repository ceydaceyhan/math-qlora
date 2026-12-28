# Zenodo record for the model and the logs (manual upload)

Resource type: Dataset
Creators: Ceyhan, Ceyda and Keklik, Fulya (both Sivas University of Science and Technology)
License: Creative Commons Attribution 4.0 (the fine-tuned weights are additionally under Apache 2.0, see description)

## Title

Qwen3-4B math QLoRA adapter, GGUF builds and evaluation logs

## Description

Files accompanying the course project "QLoRA Fine-Tuning versus Few-Shot Prompting and Retrieval for
Mathematical Problem Solving with Qwen3-4B under a Fixed Token Budget" (Ceyda Ceyhan and Fulya Keklik,
Sivas University of Science and Technology, 2026). Code: https://github.com/ceydaceyhan/math-qlora

- adapter.zip: LoRA adapter (rank 16, alpha 32, all linear layers) for Qwen/Qwen3-4B-Instruct-2507, trained
  with QLoRA on 1,027 solutions from unsloth/OpenMathReasoning-mini, 2 epochs, seed 42.
- mathci-Q4_K_M.gguf and mathci-Q8_0.gguf: the adapter merged into the bf16 base model and quantized with
  llama.cpp. Use with the Modelfile in modelfiles.zip: ollama create mathci -f Modelfile
- modelfiles.zip: the two Ollama Modelfiles, Modelfile for the Q4_K_M build and Modelfile.q8 for the Q8_0 build
  (chat template of the base model, temperature 0, num_ctx 8192).
- logs.zip: every evaluation run (one JSON line per problem with the raw model output and its grade),
  the training logs of all three fine-tuning runs, the retrieval benchmark and the error annotations.
  python src/generate_figures.py in the code repository rebuilds all tables and figures of the paper from it.

Main result on the 200-problem test set at a 900-token budget: zero-shot base model 35.0%, QLoRA model
65.5% (Q4_K_M build in Ollama).

Licenses: the weights derive from Qwen3-4B-Instruct-2507 (Apache 2.0). The problem texts in the logs come
from OpenMathReasoning (CC BY 4.0, NVIDIA).

## Keywords

QLoRA; LoRA; Qwen3; mathematical reasoning; retrieval-augmented generation; GGUF; Ollama

## Related identifiers

- Is supplement to: https://github.com/ceydaceyhan/math-qlora
- Is derived from: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Is derived from: https://huggingface.co/datasets/unsloth/OpenMathReasoning-mini
