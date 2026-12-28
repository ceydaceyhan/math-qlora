# QLoRA vs. prompting and retrieval for math problem solving with Qwen3-4B

Final project of the graduate Large Language Models course. Qwen3-4B-Instruct-2507 is adapted to
competition-style math problems under a fixed budget of 900 generated tokens, and five conditions are
compared on the same 200-problem test set: zero-shot, few-shot, retrieval (RAG), QLoRA and QLoRA with
retrieval. Answers are graded by SymPy symbolic equivalence. The model runs in Ollama on a laptop.

- Paper: `paper/main.pdf` (IEEE two-column, built from `paper/main.tex`)
- Base model: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), Apache 2.0
- Data: [unsloth/OpenMathReasoning-mini](https://huggingface.co/datasets/unsloth/OpenMathReasoning-mini), a subset of nvidia/OpenMathReasoning, CC BY 4.0, downloaded 2 December 2026
- Archived adapter, GGUF files and logs: Zenodo (see `CITATION.cff`)

## Main result

| Condition (test set, 900 tokens) | Accuracy |
| --- | --- |
| Base, zero-shot | 35.0% |
| Base, few-shot | 37.5% |
| Base, retrieval | 39.5% |
| QLoRA | 65.5% |
| QLoRA + retrieval | 63.0% |

These numbers are reproduced from `logs/` by `python src/generate_figures.py`, which writes every table,
figure and in-text number of the paper to `paper/generated/`.

## Repository layout

```
src/                 all code (data preparation, evaluation, retrieval, training, figures)
data/                the splits produced by prepare_data.py and make_fresh.py
retrieval/           the 60 queries of the retrieval benchmark
general/             40 out-of-domain multiple-choice questions for the forgetting test
logs/eval/           one JSON line per problem for every evaluation run (raw output, tokens, grade) + meta.json
logs/train/          log_history.json and run_info.json of every fine-tuning run, plus raw Colab console logs
logs/retrieval/      Recall@3 and MRR of the retrieval benchmark per embedding model
logs/error_analysis/ hand-assigned category of every wrong test answer of the QLoRA model
logs/model/          Ollama version and SHA-256 of the GGUF files
paper/               LaTeX source; paper/generated/ is written by src/generate_figures.py
Modelfile            Ollama Modelfile of the Q4_K_M build (Modelfile.q8 for the Q8_0 build)
```

## Reproducing the results

Seeds and settings: training seed 42; every evaluation uses temperature 0, seed 0, num_ctx 8192 and
num_predict 900 (2,048 for the budget run). The settings of each run are stored in its `meta.json`.

### 1. Environment (macOS, Apple silicon, 16 GB)

```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions used for every Ollama run
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull qwen3-embedding:0.6b
ollama pull bge-m3
```

### 2. Data

```
python src/inspect_data.py               # downloads the dataset and prints its statistics
python src/prepare_data.py               # filters, splits by template key, writes data/
python src/make_fresh.py                 # 50 fresh problems from our own templates
```
The split files are committed, so this step is only needed to check them.

### 3. Baselines and retrieval

```
python src/rag.py --emb bge-m3                     # retrieval benchmark, writes logs/retrieval/
python src/rag.py --emb qwen3-embedding:0.6b
M=qwen3:4b-instruct-2507-q4_K_M
python src/eval.py --model $M --cond zero --split test --name test_zero
python src/eval.py --model $M --cond few  --split test --name test_few
python src/eval.py --model $M --cond rag  --split test --retrieval vector --emb qwen3-embedding:0.6b --name test_rag
python src/eval.py --model $M --cond zero --split test --max-tokens 2048 --name test_zero_2048
python src/eval_general.py --model $M --name genel_temel
```
The same commands with `--split val` and `--split fresh` give the validation and fresh-set runs.

### 4. QLoRA training (Google Colab T4 or any GPU with at least 6 GB)

```
pip install -r requirements-train.txt
python src/train_qlora.py --rank 16 --epochs 2 --seed 42   # selected run
python src/train_qlora.py --rank 8  --epochs 2 --seed 42
python src/train_qlora.py --rank 16 --epochs 1 --seed 42
```
Each run writes `runs/<run>/` with the adapter, `log_history.json` and `run_info.json`. The two logs are
copied to `logs/train/<run>/`. Two runs survived only as Colab console output; `src/parse_colab_log.py`
rebuilds their JSON logs from `logs/train/raw/`. Peak GPU memory was 3.91 GB.

### 5. Deployment in Ollama

```
python src/merge.py runs/r16_e2_s42/adapter        # merge into the bf16 base model, writes merged/
git clone --depth 1 https://github.com/ggml-org/llama.cpp
pip install sentencepiece cmake
python llama.cpp/convert_hf_to_gguf.py merged --outfile mathci-f16.gguf --outtype f16
cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build --config Release -j --target llama-quantize
./llama.cpp/build/bin/llama-quantize mathci-f16.gguf mathci-Q4_K_M.gguf Q4_K_M
./llama.cpp/build/bin/llama-quantize mathci-f16.gguf mathci-Q8_0.gguf Q8_0
ollama create mathci -f Modelfile
ollama create mathci-q8 -f Modelfile.q8
mkdir -p logs/model && ollama --version > logs/model/ollama_version.txt
shasum -a 256 mathci-Q4_K_M.gguf mathci-Q8_0.gguf > logs/model/gguf_sha256.txt
```
The Modelfile is the base model's own (`ollama show --modelfile qwen3:4b-instruct-2507-q4_K_M`) with only
the FROM line changed and temperature 0, num_ctx 8192 and the system prompt added, so the chat template and
stop tokens match training. The GGUF files and the adapter are on Zenodo.

### 6. Fine-tuned model runs

```
python src/eval.py --model mathci    --cond zero --split test --name test_qlora
python src/eval.py --model mathci    --cond rag  --split test --retrieval vector --emb qwen3-embedding:0.6b --name test_qlora_rag
python src/eval.py --model mathci-q8 --cond zero --split test --name test_qlora_q8
python src/eval_general.py --model mathci --name genel_qlora
```
Hugging Face against Ollama on the same test set (on a GPU, then graded on the Mac with the same checker):
```
python src/eval_hf.py --test data/questions_test.jsonl --adapter runs/r16_e2_s42/adapter --outdir logs/eval
python src/rescore.py test_hf
```

### 7. Tables, figures and the paper

```
python src/compare.py test_zero test_qlora     # paired comparison with McNemar's exact test
python src/show_outputs.py test_qlora --wrong  # read the wrong answers
python src/generate_figures.py                 # every table, figure and number of the paper
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Licenses

Code: MIT (see `LICENSE`). The data files in `data/` and the problem texts inside `logs/eval/` come from
OpenMathReasoning and remain under CC BY 4.0. The fine-tuned weights derive from Qwen3-4B-Instruct-2507
and are released under Apache 2.0.
