"""Converts a raw Colab console log of train_qlora.py into log_history.json and run_info.json.

Two of the three training runs (r8_e2_s42 and r16_e1_s42) were only kept as console output,
because the Colab VM was reset before their run folders were copied. The console prints every
logged step as a Python dict and the run_info.json content at the end of each run, so nothing
is lost. This script turns that text back into the same files train_qlora.py writes.

  python src/parse_colab_log.py logs/train/raw/colab_2026-12-22_r8_e2_and_r16_e1.txt

Runs whose folder already holds a log_history.json (written by train_qlora.py itself) are left
untouched. Console values are rounded to four significant digits, so curves rebuilt from them
match the original logs to that precision.
"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "logs" / "train"


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def parse(text):
    """Yields (run_info, log_history) for every run in the console text."""
    for segment in re.split(r"(?m)^Kart: ", text)[1:]:
        history = []
        for line in segment.splitlines():
            line = line.strip()
            if line.startswith("{'"):
                history.append({k: num(v) for k, v in ast.literal_eval(line).items()})
        m = re.search(r"(?ms)^\{\n.*?^\}", segment)
        if not m:
            continue
        info = json.loads(m.group(0))
        # Hugging Face counts the epoch as finished epochs plus the share of the current one.
        # Micro-batch 2 and gradient accumulation 8 give ceil(n/2)/8 = 64.25 optimizer steps of data
        # per epoch, and 65 steps are actually taken per epoch because the last one is partial.
        per_epoch = -(-info["train_examples"] // 2) / 8
        whole = -(-per_epoch // 1)
        for d in history:
            if "epoch" in d:
                e = d["epoch"]
                d["step"] = int(info["epochs"] * whole) if e >= info["epochs"] else round(int(e) * whole + (e - int(e)) * per_epoch)
        yield info, history


def main():
    for path in sys.argv[1:]:
        for info, history in parse(Path(path).read_text(encoding="utf-8")):
            name = f"r{info['rank']}_e{info['epochs']:g}_s{info['seed']}"
            out = TRAIN_DIR / name
            if (out / "log_history.json").exists():
                print(f"{name}: log_history.json already exists, skipped")
                continue
            out.mkdir(parents=True, exist_ok=True)
            info["source"] = f"parsed from {Path(path).name}"
            (out / "run_info.json").write_text(json.dumps(info, indent=2))
            (out / "log_history.json").write_text(json.dumps(history, indent=2))
            n_eval = sum("eval_loss" in d for d in history)
            print(f"{name}: {len(history)} log entries, {n_eval} evaluations, final eval loss {info['final_eval_loss']:.4f}")


if __name__ == "__main__":
    main()
