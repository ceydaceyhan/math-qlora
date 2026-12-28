"""Regenerates every table, figure and in-text number of the paper from the raw logs.

  python src/generate_figures.py

Reads only from logs/ and writes only to paper/generated/:
  logs/eval/<run>.jsonl + <run>.meta.json   one row per problem with the raw model output and its grade
  logs/train/<run>/log_history.json          training and validation loss of every fine-tuning run
  logs/train/<run>/run_info.json             hyperparameters, seed, library versions, peak VRAM
  logs/retrieval/<embedding>.json            Recall@3 and MRR of the retrieval benchmark
  logs/error_analysis/test_qlora_errors.csv  hand-assigned category of every wrong test answer

Nothing in the paper is typed by hand. Tables are written as LaTeX tabulars, figures as PDF, and
every number quoted in the text as a LaTeX macro in paper/generated/numbers.tex. Accuracy is
recomputed from the per-problem rows with the same code that graded them (src/scoring.py), so
the paper cannot disagree with the logs. Confidence intervals use the fixed bootstrap seed 0.
"""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common as c  # noqa: E402
import scoring  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# No creation date in the PDFs, so a rerun on unchanged logs gives byte-identical figures.
PDF_META = {"CreationDate": None}
import matplotlib.patches  # noqa: E402

LOGS = ROOT / "logs"
OUT = ROOT / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

# Display names of the evaluation runs, in table order.
LABELS = {
    "test_zero": "Base, zero-shot",
    "test_few": "Base, few-shot (3 examples)",
    "test_rag": "Base, retrieval ($k=3$)",
    "test_qlora": "QLoRA",
    "test_qlora_rag": "QLoRA + retrieval",
    "test_zero_2048": "Base, zero-shot, 2{,}048 tokens",
    "test_qlora_q8": "QLoRA, Q8\\_0 build",
    "test_hf": "QLoRA, HF fp16 (merged)",
    "test_hf_nf4": "QLoRA, HF NF4 base + adapter",
}
GREY, BLUE, LIGHT, RED = "#8a8a8a", "#2f5fc4", "#c9c9c9", "#c0504d"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

macros = {}
missing = []


def macro(name, value):
    macros[name] = value


def load_eval(name):
    path = c.OUT_DIR / f"{name}.jsonl"
    if not path.exists():
        missing.append(str(path.relative_to(ROOT)))
        return None
    return {r["id"]: r for r in c.read_jsonl(path)}


def mcnemar(a, b):
    """Exact two-sided McNemar test on the problems both runs share."""
    ids = [i for i in a if i in b]
    only_a = [i for i in ids if a[i]["ok"] and not b[i]["ok"]]
    only_b = [i for i in ids if b[i]["ok"] and not a[i]["ok"]]
    n, k = len(only_a) + len(only_b), min(len(only_a), len(only_b))
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


def fmt_p(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def p_text(p):
    """A p-value as it reads in a sentence, with the p."""
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def pct(x):
    return f"{100 * x:.1f}"


def counts(rows):
    rs = list(rows.values())
    correct = sum(r["ok"] for r in rs)
    cut = sum(bool(r.get("truncated")) and not r["ok"] for r in rs)
    return correct, len(rs) - correct - cut, cut


R = {name: load_eval(name) for name in list(LABELS) + ["val_zero", "val_few", "val_rag", "val_zero_2048",
                                                       "val_qlora", "fresh_zero", "fresh_qlora",
                                                       "genel_temel", "genel_qlora"]}
M = {name: scoring.metrics(list(rows.values())) for name, rows in R.items() if rows and "gold" in next(iter(rows.values()))}
zero = R["test_zero"]

# ---------- Table 1: ablation on the test set ----------
lines = []
for block in (["test_zero", "test_few", "test_rag", "test_qlora", "test_qlora_rag"], ["test_zero_2048", "test_qlora_q8"]):
    if lines:
        lines.append("\\midrule")
    for name in block:
        if not R[name]:
            continue
        m = M[name]
        if name == "test_zero":
            delta = "reference"
        else:
            oa, ob, p = mcnemar(zero, R[name])
            delta = f"+{len(ob)} / $-${len(oa)}, {fmt_p(p)}"
        lines.append(f"{LABELS[name]} & {pct(m['accuracy'])} [{pct(m['ci_low'])}, {pct(m['ci_high'])}] & "
                     f"{pct(m['truncated_rate'])} & {m['mean_tokens']:.0f} & {delta} \\\\")
(OUT / "tab_ablation.tex").write_text(
    "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
    "Condition & Acc.\\ \\% [95\\% CI] & Trunc.\\ \\% & Tokens & vs.\\ zero-shot (+/$-$, $p$) \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

for key, name in [("Zero", "test_zero"), ("Few", "test_few"), ("Rag", "test_rag"), ("Qlora", "test_qlora"),
                  ("QloraRag", "test_qlora_rag"), ("Twok", "test_zero_2048"), ("Qeight", "test_qlora_q8"),
                  ("Hf", "test_hf"), ("Hfnf", "test_hf_nf4")]:
    if not R[name]:
        macro(f"Acc{key}", "\\textit{pending}")
        continue
    m, rows = M[name], list(R[name].values())
    macro(f"Acc{key}", pct(m["accuracy"]))
    macro(f"CIlo{key}", pct(m["ci_low"]))
    macro(f"CIhi{key}", pct(m["ci_high"]))
    macro(f"Trunc{key}", pct(m["truncated_rate"]))
    macro(f"Tok{key}", f"{m['mean_tokens']:.0f}")
    macro(f"Ok{key}", str(sum(r["ok"] for r in rows)))
    readable = sum(bool(r.get("parsed")) for r in rows)
    macro(f"Read{key}", str(readable))
    macro(f"WrongRead{key}", str(readable - sum(r["ok"] for r in rows)))
    macro(f"Prec{key}", pct(sum(r["ok"] for r in rows) / readable))
    fin = [r["tokens"] for r in rows if not r.get("truncated") and r.get("tokens")]
    macro(f"FinMed{key}", f"{statistics.median(fin):.0f}")
    macro(f"Fin{key}", str(len(fin)))
    macro(f"FinWrong{key}", str(sum(not r["ok"] and not r.get("truncated") for r in rows)))
    macro(f"FinPrec{key}", pct(sum(r["ok"] and not r.get("truncated") for r in rows) / len(fin)))
macro("TestN", str(len(zero)))
macro("GainQlora", f"{100 * (M['test_qlora']['accuracy'] - M['test_zero']['accuracy']):.1f}")
macro("GainQloraRag", f"{100 * (M['test_qlora_rag']['accuracy'] - M['test_zero']['accuracy']):.1f}")
macro("TokSaving", f"{100 * (1 - M['test_qlora']['mean_tokens'] / M['test_zero_2048']['mean_tokens']):.0f}")
for key, name in [("Hf", "test_hf"), ("Qeight", "test_qlora_q8")]:
    if R[name]:
        macro(f"Gain{key}", f"{100 * (M[name]['accuracy'] - M['test_zero']['accuracy']):.1f}")
macro("BudgetCost", f"{100 * (M['test_zero_2048']['accuracy'] - M['test_zero']['accuracy']):.1f}")

for key, a, b in [("Few", "test_zero", "test_few"), ("Rag", "test_zero", "test_rag"), ("Qlora", "test_zero", "test_qlora"),
                  ("QloraRag", "test_zero", "test_qlora_rag"), ("Twok", "test_zero", "test_zero_2048"),
                  ("RagVsQloraRag", "test_rag", "test_qlora_rag"), ("QloraVsQloraRag", "test_qlora", "test_qlora_rag"),
                  ("QloraVsTwok", "test_qlora", "test_zero_2048"), ("QloraVsQeight", "test_qlora", "test_qlora_q8"),
                  ("HfVsQlora", "test_hf", "test_qlora"), ("HfVsQeight", "test_hf", "test_qlora_q8"),
                  ("HfnfVsQlora", "test_hf_nf4", "test_qlora"), ("HfVsHfnf", "test_hf", "test_hf_nf4")]:
    if not (R[a] and R[b]):
        macro(f"P{key}", "\\textit{pending}")
        continue
    oa, ob, p = mcnemar(R[a], R[b])
    macro(f"Only{key}A", str(len(oa)))
    macro(f"Only{key}B", str(len(ob)))
    macro(f"P{key}", p_text(p))

# Where the QLoRA gain comes from: gained problems the base model had truncated.
oa, ob, _ = mcnemar(zero, R["test_qlora"])
macro("GainedWereTrunc", str(sum(bool(zero[i]["truncated"]) for i in ob)))
oa, ob, _ = mcnemar(R["test_qlora"], R["test_qlora_q8"])
macro("QfourOnlyQeightTrunc", str(sum(bool(R["test_qlora_q8"][i]["truncated"]) for i in oa)))

# ---------- Table 2: Hugging Face model against the Ollama builds ----------
hf_rows = []
ref = R["test_hf"]
for name, runtime in [("test_hf", "HF, T4"), ("test_hf_nf4", "HF, T4"),
                      ("test_qlora", "Ollama, M4"), ("test_qlora_q8", "Ollama, M4")]:
    if not R[name]:
        continue
    m = M[name]
    if ref and name != "test_hf":
        oa, ob, p = mcnemar(ref, R[name])
        vs = f"+{len(ob)} / $-${len(oa)}, {fmt_p(p)}"
    else:
        vs = "reference" if name == "test_hf" else "--"
    short = {"test_hf": "fp16 merged", "test_hf_nf4": "NF4 + adapter", "test_qlora": "Q4\\_K\\_M", "test_qlora_q8": "Q8\\_0"}[name]
    hf_rows.append(f"{short} & {runtime} & {pct(m['accuracy'])} & "
                   f"{pct(m['truncated_rate'])} & {m['mean_tokens']:.0f} & {vs} \\\\")
(OUT / "tab_hf_ollama.tex").write_text(
    "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\nWeights & Runtime & Acc.\\ \\% & Trunc.\\ \\% & Tokens & vs.\\ fp16 \\\\\n\\midrule\n"
    + "\n".join(hf_rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- Table 3: accuracy by problem source ----------
src_names = {"aops_c4_high_school_math": "High-school (AoPS c4)", "aops_c5_contests_amp_programs": "AMC-type contests (c5)",
             "aops_c6_high_school_olympiads": "Olympiad (c6)", "aops_c7_college_math": "College (c7)",
             "MATH_training_set": "MATH train"}
cols = ["test_zero", "test_qlora", "test_zero_2048"]
lines = []
for s, label in src_names.items():
    ids = [i for i, r in zero.items() if r["source"] == s]
    cells = [f"{sum(R[n][i]['ok'] for i in ids)}" for n in cols]
    lines.append(f"{label} & {len(ids)} & " + " & ".join(cells) + " \\\\")
    if s == "aops_c6_high_school_olympiads":
        macro("OlyN", str(len(ids)))
        macro("OlyZero", cells[0]); macro("OlyQlora", cells[1]); macro("OlyTwok", cells[2])
(OUT / "tab_sources.tex").write_text(
    "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nSource & $n$ & Zero-shot & QLoRA & Zero-shot, 2{,}048 \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- Table 4: retrieval benchmark ----------
lines = []
ret_files = sorted((LOGS / "retrieval").glob("*.json"))
if not ret_files:
    missing.append("logs/retrieval/*.json")
    for k in ("RetRecall", "RetMRR", "RetQueries", "BankSize"):
        macro(k, "\\textit{pending}")
names = {"vector": "Dense", "bm25": "BM25", "hybrid": "Hybrid (RRF)"}
for f in ret_files:
    log = json.loads(f.read_text())
    for r in log["results"]:
        lines.append(f"{log['embedding_model']} & {names[r['method']]} & {r['recall_at_k']:.3f} & {r['mrr']:.3f} \\\\")
        if log["embedding_model"].startswith("qwen3-embedding") and r["method"] == "vector":
            macro("RetRecall", f"{r['recall_at_k']:.3f}")
            macro("RetMRR", f"{r['mrr']:.3f}")
            macro("RetQueries", str(log["queries"]))
            macro("BankSize", str(log["bank_size"]))
(OUT / "tab_retrieval.tex").write_text(
    "\\begin{tabular}{@{}llcc@{}}\n\\toprule\nEmbedding & Ranking & Recall@3 & MRR \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- Table 5 and Figure 2: fine-tuning runs ----------
runs = {}
for d in sorted((LOGS / "train").iterdir()):
    if (d / "log_history.json").exists():
        runs[d.name] = (json.loads((d / "run_info.json").read_text()), json.loads((d / "log_history.json").read_text()))
order = sorted(runs, key=lambda n: (runs[n][0]["rank"], runs[n][0]["epochs"]))
lines = []
for n in order:
    info, hist = runs[n]
    train_loss = next(h["train_loss"] for h in hist if "train_loss" in h)
    lines.append(f"{info['rank']} & {2 * info['rank']} & {info['epochs']:g} & {info['seed']} & {train_loss:.4f} & "
                 f"{info['final_eval_loss']:.4f} & {info['train_seconds'] / 60:.0f} & {info['peak_vram_gb']:.2f} \\\\")
(OUT / "tab_runs.tex").write_text(
    "\\begin{tabular}{@{}cccccccc@{}}\n\\toprule\n$r$ & $\\alpha$ & Epochs & Seed & Train loss & Val.\\ loss & Min & VRAM GB \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
best = min(runs, key=lambda n: runs[n][0]["final_eval_loss"])
bi = runs[best][0]
macro("BestRun", best.replace("_", "\\_"))
macro("BestValLoss", f"{bi['final_eval_loss']:.4f}")
macro("PeakVram", f"{max(r[0]['peak_vram_gb'] for r in runs.values()):.2f}")
macro("TrainExamples", f"{bi['train_examples']:,}".replace(",", "{,}"))
macro("ValExamples", str(bi["val_examples"]))
macro("TrainMinBest", f"{bi['train_seconds'] / 60:.0f}")
macro("Transformers", bi["transformers"]); macro("Trl", bi["trl"])

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
shades = {16: BLUE, 8: GREY}
for n in order:
    info, hist = runs[n]
    color = shades.get(info["rank"], GREY)
    ls = "-" if info["epochs"] == 2 else "--"
    label = f"r = {info['rank']}, {info['epochs']:g} epoch" + ("s" if info["epochs"] != 1 else "")
    tr = [(h["epoch"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["epoch"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    axes[0].plot(*zip(*tr), color=color, ls=ls, lw=1, label=label)
    axes[1].plot(*zip(*ev), color=color, ls=ls, lw=1.2, marker="o", ms=2.5, label=label)
axes[0].set_title("Training loss (every 5 steps)", fontsize=8)
axes[1].set_title("Validation loss (132 examples, every 20 steps)", fontsize=8)
axes[0].set_ylim(0.12, 0.26)
firsts = sorted(runs[n][1][0]["loss"] for n in order)
axes[0].text(0.45, 0.248, f"first logged step {firsts[0]:.2f} to {firsts[-1]:.2f}, off scale", fontsize=6.5, color=GREY)
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.set_xlim(0, 2.05)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5)
axes[0].set_ylabel("Loss on completion tokens")
axes[1].legend(frameon=False, fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig_loss.pdf", metadata=PDF_META)
plt.close(fig)

# ---------- Figure 1: outcome of every test problem per condition ----------
fig_runs = [n for n in ["test_zero", "test_few", "test_rag", "test_zero_2048", "test_qlora", "test_qlora_rag", "test_qlora_q8"] if R[n]]
plain = {"test_zero": "Base, zero-shot", "test_few": "Base, few-shot", "test_rag": "Base, retrieval",
         "test_zero_2048": "Base, 2,048 tokens", "test_qlora": "QLoRA", "test_qlora_rag": "QLoRA + retrieval",
         "test_qlora_q8": "QLoRA, Q8_0"}
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for y, n in enumerate(reversed(fig_runs)):
    ok, wrong, cut = counts(R[n])
    color = BLUE if n == "test_qlora" else GREY
    ax.barh(y, ok, color=color, height=0.62)
    ax.barh(y, wrong, left=ok, color=RED, alpha=0.55, height=0.62)
    ax.barh(y, cut, left=ok + wrong, color=LIGHT, height=0.62)
    ax.text(ok - 3, y, str(ok), va="center", ha="right", color="white", fontsize=6.5)
    if wrong >= 8:
        ax.text(ok + wrong / 2, y, str(wrong), va="center", ha="center", fontsize=6.5)
    ax.text(ok + wrong + cut / 2, y, str(cut), va="center", ha="center", fontsize=6.5, color="#444444")
ax.set_yticks(range(len(fig_runs)), [plain[n] for n in reversed(fig_runs)])
ax.set_xlim(0, len(zero))
ax.set_xlabel(f"Test problems (n = {len(zero)})")
ax.tick_params(axis="y", length=0)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=GREY, label="correct"), Patch(color=RED, alpha=0.55, label="finished, wrong"),
                   Patch(color=LIGHT, label="truncated")], frameon=False, fontsize=6.5,
          loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handlelength=1)
fig.tight_layout()
fig.savefig(OUT / "fig_outcomes.pdf", metadata=PDF_META)
plt.close(fig)

# ---------- Figure 3: how long the answers are ----------
fig, ax = plt.subplots(figsize=(3.5, 2.0))
for n, color, ls, label, xy in [("test_zero_2048", GREY, "--", "Base, 2,048-token budget", (1250, 0.40)),
                                ("test_qlora", BLUE, "-", "QLoRA, 900-token budget", (120, 0.86))]:
    toks = sorted(r["tokens"] for r in R[n].values())
    ax.step(toks, [(i + 1) / len(toks) for i in range(len(toks))], where="post", color=color, ls=ls, lw=1.1)
    ax.text(*xy, f"{label}\nmedian {statistics.median(toks):.0f}", fontsize=6.5, color=color)
ax.axvline(900, color="#bbbbbb", lw=0.6, ls=":")
ax.text(915, 0.04, "900", fontsize=6.5, color="#777777")
ax.set_xlabel("Generated tokens per problem")
ax.set_ylabel("Share of test problems")
ax.set_xlim(0, 2100)
ax.set_ylim(0, 1.02)
fig.tight_layout()
fig.savefig(OUT / "fig_tokens.pdf", metadata=PDF_META)
plt.close(fig)

# ---------- Table 6: error analysis ----------
err_path = LOGS / "error_analysis" / "test_qlora_errors.csv"
errors = list(csv.DictReader(open(err_path, encoding="utf-8")))
wrong_ids = {i for i, r in R["test_qlora"].items() if not r["ok"]}
assert {e["id"] for e in errors} == wrong_ids, "error annotations do not cover exactly the wrong test answers"
cats = {}
for e in errors:
    cats.setdefault((e["outcome"], e["category"]), []).append(e["id"])
lines = []
for outcome in ("finished", "truncated"):
    group = sorted([(k, v) for k, v in cats.items() if k[0] == outcome], key=lambda kv: -len(kv[1]))
    for (o, cat), ids in group:
        solved = sum(R["test_zero_2048"][i]["ok"] for i in ids)
        lines.append(f"{cat} & {len(ids)} & {solved} \\\\")
    if outcome == "finished":
        lines.append("\\midrule")
(OUT / "tab_errors.tex").write_text(
    "\\begin{tabular}{@{}p{5.2cm}cc@{}}\n\\toprule\nCategory & $n$ & Base 2{,}048 solves \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
fin = [e for e in errors if e["outcome"] == "finished"]
cut = [e for e in errors if e["outcome"] == "truncated"]
macro("ErrTotal", str(len(errors)))
macro("ErrFinished", str(len(fin)))
macro("ErrTrunc", str(len(cut)))
macro("ErrFinSolvedTwok", str(sum(R["test_zero_2048"][e["id"]]["ok"] for e in fin)))
macro("ErrTruncSolvedTwok", str(sum(R["test_zero_2048"][e["id"]]["ok"] for e in cut)))
macro("ErrTruncCutTwok", str(sum(bool(R["test_zero_2048"][e["id"]]["truncated"]) for e in cut)))
macro("ErrTruncCutZero", str(sum(bool(zero[e["id"]]["truncated"]) for e in cut)))
for short, cat in [("Setup", "Misread problem or wrong setup"), ("Slip", "Calculation slip"),
                   ("Claim", "Unsupported claim or skipped step"), ("Recall", "Wrong recalled result"),
                   ("Ref", "Reference or format issue"), ("Enum", "Truncated during case enumeration or trial values"),
                   ("Final", "Truncated at the final step"), ("Deriv", "Truncated during a long derivation"),
                   ("Loop", "Truncated in a repetition loop")]:
    macro(f"Err{short}", str(sum(e["category"] == cat for e in errors)))

# ---------- Table 7: data splits, counted from data/ ----------
split_files = [("Train", "train.jsonl", "QLoRA training, few-shot examples"),
               ("Validation", "questions_val.jsonl", "model selection, early checks"),
               ("Test", "questions_test.jsonl", "final comparison, run once per condition"),
               ("Retrieval bank", "bank.jsonl", "solved examples for retrieval"),
               ("Fresh", "questions_fresh.jsonl", "own templates, contamination check")]
lines = []
for label, fname, use in split_files:
    path = c.DATA_DIR / fname
    if path.exists():
        n = sum(1 for line in open(path, encoding="utf-8") if line.strip())
        lines.append(f"{label} & {n:,} & {use} \\\\".replace(f"{n:,}", f"{n:,}".replace(",", "{,}")))
        macro("Split" + label.split()[0].replace("Retrieval", "Bank"), f"{n:,}".replace(",", "{,}"))
    else:
        missing.append(f"data/{fname}")
        lines.append(f"{label} & \\textit{{pending}} & {use} \\\\")
(OUT / "tab_splits.tex").write_text(
    "\\begin{tabular}{@{}lrl@{}}\n\\toprule\nSplit & Problems & Use \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- validation split, fresh set and forgetting test ----------
for key, name in [("ValZero", "val_zero"), ("ValFew", "val_few"), ("ValRag", "val_rag"), ("ValTwok", "val_zero_2048"),
                  ("ValQlora", "val_qlora"), ("FreshZero", "fresh_zero"), ("FreshQlora", "fresh_qlora")]:
    macro(key, pct(M[name]["accuracy"]) if R[name] else "\\textit{pending}")
    if R[name]:
        macro(key + "Trunc", pct(M[name]["truncated_rate"]))
        macro(key + "Tok", f"{M[name]['mean_tokens']:.0f}")
        macro(key + "N", str(len(R[name])))
for key, a, b in [("ValQlora", "val_zero", "val_qlora"), ("FreshQlora", "fresh_zero", "fresh_qlora")]:
    if R[a] and R[b]:
        oa, ob, p = mcnemar(R[a], R[b])
        macro(f"Only{key}A", str(len(oa))); macro(f"Only{key}B", str(len(ob))); macro(f"P{key}", p_text(p))
    else:
        macro(f"P{key}", "\\textit{pending}")
loops = sum(bool(r.get("looped")) for name in R if R[name] for r in R[name].values())
macro("LoopAborts", str(loops))
g0, g1 = R["genel_temel"], R["genel_qlora"]
oa, ob, p = mcnemar(g0, g1)
macro("GenN", str(len(g0))); macro("GenBase", str(sum(r["ok"] for r in g0.values())))
macro("GenQlora", str(sum(r["ok"] for r in g1.values())))
macro("GenLost", str(len(oa))); macro("GenGained", str(len(ob))); macro("PGen", p_text(p))
# A wrong answer in this test is either a wrong letter or no letter at all (an explanation cut at 20 tokens).
import re as _re
for key, rows in (("Base", g0), ("Qlora", g1)):
    wrong = [r for r in rows.values() if not r["ok"]]
    macro(f"GenWrong{key}", str(len(wrong)))
    macro(f"GenNoLetter{key}", str(sum(not _re.search(r"\b([ABCD])\b", r["raw"].upper()) for r in wrong)))

# ---------- Table 8: validation split and fresh problems ----------
lines = []
for name, label in [("val_zero", "Validation, base zero-shot"), ("val_few", "Validation, base few-shot"),
                    ("val_rag", "Validation, base retrieval"), ("val_zero_2048", "Validation, base 2{,}048 (first 50)"),
                    ("val_qlora", "Validation, QLoRA"), ("fresh_zero", "Fresh, base zero-shot"), ("fresh_qlora", "Fresh, QLoRA")]:
    if R[name]:
        m = M[name]
        lines.append(f"{label} & {len(R[name])} & {pct(m['accuracy'])} [{pct(m['ci_low'])}, {pct(m['ci_high'])}] & {pct(m['truncated_rate'])} \\\\")
    else:
        lines.append(f"{label} & -- & \\textit{{pending}} & -- \\\\")
    if name == "val_zero_2048":
        lines.append("\\midrule")
    if name == "val_qlora":
        lines.append("\\midrule")
(OUT / "tab_valfresh.tex").write_text(
    "\\begin{tabular}{@{}lccc@{}}\n\\toprule\nRun & $n$ & Acc.\\ \\% [95\\% CI] & Trunc.\\ \\% \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# Retrieval on the base model: problems it lost, and whether they were truncated under retrieval.
oa, ob, _ = mcnemar(zero, R["test_rag"])
macro("RagLostTrunc", str(sum(bool(R["test_rag"][i]["truncated"]) for i in oa)))

# ---------- Figure 4: one test problem, base model against QLoRA ----------
EXAMPLE = "omr-01733"


def ascii_text(t):
    return (t.replace("\u2014", "--").replace("\u2013", "-").replace("\u2192", "->").replace("\u2019", "'")
             .replace("\u201c", '"').replace("\u201d", '"'))


base_raw, qlora_raw = ascii_text(zero[EXAMPLE]["raw"]), ascii_text(R["test_qlora"][EXAMPLE]["raw"])
base_show = base_raw[:520].rstrip() + "\n\n[... middle of the output omitted ...]\n\n" + base_raw[-200:].lstrip()
base_show += "\n\n[cut at the 900-token budget, no Answer line]"
opts = "basicstyle=\\scriptsize\\ttfamily,breaklines=true,columns=fullflexible,frame=single,framesep=2pt,aboveskip=2pt,belowskip=2pt"
(OUT / "example.tex").write_text(
    "\\begin{minipage}[t]{0.49\\textwidth}\n\\textbf{Base model, zero-shot} (" + str(zero[EXAMPLE]["tokens"]) + " tokens, truncated)\n"
    f"\\begin{{lstlisting}}[{opts}]\n{base_show}\n\\end{{lstlisting}}\n\\end{{minipage}}\\hfill\n"
    "\\begin{minipage}[t]{0.49\\textwidth}\n\\textbf{QLoRA model} (" + str(R["test_qlora"][EXAMPLE]["tokens"]) + " tokens, correct)\n"
    f"\\begin{{lstlisting}}[{opts}]\n{qlora_raw}\n\\end{{lstlisting}}\n\\end{{minipage}}\n")
def inner_quotes(t):
    """Double quotes inside the problem become LaTeX single quotes, opening and closing in turn."""
    out, open_q = [], True
    for ch in t:
        if ch == '"':
            out.append("`" if open_q else "'")
            open_q = not open_q
        else:
            out.append(ch)
    return "".join(out)


macro("ExampleProblem", inner_quotes(zero[EXAMPLE]["problem"]))
macro("ExampleGold", zero[EXAMPLE]["gold"])
macro("ExampleTwokTokens", str(R["test_zero_2048"][EXAMPLE]["tokens"]))

# ---------- Figure 5: pipeline ----------
fig, ax = plt.subplots(figsize=(7.0, 1.45))
ax.set_xlim(0, 100); ax.set_ylim(7, 29); ax.axis("off")


def box(x, y, w, h, text, color="#f2f2f2", edge="#9a9a9a", weight="normal"):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                                                   fc=color, ec=edge, lw=0.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.3, fontweight=weight)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "-|>", "color": "#777777", "lw": 0.6,
                                                              "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})


box(0.4, 18, 16.6, 9, "OpenMathReasoning-\nmini, 19,252 rows,\nCC BY 4.0")
box(19.5, 18, 13, 9, "numeric answers,\ntemplate-key split")
box(35.5, 22.5, 14, 5, "train, validation")
box(35.5, 15.5, 14, 5, "test 200, fresh 50")
box(35.5, 8.5, 14, 5, "retrieval bank")
box(52.5, 22.5, 13, 5, "QLoRA, T4, NF4", color="#dfe7f7", edge=BLUE)
box(68.5, 22.5, 13, 5, "merge bf16, GGUF", color="#dfe7f7", edge=BLUE)
box(84.5, 22.5, 15, 5, "Ollama Q4 and Q8", color="#dfe7f7", edge=BLUE)
box(52.5, 8.5, 29, 9.5, "five conditions, same test set, 900 tokens\nzero-shot, few-shot, retrieval,\nQLoRA, QLoRA + retrieval")
box(84.5, 8.5, 15, 9.5, "SymPy checker,\nlogs, tables\nand figures")
arrow(17.2, 22.5, 19.1, 22.5)
arrow(32.9, 24.5, 35.1, 25)
arrow(32.9, 21, 35.1, 18)
arrow(32.9, 19.5, 35.1, 11)
arrow(49.9, 25, 52.1, 25)
arrow(65.9, 25, 68.1, 25)
arrow(81.9, 25, 84.1, 25)
arrow(88, 22.1, 82.1, 17.6)
arrow(49.9, 18, 52.1, 15)
arrow(49.9, 11, 52.1, 11)
arrow(81.9, 13.2, 84.1, 13.2)
fig.tight_layout(pad=0.2)
fig.savefig(OUT / "fig_pipeline.pdf", metadata=PDF_META)
plt.close(fig)

# ---------- deployment facts (logs/model/, written by the commands in README) ----------
model_dir = LOGS / "model"
sha = model_dir / "gguf_sha256.txt"
ver = model_dir / "ollama_version.txt"
if sha.exists():
    for line in sha.read_text().split("\n"):
        if line.strip():
            digest, fname = line.split()[0], line.split()[-1]
            key = "ShaQeight" if "Q8" in fname else "ShaQfour"
            macro(key, "\\texttt{" + digest[:16] + "}")
else:
    missing.append("logs/model/gguf_sha256.txt")
    macro("ShaQfour", "\\textit{pending}"); macro("ShaQeight", "\\textit{pending}")
if ver.exists():
    macro("OllamaVersion", ver.read_text().strip().split()[-1])
else:
    missing.append("logs/model/ollama_version.txt")
    macro("OllamaVersion", "\\textit{pending}")

# ---------- write the macros ----------
with open(OUT / "numbers.tex", "w", encoding="utf-8") as f:
    f.write("% Generated by src/generate_figures.py from logs/. Do not edit by hand.\n")
    for k in sorted(macros):
        f.write(f"\\newcommand{{\\{k}}}{{{macros[k]}}}\n")
n_tab = len(list(OUT.glob("tab_*.tex")))
n_fig = len(list(OUT.glob("fig_*.pdf")))
print(f"wrote {len(macros)} numbers, {n_tab} tables and {n_fig} figures to {OUT.relative_to(ROOT)}")
if missing:
    print("not yet in logs/ (shown as pending in the paper):", ", ".join(sorted(set(missing))))
