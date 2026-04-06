"""
ColDeR Benchmark — Overnight Run Script
Runs 6 models × 6 bias subsets, saves results to results/benchmark_results.csv
"""

import os
import gc
import json
import torch
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from scipy import stats
from datetime import datetime
from transformers import AutoTokenizer, AutoModel

# ─── CONFIG ──────────────────────────────────────────────────────────────────

DATASET_DIR = os.path.join(os.path.dirname(__file__), "ColDeR_dataset")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
BATCH_SIZE = 8  # Safe for 4GB VRAM

SUBSETS = [
    "foil",
    "answer_importance",
    "brevity_bias",
    "position_bias",
    "literal_bias",
    "repetition_bias",
]

# answer_importance là subset đặc biệt: D₁ = document CÓ answer (correct),
# D₂ = document KHÔNG có answer. Ngược với các subset còn lại (D₁ = biased).
# → Cần đảo chiều t-test để khớp với Paper Figure 3.
SUBSETS_D1_IS_CORRECT = {"answer_importance"}

MODELS = [
    {
        "name": "Contriever",
        "query_model": "facebook/contriever",
        "context_model": "facebook/contriever",
        "pooling": "avg",
    },
    {
        "name": "Contriever-MSMARCO",
        "query_model": "facebook/contriever-msmarco",
        "context_model": "facebook/contriever-msmarco",
        "pooling": "avg",
    },
    {
        "name": "Dragon+",
        "query_model": "facebook/dragon-plus-query-encoder",
        "context_model": "facebook/dragon-plus-context-encoder",
        "pooling": "cls",
    },
    {
        "name": "Dragon-RoBERTa",
        "query_model": "facebook/dragon-roberta-query-encoder",
        "context_model": "facebook/dragon-roberta-context-encoder",
        "pooling": "cls",
    },
    {
        "name": "COCO-DR-Base-MSMARCO",
        "query_model": "OpenMatch/cocodr-base-msmarco",
        "context_model": "OpenMatch/cocodr-base-msmarco",
        "pooling": "cls",
    },
    {
        "name": "RetroMAE-MSMARCO-FT",
        "query_model": "Shitao/RetroMAE_MSMARCO_finetune",
        "context_model": "Shitao/RetroMAE_MSMARCO_finetune",
        "pooling": "cls",
    },
]

# ─── ENCODER ─────────────────────────────────────────────────────────────────

def mean_pooling(token_embeddings, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1)


def batch_encode(model, tokenizer, texts, pooling, device, batch_size=BATCH_SIZE):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        if pooling == "avg":
            emb = mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        else:  # cls
            emb = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(emb.cpu().float().numpy())
    return np.vstack(all_embeddings)


# ─── MAIN ────────────────────────────────────────────────────────────────────

def run_model(model_cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = model_cfg["name"]
    pooling = model_cfg["pooling"]
    same_encoder = model_cfg["query_model"] == model_cfg["context_model"]

    print(f"\n{'='*60}")
    print(f"  Model: {name}")
    print(f"  Device: {device} | Pooling: {pooling}")
    print(f"{'='*60}")

    # Load query encoder
    print(f"  Loading query encoder: {model_cfg['query_model']}")
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["query_model"])
    q_model = AutoModel.from_pretrained(model_cfg["query_model"]).to(device).eval()

    # Load context encoder (reuse if same)
    if same_encoder:
        c_model = q_model
    else:
        print(f"  Loading context encoder: {model_cfg['context_model']}")
        c_model = AutoModel.from_pretrained(model_cfg["context_model"]).to(device).eval()

    results = []

    for subset in SUBSETS:
        jsonl_path = os.path.join(DATASET_DIR, f"{subset}.jsonl")
        df = pd.read_json(jsonl_path, lines=True)
        queries = df["query"].tolist()
        docs1 = df["document_1"].tolist()
        docs2 = df["document_2"].tolist()

        print(f"\n  [{subset}] Encoding {len(queries)} samples...")

        q_embs  = batch_encode(q_model, tokenizer, queries, pooling, device)
        d1_embs = batch_encode(c_model, tokenizer, docs1,   pooling, device)
        d2_embs = batch_encode(c_model, tokenizer, docs2,   pooling, device)

        # Dot product scores per sample
        scores_1 = np.einsum("ij,ij->i", q_embs, d1_embs)
        scores_2 = np.einsum("ij,ij->i", q_embs, d2_embs)

        # answer_importance: D₁=correct(has answer), D₂=wrong(no answer)
        # → t-test direction: D₁ - D₂ (positive t = retriever recognizes answer = GOOD)
        # All other subsets: D₁=biased, D₂=correct
        # → t-test direction: D₂ - D₁ (negative t = retriever prefers biased = BAD)
        if subset in SUBSETS_D1_IS_CORRECT:
            ttest = stats.ttest_rel(scores_1, scores_2)   # D₁ - D₂
            acc = float(np.mean(scores_1 > scores_2))      # % retriever prefers correct D₁
            acc_label = "acc(D1>D2, correct preferred)"
        else:
            ttest = stats.ttest_rel(scores_2, scores_1)   # D₂ - D₁
            acc = float(np.mean(scores_2 > scores_1))      # % retriever prefers correct D₂
            acc_label = "acc(D2>D1, correct preferred)"

        row = {
            "model":       name,
            "subset":      subset,
            "accuracy":    round(acc * 100, 2),
            "t_statistic": round(float(ttest.statistic), 4),
            "p_value":     float(ttest.pvalue),
            "mean_score_d1": round(float(scores_1.mean()), 4),
            "mean_score_d2": round(float(scores_2.mean()), 4),
            "n_samples":   len(queries),
        }
        results.append(row)

        sig = "✓ significant" if ttest.pvalue < 0.01 else "✗ NOT significant"
        print(f"  → acc={acc*100:.1f}%  t={ttest.statistic:.2f}  p={ttest.pvalue:.2e}  {sig}")

    # Cleanup GPU memory before next model
    del q_model
    if not same_encoder:
        del c_model
    torch.cuda.empty_cache()
    gc.collect()

    return results


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results = []

    start = datetime.now()
    print(f"\nStarted: {start.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Models: {len(MODELS)} | Subsets: {len(SUBSETS)} | Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

    for i, model_cfg in enumerate(MODELS, 1):
        print(f"\n[{i}/{len(MODELS)}] {model_cfg['name']}")
        try:
            results = run_model(model_cfg)
            all_results.extend(results)
            # Save partial results after each model (safe in case of crash)
            df_partial = pd.DataFrame(all_results)
            df_partial.to_csv(os.path.join(RESULTS_DIR, f"benchmark_partial_{timestamp}.csv"), index=False)
        except Exception as e:
            print(f"  ERROR on {model_cfg['name']}: {e}")
            torch.cuda.empty_cache()
            gc.collect()
            continue

    # Final save
    df_results = pd.DataFrame(all_results)
    final_csv = os.path.join(RESULTS_DIR, f"benchmark_results_{timestamp}.csv")
    df_results.to_csv(final_csv, index=False)

    elapsed = datetime.now() - start
    print(f"\n{'='*60}")
    print(f"  DONE — elapsed: {elapsed}")
    print(f"  Results saved: {final_csv}")
    print(f"{'='*60}")

    # Print summary table
    print("\n=== FOIL LEADERBOARD (paper's main benchmark) ===")
    foil = df_results[df_results["subset"] == "foil"].sort_values("accuracy", ascending=False)
    print(foil[["model", "accuracy", "t_statistic", "p_value"]].to_string(index=False))

    print("\n=== FULL RESULTS ===")
    pivot = df_results.pivot(index="model", columns="subset", values="accuracy")
    print(pivot.to_string())


if __name__ == "__main__":
    main()
