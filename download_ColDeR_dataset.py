"""
Script tải đầy đủ dataset ColDeR từ HuggingFace
Dataset: mohsenfayyaz/ColDeR

Chạy: python download_ColDeR_dataset.py
"""

import os
import json
import pandas as pd
from pathlib import Path

# --- CẤU HÌNH ---
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ColDeR_dataset")

# Tất cả subsets trong dataset ColDeR
SUBSETS = [
    "foil",               # §3.4 - Foil vs Evidence (kết hợp bias)
    "answer_importance",   # §3.3.1 - Answer Importance
    "brevity_bias",        # §3.3.4 - Brevity Bias
    "position_bias",       # §3.3.2 - Position Bias
    "literal_bias",        # §3.3.3 - Literal Bias
    "repetition_bias",     # §3.3.5 - Repetition Bias
    "poison",              # §3.5 - RAG Poisoning
]

def download_from_hf():
    """Tải dataset từ HuggingFace Hub"""
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    print("=" * 60)
    print("📥 Tải dataset ColDeR từ HuggingFace")
    print(f"📁 Lưu vào: {SAVE_DIR}")
    print("=" * 60)
    
    # Thử dùng HF datasets library trước
    try:
        from datasets import load_dataset
        print("\n✅ Dùng HuggingFace datasets library")
        
        for subset in SUBSETS:
            print(f"\n--- Đang tải: {subset} ---")
            try:
                ds = load_dataset("mohsenfayyaz/ColDeR", subset, split="test")
                
                # Lưu thành JSONL
                output_path = os.path.join(SAVE_DIR, f"{subset}.jsonl")
                ds.to_json(output_path)
                
                # Thông tin
                print(f"  ✅ {len(ds)} samples → {output_path}")
                print(f"  📋 Columns: {ds.column_names}")
                
            except Exception as e:
                print(f"  ⚠️ Lỗi khi tải {subset}: {e}")
                print(f"  → Thử tải trực tiếp từ URL...")
                download_from_url(subset)
        
    except ImportError:
        print("\n⚠️ Không có thư viện 'datasets'. Tải trực tiếp từ URL...")
        for subset in SUBSETS:
            download_from_url(subset)
    
    print("\n" + "=" * 60)
    print("✅ Hoàn tất!")
    verify_dataset()

def download_from_url(subset):
    """Tải trực tiếp từ URL nếu không có datasets library"""
    import urllib.request
    
    url = f"https://huggingface.co/datasets/mohsenfayyaz/ColDeR/resolve/main/test/{subset}.jsonl"
    output_path = os.path.join(SAVE_DIR, f"{subset}.jsonl")
    
    print(f"\n--- Tải từ URL: {subset} ---")
    try:
        urllib.request.urlretrieve(url, output_path)
        # Đếm số dòng
        with open(output_path) as f:
            n_lines = sum(1 for _ in f)
        print(f"  ✅ {n_lines} samples → {output_path}")
    except Exception as e:
        print(f"  ❌ Lỗi: {e}")

def verify_dataset():
    """Kiểm tra dataset đã tải đầy đủ"""
    print("\n" + "=" * 60)
    print("🔍 Kiểm tra dataset")
    print("=" * 60)
    
    all_ok = True
    for subset in SUBSETS:
        filepath = os.path.join(SAVE_DIR, f"{subset}.jsonl")
        if os.path.exists(filepath):
            df = pd.read_json(filepath, lines=True)
            
            # Kiểm tra columns quan trọng
            has_query = "query" in df.columns
            has_d1 = "document_1" in df.columns
            has_d2 = "document_2" in df.columns
            
            status = "✅" if (has_query and has_d1 and has_d2 and len(df) == 250) else "⚠️"
            if status == "⚠️":
                all_ok = False
            
            print(f"  {status} {subset:25s} | {len(df):4d} samples | query={has_query} | D1={has_d1} | D2={has_d2}")
            
            # Hiển thị ví dụ đầu tiên
            if has_query:
                print(f"     Ví dụ query: \"{df['query'].iloc[0][:80]}...\"")
        else:
            print(f"  ❌ {subset:25s} | KHÔNG TÌM THẤY FILE")
            all_ok = False
    
    if all_ok:
        print(f"\n🎉 Dataset hoàn chỉnh! Tất cả 7 subsets × 250 samples")
    else:
        print(f"\n⚠️ Có vấn đề với một số subsets. Kiểm tra lại.")
    
    print(f"\n📁 Đường dẫn: {SAVE_DIR}")

if __name__ == "__main__":
    download_from_hf()
