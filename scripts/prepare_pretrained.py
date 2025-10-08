import os
import sys

def main():
    target_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "pretrained", "codebert-base"))
    os.makedirs(target_dir, exist_ok=True)
    print("Preparing local pretrained into:", target_dir, flush=True)

    # Only use local cache; do NOT try to download (offline-friendly)
    try:
        from transformers import AutoTokenizer, AutoModel
    except Exception as e:
        print("ERROR: transformers not available:", e, flush=True)
        sys.exit(1)

    try:
        tok = AutoTokenizer.from_pretrained("microsoft/codebert-base", local_files_only=True)
        tok.save_pretrained(target_dir)
        print("Saved tokenizer.", flush=True)
    except Exception as e:
        print("ERROR: Cannot find local cached tokenizer for microsoft/codebert-base.", flush=True)
        print("Hint: If this is the first time, you need to pre-download the model on a machine with internet,", flush=True)
        print("then copy the entire directory to:", target_dir, flush=True)
        print("Detail:", e, flush=True)
        sys.exit(2)

    try:
        base = AutoModel.from_pretrained("microsoft/codebert-base", local_files_only=True)
        base.save_pretrained(target_dir)
        print("Saved base model.", flush=True)
    except Exception as e:
        print("ERROR: Cannot find local cached base model for microsoft/codebert-base.", flush=True)
        print("Hint: If this is the first time, you need to pre-download the model on a machine with internet,", flush=True)
        print("then copy the entire directory to:", target_dir, flush=True)
        print("Detail:", e, flush=True)
        sys.exit(3)

    # Verify files
    expected = ["config.json", "tokenizer.json"]
    missing = [f for f in expected if not os.path.exists(os.path.join(target_dir, f))]
    if missing:
        print("WARNING: Missing files:", missing, flush=True)
    print("Prepared OK:", target_dir, flush=True)

if __name__ == "__main__":
    main()
