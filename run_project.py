"""Run the complete MovieLens recommendation workflow from project root."""
import argparse
from src.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild cached dataset/model inputs.")
    args = parser.parse_args()
    run_pipeline(force=args.force)
