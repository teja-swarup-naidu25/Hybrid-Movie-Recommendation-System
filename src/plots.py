"""Build concise model-comparison visuals from the saved evaluation report."""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import REPORT_DIR, FIGURE_DIR


def create_model_plots():
    path = REPORT_DIR / "evaluation_summary_2023.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    frame = pd.DataFrame(data["models"]).sort_values("ndcg_at_k", ascending=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for metric, label in [("ndcg_at_k","NDCG@10"),("precision_at_k","Precision@10"),
                          ("recall_at_k","Recall@10"),("catalog_coverage","Catalog coverage")]:
        fig, ax = plt.subplots(figsize=(9,5))
        ax.barh(frame.model, frame[metric])
        ax.set_xlabel(label)
        ax.set_title(f"Model comparison — {label}")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"model_{metric}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
    return frame


if __name__ == "__main__":
    print(create_model_plots().to_string(index=False))
