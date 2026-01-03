import warnings
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names*"
)

import numpy as np
from metaflow import Flow

FLOW_NAME = "FraudDetection"

def decide(prob: float,
           review_th: float = 0.50,
           block_th: float = 0.90) -> str:
    if prob >= block_th:
        return "BLOCK"
    elif prob >= review_th:
        return "REVIEW"
    else:
        return "APPROVE"

def main():
    run = Flow(FLOW_NAME).latest_run
    d = run.data

    model = d.model
    Xva = d.Xva
    yva = np.asarray(d.y_val)

    best_it = getattr(model, "best_iteration_", None)
    if best_it and best_it > 0:
        probs = model.predict_proba(Xva, num_iteration=best_it)[:, 1]
    else:
        probs = model.predict_proba(Xva)[:, 1]

    print("First 10 probabilities:", probs[:10].round(5).tolist())
    print("First 10 labels:", yva[:10].tolist())

    print("\nDecisions (first 10):")
    for i in range(10):
        print(f"idx={i:4d}  p={probs[i]:.4f}  y={int(yva[i])}  → {decide(probs[i])}")

    topk = 10
    idx = np.argsort(-probs)[:topk]

    print(f"\nTop {topk} highest-risk transactions:")
    for i in idx:
        print(f"idx={i:6d}  p={probs[i]:.4f}  y={int(yva[i])}  → {decide(probs[i])}")

    actions = [decide(p) for p in probs]
    unique, counts = np.unique(actions, return_counts=True)
    print("\nAction counts:")
    for u, c in zip(unique, counts):
        print(f"{u}: {c}")

if __name__ == "__main__":
    main()
