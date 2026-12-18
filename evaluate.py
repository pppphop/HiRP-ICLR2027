"""Evaluate task-hidden classification and optional held-out transfer."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from protocol import HELD_OUT, features, load, schedule, task_data


@torch.no_grad()
def accuracy(x, y, w, text, scale):
    correct = 0
    for h, labels in zip(x.split(4096), y.split(4096)):
        scores = scale * F.normalize(h.to(w.device) @ w.T, dim=1) @ text.T
        correct += (scores.argmax(1).cpu() == labels).sum().item()
    return 100 * correct / len(y)


def evaluate(checkpoint, cache, device, split, zero_shot):
    state = load(checkpoint)
    tasks, maps = schedule(state["stream"])
    weights = state["weights"]
    tasks = tasks[:len(weights) - 1]
    text = state["text"].to(device)
    scale = state["scale"]
    rows, counts = [[] for _ in tasks], []
    # The test task is used only for reporting, never for selecting candidates.
    for j, (x, y) in enumerate(task_data(cache, tasks, maps, split)):
        counts.append(len(y))
        for i in range(j, len(tasks)):
            candidates = text[:tasks[i][1][-1] + 1]
            rows[i].append(accuracy(x, y, weights[i + 1].to(device), candidates, scale))

    last = rows[-1]
    changes = [last[j] - rows[j][j] for j in range(len(last) - 1)]
    result = {
        "stream": state["stream"], "seed": state["seed"], "split": split,
        "FA": sum(n * v for n, v in zip(counts, last)) / sum(counts),
        "AA": sum(last) / len(last),
        "signed_AF": sum(changes) / len(changes) if changes else None,
        "accuracy_by_stage": rows,
    }
    if zero_shot:
        result["zero_shot"] = {}
        for name in zero_shot:
            x, y = features(cache, name, "test")
            bank = load(cache / name / "text.pt").to(device)
            result["zero_shot"][name] = [
                accuracy(x, y, w.to(device), bank, scale) for w in weights
            ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--zero-shot", choices=HELD_OUT, nargs="+")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.zero_shot and args.split != "test":
        parser.error("Held-out domains use the test split only.")
    torch.set_num_threads(4)
    metrics = evaluate(args.checkpoint, args.cache, args.device, args.split, args.zero_shot)
    report = json.dumps(metrics, indent=2)
    print(report)
    target = args.checkpoint.with_name(f"{args.split}.json")
    target.write_text(report + "\n", encoding="utf-8")
