"""Train HiRP in task order. Each stage sees only its current training labels."""

import argparse
from pathlib import Path

import torch

from hirp import HiRP
from protocol import PROTOCOLS, STREAMS, load, schedule, task_data


def train(cache, output, stream, seed, device, num_tasks=None):
    tasks, maps = schedule(stream)
    if num_tasks is not None and not 1 <= num_tasks <= len(tasks):
        raise ValueError(f"Choose between 1 and {len(tasks)} tasks for {stream}")
    tasks = tasks[:num_tasks]
    init = load(cache / "graphclip.pt")
    text = init["banks"][STREAMS[stream][1]]
    reference = load(PROTOCOLS / "reference.pt")
    model = HiRP(init["weight"].to(device), reference.to(device), init["scale"], seed)
    path = output / stream / f"seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    weights = [model.weight.cpu()]
    batches = task_data(cache, tasks, maps, "train")
    for i, ((name, ids), (x, y)) in enumerate(zip(tasks, batches), 1):
        print(f"Task {i}/{len(tasks)} · {name} · {len(y)} training examples", flush=True)
        model.fit_task(x.to(device), y.to(device), text[ids].to(device))
        weights.append(model.weight.cpu())

    # The first weight is the pretrained readout, used for the zero-shot baseline.
    torch.save({"stream": stream, "seed": seed, "weights": weights,
                "text": model.text.cpu(), "scale": model.scale}, path / "readouts.pt")
    print(path / "readouts.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", choices=STREAMS, default="whole4")
    parser.add_argument("--seed", type=int, default=88)
    parser.add_argument("--tasks", type=int, help="Stop after the first N tasks")
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(args.cache, args.output, args.stream, args.seed, args.device, args.tasks)
