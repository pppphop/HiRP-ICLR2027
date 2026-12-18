"""Class schedules, dataset-local labels and frozen feature packs."""

import csv
from pathlib import Path

import torch
import torch.nn.functional as F

PROTOCOLS = Path(__file__).resolve().parent / "protocols"
STREAMS = {
    "whole4": ("whole4_primary.tsv", "classes_seed88.tsv"),
    "whole6": ("whole6_seed88.tsv", "classes_whole6_seed88.tsv"),
    "global10": ("grouped10_seed88.tsv", "classes_seed88.tsv"),
}
HELD_OUT = ("history", "computer", "instagram")


def read_table(name):
    with (PROTOCOLS / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def schedule(stream):
    stages, classes = STREAMS[stream]
    mapping = {}
    for row in read_table(classes):
        ids = mapping.setdefault(row["dataset"], {})
        ids[int(row["local_class_id"])] = int(row["global_id"])
    maps = {name: torch.tensor([ids[i] for i in range(len(ids))])
            for name, ids in mapping.items()}
    tasks = []
    for row in read_table(stages):
        ids = [int(i) for i in row["class_ids"].split(",")]
        tasks.append((row["dataset"], ids))
    return tasks, maps


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def features(cache, name, split):
    data = load(cache / name / f"{split}.pt")
    return F.pad(data["h"].float(), (0, 1), value=1.), data["y"].long().flatten()


def task_data(cache, tasks, maps, split):
    # Each graph can supply several consecutive tasks in the ten-task stream.
    last = None
    for name, ids in tasks:
        if name != last:
            h, local = features(cache, name, split)
            labels = maps[name][local]
            last = name
        keep = torch.isin(labels, torch.tensor(ids))
        if not keep.any():
            raise ValueError(f"No {split} examples for {name} classes {ids}")
        yield h[keep], labels[keep]
