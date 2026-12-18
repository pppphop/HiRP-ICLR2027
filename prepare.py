"""Extract frozen features from GraphCLIP target graphs in fixed split order."""

import argparse
import json
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import AddRandomWalkPE
from torch_geometric.utils import k_hop_subgraph, to_undirected

from graphclip import encode_text, load_graphclip
from protocol import HELD_OUT, PROTOCOLS


class EgoGraphs:
    def __init__(self, root, name):
        # GraphCLIP stores trusted PyG Data objects, not plain state dicts.
        self.data = torch.load(root / "processed_data" / f"{name}.pt",
                               map_location="cpu", weights_only=False)
        path = root / "target_data" / f"{name}.json"
        if name == "cora" and not path.exists():
            self.records = None
            self.edges = to_undirected(self.data.edge_index)
        else:
            self.records = json.loads(path.read_text(encoding="utf-8"))
        self.pe = AddRandomWalkPE(walk_length=32, attr_name="pe")

    def __len__(self):
        return len(self.data.y) if self.records is None else len(self.records)

    def __getitem__(self, index):
        root = index
        if self.records is None:
            _, edges, _, _ = k_hop_subgraph([root], 3, self.edges, num_nodes=len(self))
        else:
            record = self.records[index]
            if int(record.get("id", index)) != root:
                raise ValueError("Target graphs must be ordered by original node ID")
            edges = torch.tensor(record["graph"], dtype=torch.long)
        if not edges.numel():
            edges = torch.tensor([[root], [root]])
        elif edges.shape[0] != 2:
            edges = edges.T
        nodes = torch.unique(torch.cat((edges.flatten(), torch.tensor([root]))))
        graph = Data(x=self.data.x[nodes].float(), y=self.data.y[root].view(1),
                     edge_index=torch.searchsorted(nodes, edges.contiguous()),
                     root_n_index=torch.searchsorted(nodes, root).view(1))
        return self.pe(graph)


@torch.no_grad()
def extract(model, data, indices, batch_size, device):
    graphs = torch.utils.data.Subset(data, sorted(indices))
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    features, labels = [], []
    for batch in loader:
        labels.append(batch.y.cpu().long().flatten())
        features.append(model(batch.to(device)).cpu())
    return {"h": torch.cat(features), "y": torch.cat(labels)}


def prepare(root, cache, datasets, batch_size, device):
    checkpoint = root / "checkpoints" / "pretrained_graphclip.pt"
    graph, text, tokenizer, weight, scale = load_graphclip(checkpoint, device)
    cache.mkdir(exist_ok=True, parents=True)
    banks = json.loads((PROTOCOLS / "class_texts.json").read_text(encoding="utf-8"))
    text_banks = {}
    for manifest, rows in banks["class_banks"].items():
        prompts = [row["text"] for row in rows]
        text_banks[manifest] = encode_text(text, tokenizer, prompts, device)
    torch.save({"weight": weight, "scale": scale, "banks": text_banks}, cache / "graphclip.pt")

    unseen = json.loads((PROTOCOLS / "zero_shot.json").read_text(encoding="utf-8"))
    for name in datasets:
        target = cache / name
        target.mkdir(exist_ok=True)
        data = EgoGraphs(root, name)
        protocol = json.loads((PROTOCOLS / "splits" / f"{name}.json").read_text())
        if len(data) != protocol["node_count"] or len(data.data.y) != len(data):
            raise ValueError(f"{name}: graph count differs from the paper split")
        if name in unseen:
            bank = encode_text(text, tokenizer, unseen[name], device)
            torch.save(bank, target / "text.pt")
        splits = ["test"] if name in unseen else ["train", "validation", "test"]
        for split in splits:
            ids = protocol[f"{split}_indices"]
            print(f"Encoding {name}/{split} ({len(ids)} graphs)", flush=True)
            pack = extract(graph, data, ids, batch_size, device)
            torch.save(pack, target / f"{split}.pt")
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="GraphCLIP checkout")
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    targets = ["cora", "citeseer", "wikics", "photo"]
    parser.add_argument("--datasets", nargs="+", default=targets, choices=[*targets, *HELD_OUT])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    prepare(args.root, args.cache, args.datasets, args.batch_size, args.device)
