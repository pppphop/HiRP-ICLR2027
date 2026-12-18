"""Frozen GraphCLIP-tiny encoders for the checkpoint by Zhu et al."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GPSConv, SAGEConv, global_mean_pool
from transformers import AutoConfig, AutoModel, AutoTokenizer


class GraphEncoder(nn.Module):
    """GraphCLIP up to the concatenated mean and center-node representation."""

    def __init__(self):
        super().__init__()
        self.node_emb = nn.Linear(384, 1016)
        self.pe_norm = nn.BatchNorm1d(32)
        self.pe_lin = nn.Linear(32, 8)
        self.convs = nn.ModuleList(
            GPSConv(1024, SAGEConv(1024, 1024), heads=8, attn_type="multihead",
                    attn_kwargs={"dropout": 0.0})
            for _ in range(12)
        )

    def forward(self, batch):
        pos = self.pe_lin(self.pe_norm(batch.pe))
        x = torch.cat((self.node_emb(batch.x.squeeze(-1)), pos), dim=1)
        for layer in self.convs:
            x = layer(x, batch.edge_index, batch.batch)
        pooled = global_mean_pool(x, batch.batch)
        return torch.cat((pooled, x[batch.root_n_index.view(-1)]), dim=1)


def load_graphclip(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    graph = GraphEncoder()
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    text = AutoModel.from_config(AutoConfig.from_pretrained(model_id))
    for prefix, model in [("graph_model", graph), ("text_model", text)]:
        model.load_state_dict({k: state[f"{prefix}.{k}"] for k in model.state_dict()})
        model.requires_grad_(False).eval().to(device)
    weight = state["graph_model.mlp.0.weight"]
    bias = state["graph_model.mlp.0.bias"]
    readout = torch.cat((weight, bias[:, None]), dim=1).float()
    return graph, text, tokenizer, readout, state["logit_scale"].exp().item()


@torch.no_grad()
def encode_text(model, tokenizer, prompts, device):
    tokens = tokenizer(prompts, padding=True, truncation=True, max_length=512,
                       return_tensors="pt").to(device)
    mask = tokens.attention_mask.unsqueeze(-1).float()
    hidden = model(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask)
    pooled = (hidden.last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
    return F.normalize(pooled, dim=1).cpu()
