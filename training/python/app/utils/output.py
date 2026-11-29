import base64
import json

import torch

from app.core.network import Batch, mark_rows

# Size of the probe
ProbeNodes = 5
ProbeTokens = 12
ProbeActions = 9


def save_checkpoint(model, optimizer, run):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, run / "checkpoint.pt")


def load_checkpoint(model, optimizer, run):
    state = torch.load(run / "checkpoint.pt")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])


def _encode(tensor):
    return base64.b64encode(tensor.detach().numpy().astype("<f4").tobytes()).decode("ascii")


def export_network(model, spec, path):
    """Write the network as src/ai/Network.ts reads it (NetworkFile).

    The probe is a random position on a line of nodes with the outputs this
    model gives it, for the reader to check its own forward pass against. A
    node's mark is its place among the nodes, as in the reader's forward pass.
    """
    neighbors = [[n for n in (i - 1, i + 1) if 0 <= n < ProbeNodes] for i in range(ProbeNodes)]
    nodes = torch.randn(ProbeNodes, spec["nodeSize"])
    globals_ = torch.randn(spec["globalSize"])
    tokens = torch.randn(ProbeTokens, spec["tokenSize"])
    token_nodes = torch.randint(0, ProbeNodes, (ProbeTokens,))
    actions = torch.randn(ProbeActions, spec["actionSize"])
    references = torch.stack([
        torch.randint(-1, ProbeTokens, (ProbeActions,)),
        torch.randint(-1, ProbeNodes, (ProbeActions,)),
        torch.randint(-1, ProbeNodes, (ProbeActions,)),
        torch.randint(-1, ProbeTokens, (ProbeActions,)),
    ], dim=1)
    batch = Batch(
        globals_.unsqueeze(0),
        nodes,
        torch.zeros(ProbeNodes, dtype=torch.int64),
        mark_rows(torch.arange(ProbeNodes), spec["markSize"]),
        torch.tensor([[node, neighbor] for node, near in enumerate(neighbors) for neighbor in near]),
        tokens,
        token_nodes,
        actions,
        references,
        torch.zeros(ProbeActions, dtype=torch.int64),
    )
    with torch.no_grad():
        value, logits = model(batch)
    path.write_text(json.dumps({
        "spec": spec,
        "tensors": {name: _encode(tensor) for name, tensor in model.state_dict().items()},
        "probe": {
            "neighbors": neighbors,
            "nodes": _encode(nodes),
            "globals": _encode(globals_),
            "tokens": _encode(tokens),
            "tokenNodes": token_nodes.tolist(),
            "actions": _encode(actions),
            "references": references.flatten().tolist(),
            "valueLogit": value[0].item(),
            "logits": logits.tolist(),
        },
    }))
