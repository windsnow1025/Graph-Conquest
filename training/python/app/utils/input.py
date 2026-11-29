import numpy as np
import torch

from app.core.network import Batch, mark_rows

# Leading columns of a sample row: node count, edge count, token count, action count, index of the action taken,
# logarithm of its probability, value target, advantage, index of the scenario
SampleHeader = 9
# Leading column of a node row: mark
NodeHeader = 1
# Leading column of a token row: node
TokenHeader = 1
# Leading columns of an action row: source token, source node, target node, target token
ActionHeader = 4


def _starts(counts):
    """Where each span starts when spans of the given lengths are laid end to end."""
    return np.cumsum(counts) - counts


def _spans(starts, counts):
    """The rows of the given spans, laid end to end, and the span each row belongs to."""
    span = np.repeat(np.arange(len(counts)), counts)
    within = np.arange(counts.sum()) - np.repeat(_starts(counts), counts)
    return np.repeat(starts, counts) + within, span


class Samples:
    """The samples of a run's samples directory (layout in training/src/learning/Run.ts)."""

    def __init__(self, directory, spec):
        self.mark_size = spec["markSize"]

        def load(kind, width):
            files = sorted(directory.glob(f"*.{kind}.f32"))
            return np.concatenate([np.fromfile(file, dtype=np.float32) for file in files]).reshape(-1, width)

        samples = load("samples", SampleHeader + spec["globalSize"])
        self.node_counts, self.edge_counts, self.token_counts, self.action_counts, self.taken = (
            samples[:, column].astype(np.int64) for column in range(5))
        self.log_probabilities = samples[:, 5]
        self.targets = samples[:, 6]
        self.advantages = samples[:, 7]
        self.scenarios = samples[:, 8].astype(np.int64)
        self.globals = samples[:, SampleHeader:]
        nodes = load("nodes", NodeHeader + spec["nodeSize"])
        self.marks = nodes[:, 0].astype(np.int64)
        self.nodes = nodes[:, NodeHeader:]
        self.edges = load("edges", 2).astype(np.int64)
        tokens = load("tokens", TokenHeader + spec["tokenSize"])
        self.token_nodes = tokens[:, 0].astype(np.int64)
        self.tokens = tokens[:, TokenHeader:]
        actions = load("actions", ActionHeader + spec["actionSize"])
        self.references = actions[:, :ActionHeader].astype(np.int64)
        self.actions = actions[:, ActionHeader:]

        self.node_starts = _starts(self.node_counts)
        self.edge_starts = _starts(self.edge_counts)
        self.token_starts = _starts(self.token_counts)
        self.action_starts = _starts(self.action_counts)

    def __len__(self):
        return len(self.targets)

    def batch(self, indices):
        """The samples at the indices: their batch, and per position the row of the action taken among the batch's actions, the logarithm of its probability in the game, the value target, the advantage and the scenario."""
        node_rows, node_positions = _spans(self.node_starts[indices], self.node_counts[indices])
        edge_rows, edge_positions = _spans(self.edge_starts[indices], self.edge_counts[indices])
        token_rows, token_positions = _spans(self.token_starts[indices], self.token_counts[indices])
        action_rows, action_positions = _spans(self.action_starts[indices], self.action_counts[indices])
        node_base = _starts(self.node_counts[indices])
        token_base = _starts(self.token_counts[indices])
        action_base = _starts(self.action_counts[indices])

        references = self.references[action_rows]
        base = np.stack([token_base, node_base, node_base, token_base], axis=1)[action_positions]
        references = np.where(references >= 0, references + base, -1)

        batch = Batch(
            torch.from_numpy(self.globals[indices]),
            torch.from_numpy(self.nodes[node_rows]),
            torch.from_numpy(node_positions),
            mark_rows(torch.from_numpy(self.marks[node_rows]), self.mark_size),
            torch.from_numpy(self.edges[edge_rows] + node_base[edge_positions, None]),
            torch.from_numpy(self.tokens[token_rows]),
            torch.from_numpy(self.token_nodes[token_rows] + node_base[token_positions]),
            torch.from_numpy(self.actions[action_rows]),
            torch.from_numpy(references),
            torch.from_numpy(action_positions),
        )
        return (
            batch,
            torch.from_numpy(action_base + self.taken[indices]),
            torch.from_numpy(self.log_probabilities[indices]),
            torch.from_numpy(self.targets[indices]),
            torch.from_numpy(self.advantages[indices]),
            torch.from_numpy(self.scenarios[indices]),
        )
