import torch
import torch.nn as nn

# Divisor of the sum of a position's node states, which grows with the map
SumScale = 16


def mark_rows(numbers, size):
    """The marks with the given numbers [nodes] as rows [nodes, size]: a number's binary digits, lowest first."""
    return ((numbers.unsqueeze(1) >> torch.arange(size)) & 1).float()


class Batch:
    """Positions laid end to end: the rows of all their nodes, tokens and actions, with indices into those rows.

    globals_ [positions, global size]; nodes [nodes, node size] with
    node_positions [nodes], the position of each node, and marks [nodes, mark
    size], a mark per node that no other node of its position has; edges
    [edges, 2], a node and one of its neighbors; tokens [tokens, token size]
    with token_nodes [tokens], the node of each token; actions [actions, action
    size] with references [actions, 4], the source token, source node, target
    node and target token of each action, -1 for none, and action_positions
    [actions], the position of each action.
    """

    def __init__(self, globals_, nodes, node_positions, marks, edges, tokens, token_nodes, actions, references, action_positions):
        self.globals = globals_
        self.nodes = nodes
        self.node_positions = node_positions
        self.marks = marks
        self.edges = edges
        self.tokens = tokens
        self.token_nodes = token_nodes
        self.actions = actions
        self.references = references
        self.action_positions = action_positions


class Network(nn.Module):
    """
    The network: a value and a logit per action of a position
    (encoding in src/ai/Encoding.ts).

      e = relu(token(t))                                                 per token
      h = relu(input([node row, mark, sum of the node's e, global row])) per node
      h = h + relu(own_k(h) + neighbor_k(sum of neighbors' h)
                   + everywhere_k(pool(h)))                              layers times
      g = relu(summary(pool(h)))                                         per position
      value logit = value(g)
      z = relu(source_token(e) + source_node(h) + target_node(h) + target_token(e)
               + context(g) + action(action row))                        per action,
          each term of the entity the action refers to, absent without one
      action logit = score(relu(hidden(z)))

      pool(h) = [sum of h / SumScale, mean of h, max of h] over the position's nodes

    What makes 2 different positions different inputs of every later step: the
    sums keep the number of neighbors and of nodes, which a mean loses; pool(h)
    in every layer carries every node's state to every node, however far apart
    they are; and the marks tell apart nodes whose rows and surroundings are
    equal, which message passing alone cannot
    (training/scripts/test/testSeparation.ts).

    src/ai/Network.ts reproduces this forward pass from the exported
    parameters, by their names here.
    """

    def __init__(self, spec):
        """spec: the row widths nodeSize, globalSize, tokenSize and actionSize, the mark width markSize, and hidden and layers."""
        super().__init__()
        hidden = spec["hidden"]
        layers = range(spec["layers"])
        self.token = nn.Linear(spec["tokenSize"], hidden)
        self.input = nn.Linear(spec["nodeSize"] + spec["markSize"] + hidden + spec["globalSize"], hidden)
        self.own = nn.ModuleList(nn.Linear(hidden, hidden) for _ in layers)
        self.neighbor = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in layers)
        self.everywhere = nn.ModuleList(nn.Linear(3 * hidden, hidden, bias=False) for _ in layers)
        self.summary = nn.Linear(3 * hidden, hidden)
        self.value = nn.Linear(hidden, 1)
        self.source_token = nn.Linear(hidden, hidden, bias=False)
        self.source_node = nn.Linear(hidden, hidden, bias=False)
        self.target_node = nn.Linear(hidden, hidden, bias=False)
        self.target_token = nn.Linear(hidden, hidden, bias=False)
        self.context = nn.Linear(hidden, hidden, bias=False)
        self.action = nn.Linear(spec["actionSize"], hidden)
        self.hidden = nn.Linear(hidden, hidden)
        self.score = nn.Linear(hidden, 1)

    def forward(self, batch):
        """Value logits [positions] and action logits [actions] of a batch."""
        positions = batch.globals.shape[0]
        nodes = batch.nodes.shape[0]
        width = self.token.out_features

        e = torch.relu(self.token(batch.tokens))
        pooled = torch.zeros(nodes, width).index_add(0, batch.token_nodes, e)
        h = torch.relu(self.input(torch.cat([batch.nodes, batch.marks, pooled, batch.globals[batch.node_positions]], dim=1)))

        counts = torch.zeros(positions).index_add(0, batch.node_positions, torch.ones(nodes)).unsqueeze(1)
        index = batch.node_positions.unsqueeze(1).expand(-1, width)

        def pool(h):
            total = torch.zeros(positions, width).index_add(0, batch.node_positions, h)
            peak = torch.zeros(positions, width).scatter_reduce(0, index, h, reduce="amax", include_self=False)
            return torch.cat([total / SumScale, total / counts, peak], dim=1)

        for own, neighbor, everywhere in zip(self.own, self.neighbor, self.everywhere):
            near = torch.zeros(nodes, width).index_add(0, batch.edges[:, 0], h[batch.edges[:, 1]])
            h = h + torch.relu(own(h) + neighbor(near) + everywhere(pool(h))[batch.node_positions])

        g = torch.relu(self.summary(pool(h)))
        value = self.value(g).squeeze(1)

        def referred(projection, rows, reference):
            # Row 0 stands for the absent entity: reference -1
            padded = torch.cat([torch.zeros(1, width), projection(rows)])
            return padded[reference + 1]

        z = torch.relu(
            referred(self.source_token, e, batch.references[:, 0])
            + referred(self.source_node, h, batch.references[:, 1])
            + referred(self.target_node, h, batch.references[:, 2])
            + referred(self.target_token, e, batch.references[:, 3])
            + self.context(g)[batch.action_positions]
            + self.action(batch.actions))
        logits = self.score(torch.relu(self.hidden(z))).squeeze(1)
        return value, logits
