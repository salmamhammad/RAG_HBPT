# phase2_encoder/brain_gnn.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data, Batch

class BrainGNN(nn.Module):
    def __init__(self, in_dim: int = 116, hidden_dim: int = 256, out_dim: int = 768, num_heads: int = 4):
        """
        Args:
            in_dim: number of brain regions (nodes). Default 116 (AAL atlas).
            hidden_dim: hidden size for GAT layers.
            out_dim: final embedding dimension (E_fc).
            num_heads: number of attention heads per GAT layer.
        """
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=num_heads, concat=True)
        self.conv2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False)
        self.lin = nn.Linear(hidden_dim, out_dim)

    def forward(self, fc_matrix: torch.Tensor) -> torch.Tensor:
        """
        fc_matrix: (batch, N, N) – connectivity matrix.
        Returns: (batch, out_dim)
        """
        batch_size, N, _ = fc_matrix.shape
        # Create edges from the FC matrix (thresholding or using absolute values)
        # For simplicity, we treat all positive connections as edges with weights.
        # We'll build a graph for each sample in the batch.
        graph_list = []
        for b in range(batch_size):
            mat = fc_matrix[b]  # (N, N)
            # Use a threshold to sparsify (optional)
            edge_index = torch.nonzero(mat > 0.1).t().contiguous()  # (2, E)
            edge_weight = mat[mat > 0.1]  # (E,)
            # Node features: we can use identity (one-hot) or use the row/column stats.
            # Here we use a linear projection of the connectivity profile per node.
            x = mat  # (N, N) – we can use the row as node features, but we need in_dim.
            # Actually, we want node features of size in_dim. We'll use the diagonal? 
            # Better: use the mean connectivity to each region? Or we can use a learnable embedding per node.
            # Simple: use the row vector (N) as node feature. But that would be N per node, not in_dim.
            # We'll use a projection: we'll create node features as a linear combination of connectivity to all nodes.
            # Option: use a learnable embedding for each node (node_id). That would be in_dim.
            # Let's use node IDs via embedding, but we need in_dim to match N.
            # We'll simplify: use a linear layer to project the row to in_dim.
            # Actually, we can set in_dim = N (number of regions). Then x is the row vector.
            # That is common: node feature is the connectivity pattern.
            x = mat  # (N, N)
            # Edge weights are used as attention weights in GAT? GAT uses edge attributes.
            # For simplicity, we create a Data object.
            data = Data(x=x, edge_index=edge_index, edge_attr=edge_weight.unsqueeze(1))
            graph_list.append(data)
        batch = Batch.from_data_list(graph_list)
        # Forward through GAT
        x = self.conv1(batch.x, batch.edge_index)  # (total_nodes, hidden_dim*heads)
        x = F.elu(x)
        x = self.conv2(x, batch.edge_index)        # (total_nodes, hidden_dim)
        x = F.elu(x)
        # Global pooling
        x = global_mean_pool(x, batch.batch)       # (batch, hidden_dim)
        x = self.lin(x)                            # (batch, out_dim)
        return x
    
    