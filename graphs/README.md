# Graph Resources

GraphGuard uses the Cora citation network obtained through the PyTorch Geometric Planetoid dataset interface.

## Original Dataset

The dataset can be obtained using:

```python
from torch_geometric.datasets import Planetoid

dataset = Planetoid(root="./data", name="Cora")
data = dataset[0]
```

## Structural Corruption

The experimental methodology includes:

- Random undirected edge addition and removal.
- Corruption rates of 5%, 10%, 20%, and 30%.
- Five graph realizations per corruption condition.
- Separate validation and final test corruption banks.
- Forty validation graph samples and forty test graph samples.

The graph generation procedure is available in the experiment notebook.

## Data Availability

The exact graph tensors used in the study have been preserved in a private research archive. They are not included in this repository pending verification of dataset redistribution permissions.

Regenerated corruption samples may differ across environments because of software versions and edge ordering.
