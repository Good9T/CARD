import torch
from PIL.TiffImagePlugin import DATE_TIME

def get_capacity(node_size):
    if node_size <= 20:
        return 30
    elif node_size <= 50:
        return 40
    elif node_size <= 100:
        return 50
    elif node_size <= 200:
        return 60
    elif node_size <= 500:
        return 100
    else:
        return 150

def load_rrnco_problems(params, dist_batch):
    device = dist_batch.device
    batch_size, node_size, _ = dist_batch.shape
    customer_size = node_size - 1
    if customer_size % 2 == 1:
        actual_customer_size = customer_size - 1
        dist_batch = dist_batch[:, :actual_customer_size + 1, :actual_customer_size + 1]
        batch_size, node_size, _ = dist_batch.shape
        customer_size = actual_customer_size

    max_dist = dist_batch.max(dim=1, keepdim=True)[0].max(dim=2, keepdim=True)[0]
    scaler = max_dist
    dist_norm = dist_batch / (scaler + 1e-8)

    problems = dist_norm.unsqueeze(-1)
    problems_sym = dist_norm.unsqueeze(-1)

    return (
        problems,
        problems_sym,
        scaler,
    )
