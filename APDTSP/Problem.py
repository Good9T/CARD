import torch
from PIL.TiffImagePlugin import DATE_TIME


def get_random_apdtsp_problems(batch_size, node_size, params):
    int_min = params['int_min']
    int_max = params['int_max']
    scaler = params['scaler']
    asym_bias = params['asym_bias']
    customer_size = node_size - 1

    mat = torch.randint(low=int_min, high=int_max, size=(batch_size, node_size, node_size))
    mat[:, torch.arange(node_size), torch.arange(node_size)] = 0

    while True:
        old_mat = mat.clone()
        mat, _ = (mat[:, :, None, :] + mat[:, None, :, :].transpose(2, 3)).min(dim=3)
        if (mat == old_mat).all():
            break

    mat_T = mat.transpose(1, 2)
    mask = mat > mat_T
    mat = torch.where(mask, mat * (1 + asym_bias), mat)
    mat = mat / scaler
    mat_sym = mat.transpose(1, 2)
    problems = mat.unsqueeze(-1)
    problems_sym = mat_sym.unsqueeze(-1)

    return (
        problems,
        problems_sym,
    )


