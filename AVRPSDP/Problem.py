import torch
from PIL.TiffImagePlugin import DATE_TIME


def get_random_avrpsdp_problems(batch_size, node_size, params):
    int_min = params['int_min']
    int_max = params['int_max']
    scaler = params['scaler']
    capacity = params['capacity']
    d_low = params['demand_low']
    d_high = params['demand_high']
    p_low = params['pickup_low']
    p_high = params['pickup_high']
    asym_bias = params['asym_bias']
    customer_size = node_size - 1

    mat = torch.randint(low=int_min, high=int_max, size=(batch_size, node_size, node_size))
    mat[:, torch.arange(node_size), torch.arange(node_size)] = 0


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

    dp_demand = torch.zeros(batch_size, node_size, 2, dtype=torch.float32)
    dp_demand[:, 1:, 0] = torch.randint(d_low, d_high, size=(batch_size, customer_size)).float()
    dp_demand[:, 1:, 1] = torch.randint(p_low, p_high, size=(batch_size, customer_size)).float()
    dp_demand = dp_demand / capacity

    dp_demand_sym = dp_demand.clone()
    dp_demand_sym = dp_demand_sym[..., [1, 0]]

    d_exp = dp_demand[:, None, :, 0].expand(-1, node_size, -1)
    p_exp = dp_demand[:, None, :, 1].expand(-1, node_size, -1)
    problems = torch.stack([mat, d_exp, p_exp], dim=-1)

    d_exp_sym = dp_demand_sym[:, None, :, 0].expand(-1, node_size, -1)
    p_exp_sym = dp_demand_sym[:, None, :, 1].expand(-1, node_size, -1)
    mat_sym = mat.transpose(1, 2)
    problems_sym = torch.stack([mat_sym, d_exp_sym, p_exp_sym], dim=-1)

    total_delivery = dp_demand[:, :, 0].sum(dim=1)
    total_delivery_sym = dp_demand_sym[:, :, 0].sum(dim=1)

    total_pickup = dp_demand[:, :, 1].sum(dim=1)
    total_pickup_sym = dp_demand_sym[:, :, 1].sum(dim=1)

    pd_diff = dp_demand[:, 1:, 1] - dp_demand[:, 1:, 0]
    global_pd_max = pd_diff.max(dim=1).values
    safe_ratio = 1.0 - global_pd_max

    pd_diff_sym = dp_demand_sym[:, 1:, 1] - dp_demand_sym[:, 1:, 0]
    global_pd_max_sym = pd_diff_sym.max(dim=1).values
    safe_ratio_sym = 1.0 - global_pd_max_sym


    return (
        problems,
        problems_sym,
        dp_demand,
        dp_demand_sym,
        total_delivery,
        total_delivery_sym,
        total_pickup,
        total_pickup_sym,
        safe_ratio,
        safe_ratio_sym
    )


