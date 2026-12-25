# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from torch.nn.parameter import UninitializedParameter


def add_ops(m, ops):
    """Add operations to m.total_ops, bypassing nn.Module.__setattr__ when stored directly in __dict__."""
    d = m.__dict__
    if "total_ops" in d:
        d["total_ops"] += ops
    else:
        m.total_ops += ops


def calculate_parameters(param_list):
    """Sum the element counts of an iterable of parameters, skipping any a lazy module has not created yet."""
    # a lazy module's parameters hold no elements until its first forward pass, and asking one for its
    # element count raises rather than answering 0, so they are skipped instead of being counted.
    # isinstance rather than torch.nn.parameter.is_lazy: that helper only exists from torch 1.9 on
    return sum(p.nelement() for p in param_list if not isinstance(p, UninitializedParameter))


def calculate_zero_ops():
    """Return the zero operation count."""
    return 0


def calculate_norm(input_size):
    """Compute the L2 norm of a tensor or array based on its input size."""
    return 2 * input_size


def calculate_softmax(batch_size, nfeatures):
    """Compute FLOPs for a softmax activation given batch size and feature count."""
    total_exp = nfeatures
    total_add = max(nfeatures - 1, 0)  # normalizing an empty axis costs nothing, rather than one negative addition
    total_div = nfeatures
    total_ops = batch_size * (total_exp + total_add + total_div)
    return int(total_ops)


def calculate_linear(in_feature, num_elements):
    """Calculate the linear operation count for given input feature and number of elements."""
    return int(in_feature * num_elements)
