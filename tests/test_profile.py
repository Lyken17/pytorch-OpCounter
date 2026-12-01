import torch
import torch.nn as nn

from thop import profile


class _SharedActBlock(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.act = act

    def forward(self, x):
        return self.act(x)


class _PairBlock(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.cv1 = _SharedActBlock(act)
        self.cv2 = _SharedActBlock(act)

    def forward(self, x):
        return self.cv2(self.cv1(x))


def test_shared_module_does_not_leak_hooks():
    shared_act = nn.PReLU()
    net = nn.Sequential(_PairBlock(shared_act))
    x = torch.randn(1, 3, 8, 8)

    macs, params = profile(net, inputs=(x,), verbose=False)

    assert macs == 2 * x.numel()
    assert params == sum(p.numel() for p in net.parameters())
    assert len(shared_act._forward_hooks) == 0
    out = net(x)
    assert out.shape == x.shape
