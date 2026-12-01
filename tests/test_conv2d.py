from jinja2 import StrictUndefined
import pytest
import torch
import torch.nn as nn
from thop import profile


class TestUtils:
    def test_conv2d_no_bias(self):
        n, in_c, ih, iw =  1, 3, 32, 32   # torch.randint(1, 10, (4,)).tolist()
        out_c, kh, kw = 12, 5, 5
        s, p, d, g = 1, 1, 1, 1

        net = nn.Conv2d(in_c, out_c, kernel_size=(kh, kw), stride=s, padding=p, dilation=d, groups=g, bias=False)
        data = torch.randn(n, in_c, ih, iw)
        out = net(data)

        _, _, oh, ow = out.shape

        flops, params = profile(net, inputs=(data, ))
        assert flops == 810000, f"{flops} v.s. {810000}"

    def test_conv2d(self):
        n, in_c, ih, iw =  1, 3, 32, 32   # torch.randint(1, 10, (4,)).tolist()
        out_c, kh, kw = 12, 5, 5
        s, p, d, g = 1, 1, 1, 1

        net = nn.Conv2d(in_c, out_c, kernel_size=(kh, kw), stride=s, padding=p, dilation=d, groups=g, bias=True)
        data = torch.randn(n, in_c, ih, iw)
        out = net(data)

        _, _, oh, ow = out.shape

        flops, params = profile(net, inputs=(data, ))
        assert flops == 810000, f"{flops} v.s. {810000}"
    
    def test_conv2d_random(self):
        for i in range(10):
            out_c, kh, kw = torch.randint(1, 20, (3,)).tolist() 
            n, in_c, ih, iw =  torch.randint(1, 20, (4,)).tolist()   # torch.randint(1, 10, (4,)).tolist()
            ih += kh 
            iw += kw
            s, p, d, g = 1, 1, 1, 1

            net = nn.Conv2d(in_c, out_c, kernel_size=(kh, kw), stride=s, padding=p, dilation=d, groups=g, bias=False)
            data = torch.randn(n, in_c, ih, iw)
            out = net(data)

            _, _, oh, ow = out.shape

            flops, params = profile(net, inputs=(data, ))
            print(flops, params)
            assert flops == n * out_c * oh * ow // g * in_c * kh * kw , f"{flops} v.s. {n * out_c * oh * ow // g * in_c * kh * kw}"

    def test_conv_unbatched(self):
        cases = [
            (
                nn.Conv1d(32, 32, kernel_size=3, padding=4, stride=2, bias=True),
                (32, 128),
            ),
            (
                nn.Conv2d(
                    3, 12, kernel_size=5, padding=1, stride=2, groups=3, bias=True
                ),
                (3, 32, 48),
            ),
            (
                nn.Conv3d(
                    4, 8, kernel_size=3, padding=1, stride=1, groups=2, bias=False
                ),
                (4, 6, 8, 10),
            ),
            (
                nn.ConvTranspose2d(4, 8, kernel_size=3, stride=2, groups=2, bias=True),
                (4, 16, 24),
            ),
        ]
        for net, shape in cases:
            unbatched = torch.ones(*shape)
            batched = unbatched.unsqueeze(0)
            batched_macs, _ = profile(net, inputs=(batched,), verbose=False)
            unbatched_macs, _ = profile(net, inputs=(unbatched,), verbose=False)
            assert unbatched_macs == batched_macs, (
                f"{net}: {unbatched_macs} v.s. {batched_macs}"
            )
