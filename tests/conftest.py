from functools import partial

import pytest

from thop import profile, profile_origin


@pytest.fixture(params=[
    profile,
    profile_origin,
    pytest.param(partial(profile, backend="TorchDispatchMode"), id="dispatch"),
])
def profiler(request):
    return request.param
