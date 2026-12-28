import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper

from thop.onnx_profile import OnnxProfile


@pytest.mark.parametrize("spatial", [(8,), (7, 5), (3, 4, 5)])
def test_global_average_pool_shape(spatial):
    shape = np.array([2, 3, *spatial])
    node = helper.make_node("GlobalAveragePool", ["x"], ["y"])
    _, result, _ = OnnxProfile().nodes_counter({"x": shape}, node)
    assert list(result) == [2, 3] + [1] * len(spatial)
    assert list(shape) == [2, 3, *spatial]


def test_matmul_after_unsupported_node():
    def tensor(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["x"], ["mid"]),
            helper.make_node("MatMul", ["mid", "w"], ["y"]),
        ],
        "intermediate_shape",
        [tensor("x", [2, 3]), tensor("w", [3, 4])],
        [tensor("y", [2, 4])],
        value_info=[tensor("mid", [2, 3])],
    )
    model = helper.make_model(graph)
    onnx.checker.check_model(model, full_check=True)
    assert OnnxProfile().calculate_macs(model) == 24
