# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path

import pytest

from ultralytics.engine.exporter import FP16_FORMATS, export_formats
from ultralytics.utils.export.ixrt import IXRT_MAGIC, ixrt_dynamic_max_shape, ixrt_workspace_gib, onnx2ixrt


def test_ixrt_format_is_registered():
    """IxRT sits next to TensorRT in the export table and accepts FP16."""
    table = export_formats()
    row = dict(zip(table["Argument"], table["Suffix"]))
    assert row["ixrt"] == ".so"
    assert "ixrt" in FP16_FORMATS
    args = dict(zip(table["Argument"], table["Arguments"]))["ixrt"]
    assert "workspace" in args
    assert "builder_optimization_level" in args


def test_ixrt_workspace_does_not_scale_dynamic_shapes():
    """The 8 GiB default is a memory pool, not a shape multiplier."""
    assert ixrt_workspace_gib(None) == 8
    assert ixrt_workspace_gib(4) == 4
    assert ixrt_dynamic_max_shape((1, 3, 640, 640), None) == (1, 3, 1280, 1280)
    assert ixrt_dynamic_max_shape((1, 3, 640, 640), 4) == (1, 3, 2560, 2560)


def _ixrt_available() -> bool:
    try:
        import ixrt  # noqa: F401
    except ImportError:
        try:
            import tensorrt as trt
        except ImportError:
            return False
        return "ixrt" in str(getattr(trt, "__file__", "")).lower() or str(getattr(trt, "__version__", "")).startswith(
            "1."
        )
    return True


@pytest.mark.skipif(not _ixrt_available(), reason="Iluvatar IxRT is not installed")
def test_onnx2ixrt_static_fp16(tmp_path: Path):
    """A static FP16 plan is a raw trxi blob with a JSON sidecar."""
    import onnx
    from onnx import TensorProto, helper

    onnx_file = tmp_path / "relu.onnx"
    graph = helper.make_graph(
        [helper.make_node("Relu", ["images"], ["output0"])],
        "relu",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 32, 32])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, onnx_file)

    plan = Path(
        onnx2ixrt(
            onnx_file,
            tmp_path / "relu.so",
            quantize=16,
            shape=(1, 3, 32, 32),
            metadata={"task": "detect", "format": "ixrt"},
        )
    )
    data = plan.read_bytes()
    assert data.startswith(IXRT_MAGIC)
    assert plan.with_suffix(".json").is_file()
    assert not (tmp_path / "relu.so.building").exists()
