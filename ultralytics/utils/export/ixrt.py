# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""ONNX to Iluvatar CoreX IxRT plan export for 智铠100.

IxRT's Python package is imported as ``ixrt`` (and also as ``tensorrt`` 1.x). It follows the TensorRT builder
surface: explicit-batch network, ONNX parser, FP16 builder flag, workspace pool, and optimization profiles. The
serialized plan is a raw ``.so`` whose first bytes are ``trxi``. ``ixrtexec`` and IxStream load that file directly,
so metadata is written beside it as JSON instead of being prepended the way Ultralytics TensorRT engines are.

The builder must run in a fresh interpreter. Creating it in a process that has already imported PyTorch segfaults
on CoreX 4.4.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

IXRT_MAGIC = b"trxi"
# CoreX IxRT 1.1 logs "Level 5 algorithm is not implemented, default to level 3" and a level-5 rebuild of the
# 1280 WeDetect vision plan was slower than the default. Levels above 3 are ignored.
IXRT_MAX_OPTIMIZATION_LEVEL = 3
DEFAULT_WORKSPACE_GIB = 8.0


def ixrt_workspace_gib(workspace: float | None) -> float:
    """Return the IxRT workspace in GiB. ``None`` uses 8, matching the WeDetect IxRT export."""
    return DEFAULT_WORKSPACE_GIB if workspace is None else float(workspace)


def ixrt_dynamic_max_shape(shape: tuple[int, ...], workspace: float | None) -> tuple[int, ...]:
    """Return the dynamic max shape, using the same spatial scale as TensorRT export.

    The 8 GiB workspace default is a memory-pool size. It is not a shape multiplier: an unset ``workspace`` still
    scales H and W by 2, which is what ``onnx2engine`` does when TensorRT is left to size its own pool.
    """
    scale = max(2, int(workspace or 2))
    return (*shape[:2], *(scale * int(d) for d in shape[2:]))


def _load_ixrt():
    """Import the Iluvatar IxRT Python API and reject an NVIDIA TensorRT install."""
    try:
        import ixrt as trt
    except ImportError:
        import tensorrt as trt

    version = str(getattr(trt, "__version__", ""))
    path = str(getattr(trt, "__file__", ""))
    major = int(version.split(".", 1)[0]) if version[:1].isdigit() else 0
    looks_like_ixrt = "ixrt" in path.lower() or "corex" in path.lower() or major < 7
    if not looks_like_ixrt:
        raise RuntimeError(
            "format='ixrt' needs the Iluvatar CoreX IxRT Python package (import ixrt, or tensorrt 1.x). "
            f"Found TensorRT {version} at {path}. Use format='engine' for NVIDIA TensorRT."
        )
    return trt


def _fix_constant_of_shape(onnx_file: Path) -> Path:
    """Rewrite empty-shape ``ConstantOfShape`` nodes that IxRT rejects.

    The WeDetect language tower emits a zero-rank ``ConstantOfShape`` for a boolean fill. IxRT 1.1 fails to parse
    it. A scalar boolean ``Constant`` is the same graph. Other ONNX files are parsed unchanged.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(onnx_file))
    constants = {}
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                constants[node.output[0]] = attr.t
    rewritten = []
    changed = False
    for node in model.graph.node:
        shape = constants.get(node.input[0]) if node.op_type == "ConstantOfShape" and node.input else None
        if shape is not None and shape.data_type == TensorProto.INT64 and list(shape.dims) == [0]:
            fill = 1
            for attr in node.attribute:
                if attr.name == "value" and attr.t.raw_data:
                    fill = attr.t.raw_data[0]
            scalar = numpy_helper.from_array(np.array(bool(fill)))
            rewritten.append(
                helper.make_node("Constant", [], list(node.output), value=scalar, name=node.name + "_scalar")
            )
            changed = True
            continue
        rewritten.append(node)
    if not changed:
        return onnx_file
    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    fixed = onnx_file.with_suffix(onnx_file.suffix + ".ixrt.onnx")
    onnx.save(model, str(fixed))
    print(f"[IxRT] rewrote empty ConstantOfShape in {fixed.name}", flush=True)
    return fixed


def _apply_optimization_level(config, level: int | None) -> None:
    """Set ``builder_optimization_level`` when IxRT actually implements it."""
    if level is None:
        return
    level = int(level)
    if not 0 <= level <= 5:
        raise ValueError(f"builder_optimization_level must be in [0, 5], got {level}")
    if level > IXRT_MAX_OPTIMIZATION_LEVEL:
        print(
            f"[IxRT] builder_optimization_level={level} is not implemented on CoreX IxRT "
            f"(TuneLevel5 falls back to 3 and can be slower). Leaving the default.",
            flush=True,
        )
        return
    if not hasattr(config, "builder_optimization_level"):
        print(f"[IxRT] builder_optimization_level is unsupported; ignoring level={level}", flush=True)
        return
    config.builder_optimization_level = level
    print(f"[IxRT] builder_optimization_level={level}", flush=True)


def _set_profiles(builder, config, network, shape, dynamic: bool, workspace, profiles: dict | None) -> None:
    """Attach one optimization profile. Explicit profiles win over the image-shaped dynamic range."""
    profile = builder.create_optimization_profile()
    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    if profiles:
        missing = [inp.name for inp in inputs if inp.name not in profiles]
        if missing:
            raise KeyError(f"missing IxRT profile for {missing}")
        for inp in inputs:
            mn, opt, mx = profiles[inp.name]
            mn, opt, mx = tuple(int(d) for d in mn), tuple(int(d) for d in opt), tuple(int(d) for d in mx)
            print(f"[IxRT] profile {inp.name} min={mn} opt={opt} max={mx}", flush=True)
            profile.set_shape(inp.name, mn, opt, mx)
    else:
        min_shape = (1, shape[1], 32, 32)
        max_shape = ixrt_dynamic_max_shape(tuple(shape), workspace)
        for inp in inputs:
            dims = tuple(int(d) for d in inp.shape)
            if dynamic or any(d < 0 for d in dims):
                inp_min = tuple(d if d > 0 else lo for d, lo in zip(dims, min_shape))
                inp_opt = tuple(d if d > 0 else opt for d, opt in zip(dims, shape))
                inp_max = tuple(d if d > 0 else hi for d, hi in zip(dims, max_shape))
            else:
                inp_min = inp_opt = inp_max = dims
            print(f"[IxRT] profile {inp.name} min={inp_min} opt={inp_opt} max={inp_max}", flush=True)
            profile.set_shape(inp.name, inp_min, inp_opt, inp_max)
    config.add_optimization_profile(profile)


def _build_ixrt(payload: dict) -> None:
    """Parse ONNX and write a raw IxRT plan. Must run in a process that has not imported PyTorch."""
    trt = _load_ixrt()
    onnx_file = _fix_constant_of_shape(Path(payload["onnx_file"]))
    output_file = Path(payload["output_file"])
    quantize = payload.get("quantize")
    if quantize == 8:
        raise ValueError("IxRT export supports quantize=16 (FP16) or FP32. INT8 calibration is not wired up.")

    logger = trt.Logger(trt.Logger.VERBOSE if payload.get("verbose") else trt.Logger.INFO)
    if hasattr(trt, "init_libnvinfer_plugins"):
        trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_file)):
        errors = [str(parser.get_error(i)) for i in range(min(parser.num_errors, 8))]
        raise RuntimeError("ONNX parse failed:\n" + "\n".join(errors))

    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print(f'[IxRT] input "{inp.name}" with shape{tuple(inp.shape)} {inp.dtype}', flush=True)
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print(f'[IxRT] output "{out.name}" with shape{tuple(out.shape)} {out.dtype}', flush=True)

    config = builder.create_builder_config()
    workspace_gib = ixrt_workspace_gib(payload.get("workspace"))
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * (1 << 30)))
        print(f"[IxRT] workspace={workspace_gib:g} GiB", flush=True)
    _apply_optimization_level(config, payload.get("builder_optimization_level"))
    _set_profiles(
        builder,
        config,
        network,
        tuple(int(d) for d in payload["shape"]),
        bool(payload.get("dynamic")),
        payload.get("workspace"),
        payload.get("profiles"),
    )
    if quantize == 16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("[IxRT] FP16 enabled", flush=True)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("build_serialized_network returned None")
    data = bytes(plan)
    if not data.startswith(IXRT_MAGIC):
        raise RuntimeError(f"IxRT plan magic is {data[:4]!r}, expected {IXRT_MAGIC!r}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(output_file.suffix + ".building")
    temporary.write_bytes(data)
    os.replace(temporary, output_file)
    print(f"[IxRT] wrote {output_file} ({output_file.stat().st_size} bytes)", flush=True)
    if onnx_file.name.endswith(".ixrt.onnx"):
        onnx_file.unlink(missing_ok=True)


def onnx2ixrt(
    onnx_file: str | Path,
    output_file: Path | str | None = None,
    workspace: float | None = None,
    quantize: int | str | None = None,
    dynamic: bool = False,
    shape: tuple[int, ...] = (1, 3, 640, 640),
    metadata: dict | None = None,
    verbose: bool = False,
    prefix: str = "",
    builder_optimization_level: int | None = None,
    profiles: dict | None = None,
) -> str:
    """Compile an ONNX file to a raw Iluvatar IxRT ``.so`` plan.

    Args:
        onnx_file: ONNX model to parse.
        output_file: Destination ``.so``. Defaults to the ONNX path with a ``.so`` suffix.
        workspace: Workspace pool in GiB. ``None`` selects 8 GiB and does not enlarge dynamic shapes.
        quantize: ``16`` enables ``BuilderFlag.FP16``. ``None`` or ``32`` stays FP32. ``8`` is rejected.
        dynamic: When True, and ``profiles`` is omitted, image-like inputs use a min of 1xCx32x32 and a max scaled
            like TensorRT export.
        shape: Optimization shape ``(N, C, H, W)`` used when ``profiles`` is omitted.
        metadata: Written to ``<plan>.json``. The plan itself stays a raw ``trxi`` blob.
        verbose: IxRT logger verbosity.
        prefix: Parent-process log prefix.
        builder_optimization_level: ``0``–``3`` are forwarded. ``4`` and ``5`` are ignored on CoreX IxRT 1.1.
        profiles: Explicit ``{input_name: (min, opt, max)}`` shapes. Required for WeDetect, whose inputs are not all
            images.

    Returns:
        Path to the ``.so`` plan.
    """
    if os.environ.get("ULTRALYTICS_IXRT_CHILD") == "1":
        raise RuntimeError("onnx2ixrt was entered from the IxRT child; pass a JSON payload on stdin instead.")
    if quantize == 8:
        raise ValueError("IxRT export supports quantize=16 (FP16) or FP32. INT8 calibration is not wired up.")
    if builder_optimization_level is not None and int(builder_optimization_level) > IXRT_MAX_OPTIMIZATION_LEVEL:
        from ultralytics.utils import LOGGER

        LOGGER.warning(
            f"{prefix} builder_optimization_level={builder_optimization_level} is not implemented on CoreX IxRT; "
            "leaving the builder default."
        )
        builder_optimization_level = None

    onnx_file = Path(onnx_file)
    output_file = Path(output_file or onnx_file.with_suffix(".so"))
    payload = {
        "onnx_file": str(onnx_file),
        "output_file": str(output_file),
        "workspace": None if workspace is None else float(workspace),
        "quantize": quantize,
        "dynamic": bool(dynamic),
        "shape": [int(d) for d in shape],
        "verbose": bool(verbose),
        "builder_optimization_level": builder_optimization_level,
        "profiles": None
        if profiles is None
        else {name: [list(map(int, dims)) for dims in triple] for name, triple in profiles.items()},
    }
    env = os.environ.copy()
    env["ULTRALYTICS_IXRT_CHILD"] = "1"
    # Keep the child off the package __init__ (that imports PyTorch before the builder and segfaults).
    script = str(Path(__file__).resolve())
    subprocess.run([sys.executable, script], input=json.dumps(payload), text=True, env=env, check=True)
    if metadata is not None:
        sidecar = output_file.with_suffix(".json")
        sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    return str(output_file)


def _drop_script_dir_from_path() -> None:
    """Drop this file's directory from ``sys.path``.

    Executing ``ixrt.py`` directly puts ``ultralytics/utils/export`` first on ``sys.path``, so ``import onnx`` loads
    the local exporter module instead of the ONNX package.
    """
    here = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != here]


def _child_main() -> None:
    _drop_script_dir_from_path()
    payload = json.loads(sys.stdin.read())
    _build_ixrt(payload)


if __name__ == "__main__":
    try:
        _child_main()
    except Exception as exc:
        print(f"IxRT export failed: {exc}", file=sys.stderr)
        raise
