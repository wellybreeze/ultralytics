---
comments: true
description: 在天数智芯智铠 100 上把 Ultralytics YOLO 导出为 CoreX IxRT .so 计划文件。
keywords: IxRT, Iluvatar, CoreX, 智铠100, YOLO, export, FP16
---

# 智铠 100 的 IxRT 导出

Iluvatar CoreX IxRT 是天数智芯的推理引擎。在智铠 100 上用 `format="ixrt"` 导出，流程和 TensorRT 的 `format="engine"` 相同：先导出 ONNX，再由 IxRT builder 编成计划文件。产物是原始 `.so`（文件头 `trxi`），`ixrtexec` 和 IxStream 可以直接加载。元数据写在旁边的 `.json`，不会塞进计划文件。

官方样本说明见 `ixstream_samples`：依赖 `corex-sdk`、`ixrt`，`LD_LIBRARY_PATH` 需要包含 `libixrt.so` 与 `libtvm.so`。模型转换的公开示例在 [IxRT](https://gitee.com/deep-spark/iluvatar-corex-ixrt) 和 [DeepSparkInference](https://github.com/Deep-Spark/DeepSparkInference/)。

## 用法

在装有 CoreX IxRT 的智铠 100 上执行。IxRT 的 Python 包是 `import ixrt`，本机也可能显示为 `tensorrt` 1.x。这不是 NVIDIA TensorRT，NVIDIA 引擎请继续用 `format="engine"`。

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.export(format="ixrt", imgsz=640, quantize=16, device=0)
```

```bash
yolo export model=yolo26n.pt format=ixrt imgsz=640 quantize=16 device=0
```

`format="corex"` 和 `format="iluvatar"` 是别名。编译在子进程里进行：同一个进程里先导入 PyTorch 再创建 IxRT builder，在 CoreX 4.4 上会段错误。

WeDetect 双塔模型和 TensorRT 导出一样，只支持 `export_mode="dual"`，生成 `*_vision.so` 与 `*_language.so`：

```python
from ultralytics import WeDetect

WeDetect("wedetect_base.pt").export(format="ixrt", imgsz=1280, quantize=16, device=0)
```

视觉塔的 `image` 固定为 `1x3xHxW`，`txt_feats` 的类别维是 `1 / min(8, max_classes) / max_classes`。语言塔的 `input_ids` 和 `attention_mask` 是 `(1, 1)` 到 `(max_classes, 77)`。框的 NMS 留在主机侧，不要传 `nms=True`。

## 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `quantize` | 不设置，即 FP32 | `16` 打开 `BuilderFlag.FP16`。不支持 `8`（INT8）。 |
| `workspace` | 8 GiB | 未设置时 IxRT 使用 8 GiB。这个数只决定 workspace，不拿去放大动态输入。 |
| `dynamic` | `False` | 为真时，图像输入最小 `1xCx32x32`，最大边长按 TensorRT 导出的倍率放大（未设置 workspace 时为 2 倍）。 |
| `opset` | 17 | 高于 17 会降到 17。 |
| `builder_optimization_level` | 不设置 | CoreX IxRT 1.1 只实现到等级 3。等级 4 和 5 会退回等级 3，而且实测等级 5 的视觉引擎更慢，因此导出时忽略。 |

加载示例：

```bash
ixrtexec --load_engine yolo26n.so --shapes images:1x3x640x640 --warmUp 10 --iterations 30
```

输入名以导出日志里的 ONNX 输入名为准。标准 YOLO 一般是 `images`。
