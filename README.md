# AI-ISP：麒麟 9000 暗光预览 AI RAW Denoise V7.0

本仓库唯一远端为 `https://github.com/liuQ-AP-cell/AI-ISP`。`main` 维护 V7.0 固定拓扑量产技术基线；V6.3 旧代码保存于 `V6.3` 分支，V6.1 保存于 `v6.1` 分支。

V7.0 冻结 `Conditional MobileNAFNet-W16 [16,32,48,112] + Lite-SCA + W8A8 LSQ+ QAT`，公共接口为：

- `packed_raw`: `FP16[1,4,768,1024]`，语义通道 `[R,Yr,Yb,B]`；
- `condition`: `FP32[1,24]`，图内只允许一次 FP32→FP16 Cast；
- `noise_pred`: `FP16[1,4,768,1024]`；
- Full Tensor Single Pass、Static Shape、禁止 Tile/Stitch；
- Pipeline：`BLC→BPC→LSC→准入→Semantic Pack→AI→Subtract/Clamp→Unpack→Digital Gain→后级 ISP`。

## 当前状态

|项目|状态|
|-|-|
|V7.0 发布拓扑|`V7-FIXED-16x32x48x112`，Encoder `[2,2,4]`、Middle `4`、Decoder `[2,2,2]`|
|参数量 / MAC|`695,284` / `31,004,354,048`|
|Lite-SCA|Stage3 四个 Block + Middle 四个 Block，共 8 个|
|CPU 工程闭环|Teacher→Dense Student→KD/Temporal→唯一剪枝→P1→Q0/Q1→Q2/Q3→ONNX→Manifest 已跑通|
|量化关键修复|Q0 全旁路、Per-channel LSQ 梯度、FiLM 三路径审计、INT8-only API 已验证|
|Python 回归测试|`67 passed`（2026-08-12，已删除旧候选专用测试）|
|真实 RYYB 画质|待 Main/Tele 各 5000 组真实 RAW|
|Kirin 9000 / ATC / OM|待目标 DDK 与真机；当前 Manifest 强制 `release_ready=false`|

性能统一作为目标端门槛：AI P50≤6 ms、P95≤8 ms、P99≤9 ms、10 ms 硬超时，整链 `<33 ms`。任何 PC 结果都不得写成真机性能、功耗或 30 fps 结论。

## 快速验证

```powershell
cd "D:\chatgpt\AI ISP\AI-ISP"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ai_isp.pipeline_v7_0 --config configs\train\v7_0_cpu_全流程.yaml
```

量产配置入口：

```powershell
.\.venv\Scripts\python.exe -m ai_isp.pipeline_v7_0 --config configs\train\v7_0_量产训练.yaml
```

量产配置不会绕过真实数据、全尺寸 QAT、ATC、100% NPU 落点、零拷贝、10,000 帧和热稳态门禁。

## 主要资料

- [V7.0 详细开发设计](./AI%20ISP%20暗光拍照预览%20RAW%20降噪详细开发设计%20V7.0.md)
- [V7.0 开发与验证记录](./docs/V7.0开发与验证记录.md)
- [模型结构及训练学习指导](./docs/V7.0模型结构及训练学习指导.md)
- [蒸馏学习指导](./docs/V7.0蒸馏学习指导.md)
- [剪枝学习指导](./docs/V7.0剪枝学习指导.md)
- [量化学习指导](./docs/V7.0量化学习指导.md)
- [SIDD 数据集数据卡](./docs/SIDD数据集数据卡.md)

小型 JSON/Markdown 审计报告可纳入 Git；ONNX、OM、训练 Checkpoint 与 Safetensors 默认忽略。发布时必须使用同一轮导出的权重、Topology、Quant Policy、ONNX、OM 与证据报告，并由 Manifest 的 SHA-256 绑定。
