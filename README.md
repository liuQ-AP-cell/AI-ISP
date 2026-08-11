# AI-ISP：麒麟 9000 暗光预览 AI RAW Denoise V6.3

本仓库的 `main` 分支只维护 V6.3：面向华为 Mate40 Pro / Kirin 9000、RYYB 主摄与长焦共享的 RAW 域暗光预览降噪工程。旧版源码、文档与验证制品冻结在 `v6.1` 分支。

V6.3 冻结 `Conditional MobileNAFNet-W16 + Lite-SCA + Mixed Precision LSQ+ QAT`，公共接口为：

- `packed_raw`: `FP16[1,4,768,1024]`，语义通道 `[R,Yr,Yb,B]`；
- `condition`: `FP32[1,24]`，图内只允许一次 FP32→FP16 Cast；
- `noise_pred`: `FP16[1,4,768,1024]`；
- Full Tensor Single Pass、Static Shape、禁止 Tile/Stitch；
- Pipeline：`BLC→BPC→LSC→准入→Semantic Pack→AI→Subtract/Clamp→Unpack→Digital Gain→后级 ISP`。

## 当前状态

|项目|状态|
|-|-|
|V6.3 Dense 拓扑|已冻结：`[16,32,64,128]`、Encoder `[2,2,4]`、Middle `4`、Decoder `[2,2,2]`|
|Dense 参数量|实测 `947,300`，满足设计门槛 `≤1M`|
|Lite-SCA|Stage3 四个 Block + Middle 四个 Block，共 8 个|
|CPU 工程闭环|已完成 Teacher→Student→KD/Temporal→候选恢复→Q0/Q1→Q2/Q3→ONNX→Manifest 冒烟|
|CPU 冒烟候选|本轮工程排序首位为 `P36H-16=[16,32,48,96]`；`development_selected=false`|
|真实 RYYB 画质选优|待 Main/Tele 各 5000 组真实 RAW|
|Kirin 9000 / ATC / OM|待目标 DDK 与真机；当前 Manifest 强制 `release_ready=false`|

性能统一作为目标端门槛：AI P50≤6 ms、P95≤8 ms、P99≤9 ms、10 ms 硬超时，整链 `<33 ms`。任何 PC 结果都不得写成真机性能、功耗或 30 fps 结论。

## 快速验证

```powershell
cd "D:\chatgpt\AI ISP\AI-ISP"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ai_isp.pipeline_v6_3 --config configs\train\v6_3_cpu_全流程.yaml
```

量产配置入口：

```powershell
.\.venv\Scripts\python.exe -m ai_isp.pipeline_v6_3 --config configs\train\v6_3_量产训练.yaml
```

量产配置不会绕过真实数据、全尺寸 QAT、ATC、100% NPU 落点、零拷贝、10,000 帧和热稳态门禁。

## 主要资料

- [V6.3 详细开发设计](./AI%20ISP%20暗光拍照预览%20RAW%20降噪详细开发设计%20V6.3.md)
- [V6.3 开发过程记录](./docs/V6.3开发过程记录.md)
- [V6.3 CPU 全阶段验证报告](./docs/V6.3%20CPU全阶段验证报告.md)
- [V6.3 项目开发指导与学习文件](./AI%20ISP%20V6.3%20项目开发指导与学习文件.md)
- [SIDD 数据集数据卡](./docs/SIDD数据集数据卡.md)

小型 JSON/Markdown 审计报告可纳入 Git；ONNX、OM、训练 Checkpoint 与 Safetensors 默认忽略。发布时必须使用同一轮导出的权重、Topology、Quant Policy、ONNX、OM 与证据报告，并由 Manifest 的 SHA-256 绑定。
