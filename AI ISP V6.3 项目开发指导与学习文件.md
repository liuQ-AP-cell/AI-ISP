# AI ISP V6.3 项目开发指导与学习文件

## 1. 学习目标

完成本文后，应能解释并实际操作以下链路：

1. 为什么 RAW 域降噪必须先冻结物理域、CFA 相位与增益顺序。
2. Conditional MobileNAFNet-W16 如何在画质、参数、NPU 亲和性之间折中。
3. Lite-SCA、FiLM、SimpleGate 在混合精度 QAT 中各自的风险。
4. 为什么候选选择必须先看硬门禁，再看最差分桶和资源。
5. ONNX、OM、Runtime、Manifest 如何形成可追溯的发布闭环。

配套资料：[详细开发设计](./AI%20ISP%20暗光拍照预览%20RAW%20降噪详细开发设计%20V6.3.md)、[开发过程记录](./docs/V6.3开发过程记录.md)、[CPU 验证报告](./docs/V6.3%20CPU全阶段验证报告.md)。

## 2. 先建立 RAW 物理直觉

### 2.1 AI 看到的不是普通 RGB

Sensor 输出是二维 Bayer/RYYB 马赛克。Semantic Pack 把每个 2×2 CFA 单元拆成四个平面，模型通道固定为 `[R,Yr,Yb,B]`。文档中的 Y1/Y2 是位置概念；工程接口用 Yr/Yb 表示各自相邻的颜色语义。

四种可能的物理相位必须由 Sensor Profile 映射，不能用 Camera 名推断。Crop 横纵起点必须为偶数，否则四通道语义会整体错位。

### 2.2 处理顺序为什么冻结

```text
BLC → BPC → LSC → Admission → Pack → AI
   → Subtract/Clamp → Unpack → Digital Gain → 后级 ISP
```

- BLC 去掉传感器黑电平，重复执行会造成暗部偏色和截黑。
- BPC 应先修复坏点，否则模型可能把固定坏点学习成噪声分布。
- LSC 改变空间增益和噪声方差，因此数据与 Runtime 必须使用同一 Profile。
- Digital Gain 在 AI 后，避免放大后再降噪导致量化范围和 Noise Model 失配。

准入失败时旁路到传统 ISP NR，绝不能“尽量运行”。

## 3. 读懂 V6.3 网络

### 3.1 拓扑

```text
Input(4)
  → Intro(16)
  → Stage1 C16 ×2
  → Stage2 C32 ×2 + FP16 FiLM
  → Stage3 C64 ×4 + INT8 FiLM + Lite-SCA
  → Middle C128 ×4 + INT8 FiLM + Lite-SCA
  → Decoder C64/C32/C16，各 ×2
  → Ending(4) = noise_pred
```

输出是噪声残差：`raw_out = clamp(raw_in - noise_pred)`。残差学习比直接生成 Clean RAW 更易保留颜色和低频结构。

### 3.2 MobileNAFBlock

一个 Block 有空间分支和 FFN 分支，两次残差加法均保留 FP16。核心算子是 1×1 Conv、3×3 DWConv、Static SimpleGate、可选 Lite-SCA 和 1×1 Conv。

没有 LayerNorm：它的动态统计与除法会增加 INT8 和 NPU 部署复杂度。没有 PixelShuffle：Nearest Resize + Conv 更容易保持 CFA 语义和静态图可控。

### 3.3 Lite-SCA

Lite-SCA 用全局均值产生每通道权重：

```text
x → GAP → Conv1×1(C→C) → HardSigmoid → scale
└────────────────────────────────────────→ x × scale
```

只放在低分辨率 Stage3/Middle。学习时重点检查：位置是否恰好 8 个、C 是否 16 对齐、乘法两侧量化范围以及 ATC 是否导致 DDR 往返。

### 3.4 FiLM

ConditionSchemaV2 把曝光、ISO、模拟/数字增益、噪声参数、温度、Camera/Sensor/Lens 和增强强度编码为 24 维。

FiLM 公式：

```text
F' = F × (1 + 0.1 × Clamp(γ,-1,1)) + 0.1 × Clamp(β,-1,1)
```

Stage2 对画质敏感，Apply 保留 FP16；Stage3/Middle 用 INT8 Dynamic Affine。Condition MLP 始终 FP16，公共 Condition 只 Cast 一次。

## 4. 数据与训练路线

### 4.1 数据组织

量产目标是 Main 5000 组、Tele 5000 组真实 RAW。每组至少包含 noisy/clean、Sensor Profile、四相位、BLC/BPC/LSC 状态、曝光增益、温度和 Noise Model 元数据。

Patch 阶段 Batch=8，固定 `4 Main + 4 Tele`；全尺寸、Q0 校准和全尺寸 QAT 为 Batch=1。训练 Crop 在线生成且保持偶数坐标。

### 4.2 分阶段训练

1. W32 Teacher 学习 RAW Restoration。
2. Dense W16 Student 先独立收敛。
3. Feature/Attention KD + Temporal Loss。
4. 三个候选分别剪枝恢复。
5. FP16 768×1024 全尺寸适配。
6. 三候选分别做 Q0/Q1，按门禁选唯一候选。
7. 唯一候选进入 Q2。
8. 全尺寸 Q3 QAT，冻结 Scale/Zero-point。
9. 导出唯一 ONNX，再编译唯一 OM。

Temporal Loss 约束两个噪声观测的“降噪输出”一致，而不是强迫不同噪声的 residual 相同。后者会产生数学冲突。

## 5. 如何做候选选择

候选为：

- M112-16：`[16,32,64,112]`；
- S3-48-16：`[16,32,48,128]`；
- P36H-16：`[16,32,48,96]`。

选择顺序不可倒置：

1. 数值有效、图合法、混合精度合法、饱和率 `<0.1%` 等硬门禁。
2. Main/Tele、高 ISO、温度、增益、暗部纹理等最差分桶。
3. RAW PSNR/SSIM/色差/时序与主观盲测的画质等价。
4. MAC、Activation、Cast/QDQ、DDR、ONNX/OM 大小和真机延迟。

CPU smoke 排序首位的 P36H-16 只能验证流程，`development_selected` 仍为 false，真实数据必须重新选优。

## 6. QAT 调试方法

### 6.1 Q0 校准

校准集必须平衡 Main/Tele，并覆盖 ISO、模拟/数字增益、温度和亮度尾部。Observer 使用 FP32 统计；Batch=1 不代表只取一帧。

### 6.2 Q1/Q2/Q3

- Q1：短训练，检查各 Fake Quant 饱和率和候选敏感度。
- Q2：仅唯一候选继续收敛。
- Q3：全尺寸冻结并确认冻结前后前向漂移为 0。

遇到画质突降时，按“数据域→通道相位→Scale/Offset→SimpleGate 两支→Lite-SCA Scale→FiLM→残差边界”顺序排查，不要先扩大 FP16 范围掩盖根因。

## 7. 导出、编译和 Runtime

### 7.1 ONNX 门禁

- opset 19；
- 输入、输出名和静态 Shape 唯一；
- Condition 边界 Cast 恰好 1 次；
- 无动态 Shape、无 Tile/Stitch；
- `GlobalAveragePool=8`、`HardSigmoid=8`；
- 无遗留动态 SimpleGate；
- Q/DQ 与 Quant Policy 一致。

### 7.2 ATC/OM 门禁

ATC 后必须逐层审计 SimpleGate、Lite-SCA、Dynamic Affine、Cast、DDR 访问和算子落点。100% NPU 不是“ATC 转换成功”的同义词，必须由 Profiling 证明 CPU/GPU 回退为 0。

### 7.3 零拷贝与失败关闭

DMA-BUF 在 Stream 初始化时导入，帧间复用；每帧只交换 FD/Offset/Fence，不做 CPU memcpy。10 ms 超时、NPU 不可用、Hash 不一致、Buffer Busy、非有限输出或 Camera 切换都应旁路并正确回收 Fence/Buffer。

## 8. 实操路径

```powershell
# 1. 单元/契约测试
.\.venv\Scripts\python.exe -m pytest -q

# 2. CPU 全阶段冒烟
.\.venv\Scripts\python.exe -m ai_isp.pipeline_v6_3 --config configs\train\v6_3_cpu_全流程.yaml

# 3. 查看关键审计
Get-Content artifacts\v6_3_cpu_smoke\release_v6_3\onnx_export_report.json
Get-Content artifacts\v6_3_cpu_smoke\release_v6_3\lite_sca_quantization_audit_v6_3.json
Get-Content artifacts\v6_3_cpu_smoke\release_v6_3\model_manifest_v6_3.json
```

量产训练前，把 `configs/train/v6_3_量产训练.yaml` 中的数据 Manifest、设备和目标工具链配置为真实环境。禁止把 smoke 配置放大后直接当量产训练。

## 9. Go/No-Go 自检

### 数据与画质

- [ ] Main/Tele 各 5000 组 RAW，元数据与 Hash 完整。
- [ ] 四相位、偶数 Crop、BLC/BPC/LSC 准入通过。
- [ ] 高 ISO/温度/增益分桶和 RYYB 相关噪声通过。
- [ ] 时序闪烁与双盲主观通过。

### 模型与量化

- [ ] 实际参数、MAC、Activation、DDR 和 ROM 已审计。
- [ ] 8 个 Lite-SCA，无 LayerNorm/PixelShuffle。
- [ ] 单次 Condition Cast、SimpleGate INT32 Multiply、饱和率 `<0.1%`。
- [ ] 无未批准 FP16 回退。

### 目标端

- [ ] 唯一静态 ONNX→唯一 OM，SHA-256 完整。
- [ ] 100% NPU、0 Byte CPU memcpy。
- [ ] P50≤6 ms、P95≤8 ms、P99≤9 ms、10 ms 硬超时。
- [ ] 整链 `<33 ms`，10,000 帧、Camera 切换、10/30 分钟热稳态通过。
- [ ] `target_validated=true` 后才允许评审 `release_ready=true`。

## 10. 常见答辩问题

**为什么不用动态 Shape？** 固定 Shape 允许编译期内存规划、算子融合和确定性延迟，也避免 Runtime 分配。

**为什么参数少不代表一定快？** 高分辨率 Activation、DWConv/GAP 的 DDR 访问、Cast/QDQ 和不支持算子回退可能比参数量更决定延迟。

**为什么 Lite-SCA 只放低分辨率？** 它需要 GAP、1×1 C×C Conv 和通道乘法；低分辨率位置更容易控制带宽与功耗，同时保留全局校准收益。

**为什么 Manifest 初始必须失败关闭？** PC 训练和 ONNX 正确不能证明 ATC、NPU 落点、真机延迟、功耗与画质。缺任一目标证据就不具备发布资格。

最重要的工程原则是：模型指标、工具链可转换和产品量产是三套不同证据，必须用同一套制品 Hash 把它们串成闭环。
