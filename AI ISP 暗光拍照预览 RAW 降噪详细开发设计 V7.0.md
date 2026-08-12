# AI ISP 暗光拍照预览 RAW 降噪详细开发设计 V7.0

> 文档状态：V7.0 Final 量产技术基线，架构与量化语义冻结（2026-08-12）
>
> 目标平台：Huawei Mate40 Pro / Kirin 9000 Da Vinci NPU
>
> 目标模式：Dark Scene Photo Preview，30fps 预览
>
> 发布模型：Conditional MobileNAFNet-W16，固定剪枝拓扑 `[16,32,48,112]`
>
> 发布精度：FP16 Boundary/Condition + W8A8 INT8 LSQ+ Backbone
>
> 说明：本文中的参数量和 MAC 为冻结代码口径的解析审计值；时延、内存、功耗、温度和 NPU 覆盖率若未明确标注为真机实测，均为量产门槛，不代表目标端已经通过。

```text
v7_0_architecture_frozen=true
fixed_topology_id=V7-FIXED-16x32x48x112
topology_selection_complete=true
quantization_semantics_frozen=true
dynamic_affine_target_pending=true
target_validated=false
release_ready=false
```

## 0. 执行摘要

V7.0 是 Dark Scene Photo Preview RAW 降噪节点的最终量产技术基线。产品发布网络不再保留多候选结构，固定采用 `[16,32,48,112]` 四级通道：

- Dense 训练源网络保持 `[16,32,64,128]`，仅用于 S0/S1 收敛、蒸馏和生成唯一剪枝初始化；
- 发布网络固定为 `[16,32,48,112]`，Encoder `[2,2,4]`、Middle `4`、Decoder `[2,2,2]`；
- Encoder Stage3 和 Middle 的每个 MobileNAFBlock 保留 Lite-SCA，其他 Stage 不启用；
- Condition MLP/Head、Stage2 FiLM、Intro/Ending、Residual Add 和公共边界采用 FP16；
- Backbone、Lite-SCA、Stage3/Middle Dynamic Affine 采用 W8A8 INT8；
- 固定拓扑解析审计为 `695,284` 参数、`31.004G` MAC，相对 Dense 分别下降约 `26.60%` 和 `18.65%`；
- 模型继续预测 RAW Noise Residual，模型外执行 `RAW_out=clamp(RAW_in-noise_pred,0,1)`；
- 固定 `1×4×768×1024`、Full Tensor Single Pass，不使用 Dynamic Shape、Tile 或 Stitch；
- Main/Tele RYYB 共用一个条件式模型，RGGB Ultrawide 继续走传统 ISP NR。

V7.0 同时关闭四个量化设计缺口：

1. Q0 同时旁路 Activation FakeQuant 和 Weight FakeQuant，仅开启激活 Observer，确保校准前向是真正的 FP 模型分布；
2. Per-channel Weight LSQ Gradient Factor 按单个输出通道的元素数计算，不再使用整个权重 Tensor 的 `numel()`；
3. FiLM 审计直接捕获 Stage3/Middle 的真实 Feature、Gamma、Beta 和 Output，对 FP、FakeQuant 与整数参考三条路径做逐 Stage、逐 Camera 误差分析；
4. FakeQuant 公共 API 收敛为 `LearnableInt8FakeQuant`，只支持当前量产需要的 INT8，不再声明未实现的 2～16bit Q/DQ 导出能力。

V7.0 的“最终量产版本”表示架构、精度、接口、训练链和发布门禁已经最终冻结，不表示尚未取得的目标端证据已自动通过。真实 Main/Tele RYYB 训练、商用 ATC、唯一 OM 和 Kirin 9000 真机证据齐备前，必须保持 `target_validated=false`、`release_ready=false`。

### 0.1 V7.0 冻结变化

|项目|V7.0 冻结处理|
|---|---|
|发布 Feature Width|唯一固定为 `[16,32,48,112]`|
|Dense 训练源网络|`[16,32,64,128]`，不得作为发布拓扑|
|结构选择|产品决策已完成，不再执行多候选排序|
|固定拓扑参数量|`695,284`，发布前按冻结权重和 ONNX 复核|
|固定拓扑 MAC|`31,004,354,048`，即约 `31.004G`|
|P0|只执行 Dense→固定拓扑的结构化剪枝与恢复|
|Q0|Activation/Weight FakeQuant 全旁路，激活 Observer 透传采样|
|Weight LSQ|Per-output-channel 使用单通道元素数计算 Gradient Factor|
|FiLM Audit|直接审计 Stage3/Middle Dynamic Affine 的量化误差和整数等价性|
|FakeQuant API|INT8-only，训练、审计和 ONNX Q/DQ 语义一致|
|发布状态|量产技术基线已冻结；目标端证据未齐时仍为 No-Go|

### 0.2 不变的工程原则

- 物理 CFA 相位与模型语义通道分离，禁止按 Camera 名称猜测 RYYB 相位；
- Formatter 禁止二次减 Black Level；
- 模型公共 Condition 保持 FP32，图内只允许一次 FP32→FP16 Cast；
- 量产路径禁止逐像素 CPU 后处理、额外 CPU memcpy 和 CPU/GPU AI 回退；
- 无目标 DDK 时不得生成伪 OM，不得以 CPU ONNX Runtime 延迟冒充 NPU 性能；
- 画质、时延、内存、功耗和热稳定性只以目标数据与目标设备的可复现结果为准；
- 任一固定门禁失败时直接 No-Go，不得静默改变拓扑、位宽或精度边界。

## 1. 项目目标与范围

### 1.1 产品目标

面向 Huawei Mate40 Pro / Kirin 9000 的 Dark Photo Preview，建设可由 Camera HAL、AI Runtime 和后级 ISP 集成的 RAW 域 AI 降噪节点。

|项目|V7.0 量产基线|
|---|---|
|SoC|Kirin 9000 Da Vinci NPU|
|Camera|RYYB Main + RYYB Tele，共享一个模型|
|输入域|Linear Post-BLC/BPC/LSC、Pre-Digital-Gain RAW|
|模型输入|`packed_raw FP16[1,4,768,1024]` + `condition FP32[1,24]`|
|模型输出|`noise_pred FP16[1,4,768,1024]`|
|模型|Conditional MobileNAFNet-W16 V7.0 Fixed|
|发布 Feature Width|`[16,32,48,112]`|
|发布参数量|`695,284` 解析审计值，硬目标 `≤0.75M`|
|发布精度|Mixed Precision FP16 + W8A8 INT8 LSQ+|
|部署|Static ONNX opset 19 → ATC → 单一 OM|
|推理|Full Tensor Single Pass|
|AI 节点门槛|P50≤6ms、P95≤8ms、P99≤9ms、10ms 硬超时|
|整链门槛|Dark Photo Preview 稳定 30fps，单帧 `<33ms`|
|数据目标|10,000 组真实 RYYB，Main/Tele 各 5,000 组|

参数量、ROM、AI 时延、功耗、温度和 30fps 均须由唯一发布 OM 在目标端完成验证。解析值或开发机结果不得写入 Manifest 的真机实测字段。

### 1.2 负责范围

- Main/Tele RYYB Linear RAW 的单帧 Noise Residual Prediction；
- 暗部随机噪声、读噪、行列噪声、RYYB 通道相关噪声、色噪和纹理保真；
- 多 Sensor Condition、FiLM 和单模型共享；
- Teacher、Dense Student、KD、时序稳定训练、唯一目标结构化剪枝、恢复和 QAT；
- Static ONNX、OM 编译、图审计、Manifest、Hash 与回滚制品；
- Camera HAL/AI Runtime 的 DMA-BUF、Fence、Cache、一致性和失败闭锁契约；
- Main/Tele 独立画质、时序、时延、内存、功耗和热稳态验收。

### 1.3 不负责范围

- RGGB Ultrawide；该 Camera 使用传统 ISP NR，不进入 V7.0 模型；
- Demosaic、AWB、CCM、Tone Mapping、Sharpen、JPEG/Display 等后级 ISP 产品实现；
- HDR 多帧融合、光流或 Runtime 内的时序状态推理；
- 4K30 视频录制降噪；本项目的 30fps 指 Dark Photo Preview 支路；
- 在缺少真实目标数据、商用 DDK 或真机证据时宣称量产验证完成。

## 2. ISP Pipeline 与 RAW 域契约

### 2.1 冻结 Pipeline

```text
Sensor RYYB RAW12/RAW14
        │
        ▼
Black Level Correction
        │
Bad Pixel Correction
        │
Lens Shading Correction
        │
RAW Domain / BPC / LSC Profile Hash 准入
        │
Sensor Profile Semantic Pack
2D Physical RYYB → [R,Yr,Yb,B]
        │
Post-BLC/BPC/LSC Normalize
packed_raw FP16[1,4,768,1024]
        │
Conditional MobileNAFNet-W16 V7.0 Fixed
        │
noise_pred FP16[1,4,768,1024]
        │
NPU/ISP Vector Subtract + Clamp
        │
Semantic Unpack
[R,Yr,Yb,B] → 2D Physical RYYB
        │
Digital Gain
        │
Demosaic → AWB → CCM → Tone → Preview/JPEG
```

AI 节点接收的 Packed Tensor 对应上游 `2048×1536` 物理 RYYB 4:3 支路。Pack 后空间尺寸为 `1024×768`，NCHW 表达为 `[1,4,768,1024]`。

### 2.2 RAW Domain

输入域唯一冻结为：

```text
LINEAR_POST_BLC_BPC_LSC_PRE_DGAIN
```

Manifest 必须同时携带并校验：

```json
{
  "blc_applied": true,
  "bpc_applied": true,
  "lsc_applied": true,
  "formatter_subtract_black_level": false,
  "digital_gain_position": "after_ai_unpack"
}
```

若上游 BPC 未执行、状态未知或 RAW Domain/Profile Hash 不匹配，AI 节点必须 Bypass；不得在 Formatter 内临时执行另一套 BPC。

归一化唯一公式为：

$$
x=\operatorname{clip}\left(\frac{raw_{post\_lsc}}{white-black},0,1\right)
$$

`raw_post_lsc` 已完成 BLC/BPC/LSC，Formatter 不得再次减去 Black Level。`digital_gain` 只作为 Condition 描述 AI 输出后计划施加的增益，不表示增益已作用于输入 Tensor。

### 2.3 RYYB 物理相位与语义通道

公共模型通道固定为 `[R,Yr,Yb,B]`：

- `Yr`：Sensor Profile 中与 R 所在行列关系对应的第一类 Y 像素；
- `Yb`：Sensor Profile 中与 B 所在行列关系对应的第二类 Y 像素；
- `Y1/Y2` 仅可作为概念名称，不得替代物理相位注册。

支持 `ryyb`、`byyr`、`yryb`、`ybyr` 四种 2×2 物理相位。Main 和 Tele 可使用不同相位，但经 Profile Pack 后必须形成相同模型语义。Pack 与 Unpack 必须由同一 Sensor Profile 和 Unpack Profile 驱动，并满足位精确可逆。

所有 Crop 的 `x/y/width/height` 必须为非负偶数；训练和量产均禁止 90°/270° Rotation。

### 2.4 Static Shape 决策

V7.0 只允许：

```text
packed_raw: [1,4,768,1024]
condition:  [1,24]
```

Static Shape 用于在 ATC 编译阶段确定 UB/L2 Buffer、Tensor Lifetime、Workspace 和融合策略。V7.0 不提供 Dynamic Shape、多 Profile OM、Tile 或 Stitch 发布分支。

## 3. 公共 Tensor 与 Condition 接口

### 3.1 模型 I/O

|名称|DType|Shape|语义|
|---|---|---|---|
|`packed_raw`|FP16|`[1,4,768,1024]`|归一化 `[R,Yr,Yb,B]`|
|`condition`|FP32|`[1,24]`|ConditionSchemaV2|
|`noise_pred`|FP16|`[1,4,768,1024]`|同格点 RAW Noise Residual|

Condition 公共接口保持 FP32，Condition Encoder 入口执行唯一一次显式 FP32→FP16 Cast。禁止在 FiLM Head 或 Apply 节点重复 Cast。

### 3.2 ConditionSchemaV2

24 维 Condition 字段顺序冻结如下：

|Index|字段|用途|
|---:|---|---|
|0|`exposure_time_s`|曝光时间，Log2 归一化|
|1|`iso`|ISO，Log2 归一化|
|2|`analog_gain`|模拟增益|
|3|`digital_gain`|AI 后数字增益计划值|
|4|`noise_level`|归一化噪声等级|
|5|`noise_shot_a`|Shot Noise 系数|
|6|`noise_read_b`|Read Noise 系数|
|7|`sensor_temperature_c`|Sensor 温度|
|8|`scene_brightness`|场景亮度|
|9|`scene_ev`|场景 EV|
|10～13|`camera_*`|Camera Role One-hot|
|14～17|`sensor_profile_*`|Sensor Profile One-hot|
|18～21|`lens_*`|Lens Role One-hot|
|22|`metadata_valid`|元数据有效标志|
|23|`enhancement_strength`|图内唯一输出强度|

量产只允许 Main 和 Tele 的合法 Camera/Sensor/Lens 组合。元数据无效、字段越界、Profile Hash 不匹配或 One-hot 非法时必须 Bypass。

`enhancement_strength` 只在模型图内缩放一次 `noise_pred`。`strength=0` 时降噪结果必须形成可解释的恒等路径，Runtime 不得二次缩放。

### 3.3 Residual 输出

模型只输出 Noise Residual：

$$
noise_{pred}=f_\theta(x,c)
$$

模型外的 NPU/ISP Vector 后处理执行：

$$
raw_{out}=\operatorname{clip}(x-noise_{pred},0,1)
$$

OM 只输出 `noise_pred`；Subtract/Clamp 和 Semantic Unpack 不进入模型图，也不得落到逐像素 CPU 路径。

## 4. DMA-BUF 与 Runtime 契约

公共共享接口使用 DMA-BUF，不强制 ION，也不默认要求物理连续。允许 IOMMU/scatter-gather；仅当平台驱动明确要求时使用 CMA Heap。

冻结规则：

- Stream 初始化阶段导入 FD 一次并池化复用，同一 Buffer Index 不得逐帧更换 FD 或尺寸；
- 每帧只传 Buffer Index、FD、Offset、Stride、Valid Region 和 Producer Fence；
- 每帧额外 CPU `memcpy=0 Byte`、`map/unmap=0`；
- Producer/Consumer Fence 单调递增，按顺序等待并支持硬超时回收；
- 明确 Producer Cache Clean、Consumer Cache Invalidate 和 Buffer 生命周期；
- 输入准备目标 `1.0ms`、输出后处理目标 `0.7ms`；
- 生产路径禁止逐像素 CPU Subtract、Clamp、Pack 或 Unpack；
- NPU 不可用、Fence 超时、Manifest/Hash 不匹配或输出异常时，立即 Bypass 到传统 ISP NR；
- 禁止使用 CPU/GPU 执行同一 AI 模型作为量产回退。

Runtime 状态机保持：

```text
IDLE → NPU_IN_FLIGHT → CONSUMER_READY → IDLE
```

必须覆盖 Busy、Fence 乱序、FD 替换、额外拷贝、Cache 错误、超时恢复和 Camera 切换测试。

## 5. Conditional MobileNAFNet-W16 V7.0

### 5.1 Dense 训练源与发布拓扑

V7.0 明确区分训练源结构和产品发布结构：

|用途|Feature Width|是否可发布|
|---|---|---|
|Dense S0/S1 训练源|`[16,32,64,128]`|否|
|V7.0 固定剪枝模型|`[16,32,48,112]`|是，且是唯一拓扑|

发布拓扑配置冻结为：

```yaml
model: Conditional MobileNAFNet-W16-V7.0-Fixed
fixed_topology_id: V7-FIXED-16x32x48x112
image_channels: 4
base_width: 16
encoder_blocks: [2, 2, 4]
middle_blocks: 4
decoder_blocks: [2, 2, 2]
feature_channels: [16, 32, 48, 112]
condition_dim: 24
film_injection: [encoder_stage_2, encoder_stage_3, middle]
lite_sca: [encoder_stage_3, middle]
upsample: nearest_resize_plus_conv
output_semantics: noise_pred
```

### 5.2 发布网络拓扑

```text
packed_raw [1,4,768,1024]
        │
Intro Conv, 4→16, FP16
        │
Encoder Stage1: C16, 2×MobileNAFBlock
        │
Stride-2 Conv, 16→32
        │
FiLM Stage2 Apply, FP16
Encoder Stage2: C32, 2×MobileNAFBlock
        │
Stride-2 Conv, 32→48
        │
FiLM Stage3 Apply, INT8 Dynamic Affine
Encoder Stage3: C48, 4×MobileNAFBlock + Lite-SCA
        │
Stride-2 Conv, 48→112
        │
FiLM Middle Apply, INT8 Dynamic Affine
Middle: C112, 4×MobileNAFBlock + Lite-SCA
        │
Nearest Resize + Conv + Skip, C48
Decoder Stage3: 2×MobileNAFBlock
        │
Nearest Resize + Conv + Skip, C32
Decoder Stage2: 2×MobileNAFBlock
        │
Nearest Resize + Conv + Skip, C16
Decoder Stage1: 2×MobileNAFBlock
        │
Ending Conv, 16→4, FP16
        │
strength scale
        │
noise_pred [1,4,768,1024]
```

### 5.3 通道与分辨率

|Stage|发布 Channel|Packed Resolution|FiLM|Lite-SCA|
|---|---:|---:|---|---|
|Input|4|`768×1024`|—|—|
|Stage1|16|`768×1024`|无|无|
|Stage2|32|`384×512`|FP16|无|
|Stage3|48|`192×256`|INT8 Dynamic Affine|每 Block 一个|
|Middle|112|`96×128`|INT8 Dynamic Affine|每 Block 一个|

全部结构通道按 16 对齐。任何发布权重、Topology、ONNX 或 OM 出现非 `[16,32,48,112]` 通道都必须拒绝。

### 5.4 参数量与 MAC

冻结统计工具按 Conv、Depthwise Conv 和 Linear 的乘加统计 MAC；Add、Mul、Resize、GAP、Clip、Q/DQ 和 Cast 不计入 MAC，但必须进入节点、Activation、Workspace 与 DDR 报告。

|结构|参数量|MAC @ `1×4×768×1024`|用途|
|---|---:|---:|---|
|Dense 训练源|947,300|38,113,707,520|训练与剪枝初始化|
|V7.0 固定发布拓扑|695,284|31,004,354,048|唯一发布结构|
|下降比例|约 26.60%|约 18.65%|相对 Dense|

以上为冻结代码口径解析审计值。正式发布前必须对冻结模型、Topology JSON 和 ONNX 分别重算；三者必须一致。若不一致，视为拓扑漂移并 No-Go，不得选择其中较小的数值写入 Manifest。

## 6. MobileNAFBlock、Lite-SCA 与 Upsample

### 6.1 MobileNAFBlock

```text
Input
  │
  ├─ Spatial Branch
  │   1×1 Conv Expand, C→2C
  │   3×3 Depthwise Conv
  │   Static SimpleGate, 2C→C
  │   Lite-SCA（仅 Stage3/Middle）
  │   1×1 Conv Project, C→C
  │   Residual Scale β
  │   FP16 Residual Add
  │
  └─ FFN Branch
      1×1 Conv Expand, C→2C
      Static SimpleGate, 2C→C
      1×1 Conv Project, C→C
      Residual Scale γ
      FP16 Residual Add
```

保留 SimpleGate、Depthwise Conv、Residual Scaling 和 FFN，删除 LayerNorm2D。SimpleGate 切点必须在构造期冻结为常量，禁止动态 Slice、动态 Split 或依赖 Runtime Shape 的门控图。

### 6.2 Lite-SCA

每个指定 Block 的 Lite-SCA 为：

```text
Feature [N,C,H,W]
        │
Global Average Pool
        │
1×1 Conv, C→C，无降维
        │
HardSigmoid
        │
Channel Scale
        │
Feature × Scale
```

$$
hsigmoid(x)=\frac{\operatorname{clip}(x+3,0,6)}{6}
$$

位置冻结如下：

- Encoder Stage3 的 4 个 C48 Block：启用；
- Middle 的 4 个 C112 Block：启用；
- Encoder Stage1、Stage2 和全部 Decoder：禁用。

Lite-SCA 的 C×C Conv、量化器通道数、Scale Mul 和输出网格必须随固定拓扑一致。出现 C64、C128 或其他非发布通道属于制品污染。

### 6.3 Upsample

Decoder 统一使用 `Nearest Resize ×2 → 3×3 Conv`。不使用 PixelShuffle/DepthToSpace，Resize Scale 固定为 2，不允许动态尺寸输入。

## 7. Condition Encoder 与 FiLM

### 7.1 Condition Encoder

```text
condition FP32[1,24]
        │
唯一一次 Cast FP32→FP16
        │
Linear 24→64
        │
ReLU
        │
Linear 64→128
        │
ReLU
        │
三个 FiLM Head
```

FiLM Head 与固定拓扑同步冻结：

|注入位置|Feature C|Head 输出 `γ+β`|
|---|---:|---:|
|Stage2|32|64|
|Stage3|48|96|
|Middle|112|224|

Condition 的 24 个物理语义维度不得删除或重排。Head 权重和 Bias 采用零初始化，使初始调制接近恒等映射。

### 7.2 FiLM 公式

$$
F'=F\left(1+0.1\operatorname{HardTanh}(\gamma)\right)
+0.1\operatorname{HardTanh}(\beta)
$$

其中：

$$
\operatorname{HardTanh}(x)=\operatorname{clip}(x,-1,1)
$$

### 7.3 精度映射

|模块|冻结精度|
|---|---|
|Condition 公共输入|FP32|
|Condition MLP/FiLM Head|FP16|
|Stage2 FiLM Apply|FP16|
|Stage3 FiLM Apply|INT8 Dynamic Affine|
|Middle FiLM Apply|INT8 Dynamic Affine|

Stage3/Middle 必须验证 Feature、Gamma Affine、Beta Affine、INT32 累加和统一 Requant 的整数语义。若 ATC 图出现 `DQ→FP16 Mul/Add→Q`，则不满足发布要求。

## 8. 数据、增强与 RYYB 噪声模型

### 8.1 数据目标

V7.0 目标为 10,000 组真实 RYYB 数据：

|Camera|目标组数|独立训练场景下限|验证下限|Blind Test 下限|
|---|---:|---:|---:|---:|
|Main|5,000|3,000|300|500|
|Tele|5,000|3,000|300|500|

一组数据须包含可追踪的 Noisy RAW、Clean Reference 或可生成 Clean Reference 的对齐 Burst、Sensor/Camera/Lens Profile、曝光/增益/温度、BLC/BPC/LSC 状态与 Hash。Train、Validation 和 Blind Test 必须按 Scene 隔离，不得发生同一 Burst、同一场景或相邻帧泄漏。

Q0 使用不少于 4,096 帧，Main/Tele 各不少于 2,048 帧，可来自训练集或专用校准池，但不得使用 Blind Test。SIDD 只允许用于 Shape、梯度、剪枝、QAT、导出和状态机冒烟，不作为 RYYB 画质或量产证据。

### 8.2 Online Dynamic Crop

- Patch 训练使用 Packed RAW `256×256` Online Crop；
- Patch 逻辑 Batch 固定为 `4 Main + 4 Tele`；
- 全尺寸适配、Q0、导出和发布验证使用 Batch=1；
- 允许偶数起点 Crop、水平/垂直翻转和 180° Rotation；
- 禁止 90°/270° Rotation；
- 不使用离线复制扩增，不把增强样本计入真实数据规模。

### 8.3 RYYB 相关噪声

冻结相关噪声模型：

$$
\Sigma(x,c)=A(c)\operatorname{diag}\left(a(c)\odot\max(x,0)\right)A(c)^T
+\Sigma_{read}(c)
$$

- `c` 包含 Sensor、ISO、Analog/Digital Gain、Exposure 和 Temperature；
- `a(c)` 为四通道 Shot Noise 系数；
- `A(c)` 描述 R-Y、Y-B 和两个 Y 通道间的 Crosstalk/相关性；
- `Σ_read(c)` 为信号无关 Read Noise 协方差。

实现必须检查系数非负、协方差对称和半正定，并分别采样 Shot/Read 相关项。不同 Camera、ISO 和温度桶不得共用未经标定的协方差。

## 9. Loss 与 Preview 时序稳定性

### 9.1 Student 总损失

$$
L=L_{RAW}+0.5L_{Tone}+0.1L_{Gradient}+0.1L_{FeatureKD}
+0.05L_{AttentionKD}+0.05L_{Temporal}+0.01L_{Gate}
$$

- `L_RAW`：Linear Packed RAW 重建损失；
- `L_Tone`：版本化 RYYB Reference ISP 后的 RGB/Luma 损失；
- `L_Gradient`：边缘和暗部纹理梯度保持；
- `L_FeatureKD`：Stage3/Middle Teacher-Student 特征蒸馏；
- `L_AttentionKD`：Stage3/Middle 通道绝对值均值空间图蒸馏；
- `L_Temporal`：同一 Clean 下不同噪声或对齐连续帧的输出一致性；
- `L_Gate`：SimpleGate 两分支量化 Scale 约束。

### 9.2 Pseudo Temporal Loss

网络输出是 Noise Residual，不直接约束不同噪声 realization 的 `noise_pred` 相等。使用降噪结果一致性：

$$
z_i=\operatorname{clip}(x+n_i,0,1)
$$

$$
r_i=f_\theta(z_i,c),\qquad y_i=\operatorname{clip}(z_i-r_i,0,1)
$$

$$
L_{temp}=\frac{\left\|M\odot(y_1-y_2)\right\|_1}{\sum M}
$$

$$
M=M_{valid}M_{motion}M_{sat}
$$

`λ_temp` 默认 0.05，只允许在 0.02～0.05 范围搜索。真实连续帧训练或验证必须先做运动对齐，并使用 Forward/Backward Flow 一致性生成遮挡 Mask。推理模型保持单帧无状态。

## 10. 分阶段训练与固定拓扑流程

### 10.1 冻结阶段

|阶段|模型/精度|主要目标|冻结周期或退出条件|
|---|---|---|---|
|T0|Conditional NAFNet-W32 Teacher FP32|学习 RAW Restoration|Main/Tele 分桶画质达标|
|S0|Dense W16 `[16,32,64,128]` FP32|独立监督收敛|无 KD 也具备稳定基线|
|S1|Dense W16 KD/Temporal|特征、Attention 和时序蒸馏|单帧画质和 Flicker 门槛通过|
|P0|固定 `[16,32,48,112]`|真实结构化剪枝与恢复|标称 160k Step，最多 220k Step|
|P1|固定拓扑 FP16 全尺寸|适配 `768×1024` 分布|10k Step，全尺寸画质通过|
|Q0|固定拓扑 FP 校准|收集激活统计，不执行任何 FakeQuant|≥4,096 帧，FP 等价通过|
|Q1|固定拓扑 LSQ+ 探针|量化参数短程适配|2k Step，量化硬门槛通过|
|Q2|固定拓扑 Mixed QAT|权重和量化参数联合恢复|50k～80k Step 或收敛|
|Q3|固定拓扑 Full-Resolution QAT|最终全尺寸适配|10k Step，量化参数冻结|
|E0|冻结导出|ONNX/OM/Manifest|图审计和真机门禁通过|

P0 在 160k Step 后若验证指标仍持续改善，可继续训练，但总步数不得超过 220k；采用同一 Scene 隔离验证集、固定评估频率和预先登记的 Early-stop 规则。不得因 P0/Q1 失败而更换通道结构、恢复其他候选或切换量化位宽。

### 10.2 Batch 与显存

- Patch 阶段逻辑 Batch=8，固定 Main/Tele 各 4；显存不足时用梯度累积保持逻辑比例；
- Full Resolution 阶段 Batch=1，可启用 Activation Checkpointing；
- Q0 Batch=1，Observer 只透传并收集统计；
- Q3 必须保持 FakeQuant 和发布量化边界，不得回退为纯 FP16 Fine Tune；
- Q3 后重新执行饱和率、Q/DQ、FiLM、静态 Shape 和全尺寸数值审计。

### 10.3 Checkpoint 兼容

V7.0 改变了固定通道、量化器类型、Q0 状态语义和 LSQ Gradient Factor。旧版 QAT Checkpoint 不兼容 V7.0，禁止部分加载量化器状态或沿用旧 Scale/Offset。允许加载经过 Hash 校验的 Dense S1 FP 权重作为 P0 输入；固定拓扑从 P0 开始生成全新的权重和量化状态，并完整执行 Q0～Q3。

Q1 Checkpoint 续训 Q2/Q3 时仍必须运行最终 FiLM 三路径审计。校准批的 Device/DType 转换器须位于 `train_qat()` 公共作用域，由首次 Q0、Checkpoint Resume 和最终 Audit 共用；禁止只在首次 Q0 分支定义，否则续训路径无法形成一致的审计输入。

## 11. 唯一固定结构化剪枝

### 11.1 固定目标

```text
source_feature_channels=[16,32,64,128]
target_feature_channels=[16,32,48,112]
fixed_topology_id=V7-FIXED-16x32x48x112
```

结构选择已由产品和平台联合决策冻结。训练流水线不再计算候选排序，也不输出“赢家”或“领跑者”字段。固定拓扑报告只证明从 Dense 到唯一目标的依赖传播、数值恢复和发布一致性。

### 11.2 剪枝规则

- 使用真实 Dependency Graph 改变 Conv、DWConv、Skip、FiLM Head、Lite-SCA 和 Decoder Tensor Shape；
- Stage3 从 64 固定裁剪到 48，Middle 从 128 固定裁剪到 112；
- Stage1=16、Stage2=32、Intro、Ending、Condition Encoder 和公共 I/O 不剪；
- Lite-SCA 的 C×C Conv 必须随所属 Stage 同步裁剪；
- Static SimpleGate 两分支、Depthwise groups、Residual Scale 和量化器通道必须同步；
- 所有发布通道保持 16 的倍数；
- 必须通过前向、反向、保存/加载、拓扑重建和静态 ONNX 导出；
- 非结构化稀疏不计入端侧剪枝成果。

### 11.3 P0/P1 门禁

- P0 恢复后相对 Dense：RAW PSNR 回归不超过 0.03dB、SSIM 回归不超过 0.0005、ΔE00 增量不超过 0.1；
- Main/Tele 最差桶、高 ISO、高温、暗部纹理和 RYYB 色噪不得异常；
- P1 使用全尺寸输入重新验证画质、Activation 峰值和显存策略；
- 实际参数量、MAC、Feature Width、FiLM Head 和 Lite-SCA 通道必须与本设计一致；
- 任一门禁失败均直接 No-Go，由项目评审决定是否重新立项修改 V7.x，不得在 V7.0 制品中暗改拓扑。

## 12. Mixed Precision W8A8 LSQ+ QAT

### 12.1 精度骨架

|模块|发布精度|
|---|---|
|`packed_raw` 公共输入|FP16|
|Intro Conv|FP16|
|Backbone Pointwise/DWConv|W8A8 INT8|
|Static SimpleGate|INT8 输入，INT32 Multiply，INT8 Requant 输出|
|Lite-SCA|W8A8 INT8 区域|
|Condition MLP/FiLM Head|FP16|
|Stage2 FiLM Apply|FP16|
|Stage3/Middle FiLM Apply|INT8 Dynamic Affine|
|MobileNAFBlock Residual Add|FP16|
|Ending Conv|FP16|
|`noise_pred` 公共输出|FP16|

权重为 Signed Symmetric Per-output-channel W8，激活为 Signed Per-tensor A8，并使用 LSQ+ 学习激活 Scale/Offset。不存在多位宽、全 INT8、全 FP16 或多套发布精度分支。

### 12.2 INT8-only FakeQuant API

V7.0 公共量化器语义统一为：

```text
LearnableInt8FakeQuant(
    symmetric: bool,
    learnable_offset: bool,
    channel_count: Optional[int],
    channel_axis: int = 0
)
```

API 不接受 `bits` 参数：

- Weight W8：Per-output-channel、Signed Symmetric、INT8 存储范围 `qmin=-128`、`qmax=127`、`zero_point=0`；
- Activation A8：Per-tensor、Signed INT8 Storage、`qmin=-128`、`qmax=127`；
- Activation LSQ+ Offset 在导出冻结时吸收到合法 INT8 Zero-point；
- ONNX `QuantizeLinear/DequantizeLinear` 的 Zero-point Tensor 必须为 INT8；
- Weight Q/DQ 必须携带 `axis=0`，Activation Q/DQ 不携带 per-channel Axis；
- 配置中若出现非 8 的 `weight_bits` 或 `activation_bits`，初始化即失败；
- 图中出现 UINT8、INT16 或其他量化存储类型时直接 No-Go。

该定义使训练 FakeQuant、整数参考、审计报告和 ONNX Q/DQ 的能力边界完全一致。

### 12.3 Q0 真正 FP 校准

Q0 必须将 Observer 和 FakeQuant 状态解耦。阶段状态冻结如下：

|对象|Observer|FakeQuant|Q0 前向行为|
|---|---|---|---|
|Activation Quantizer|Enabled|Disabled|记录 FP 激活并原样透传|
|Weight Quantizer|Disabled|Disabled|使用原始 FP Weight|
|输出 Quantizer|Enabled|Disabled|记录 FP 输出并原样透传|
|Protected FP16 Island|Not applicable|Not applicable|保持原始 FP16 行为|

Q0 流程：

1. 从 P1 FP16 固定拓扑构造 QAT Wrapper，但所有 FakeQuant 默认关闭；
2. 开启 Activation/Output Observer，Weight Observer 保持关闭；
3. 以 Main/Tele 等量且分 ISO/亮度/温度覆盖的 ≥4,096 帧执行前向；
4. Q0 前向中的 Conv/Linear 必须使用未经 FakeQuant 的 FP Weight；
5. Activation Observer 以确定性 Reservoir 保留最多 64 个观察块，避免只覆盖前序桶；
6. 采用亮度桶等权 MSE 选择初始范围，并保留 10% 对称余量；
7. 校准完成后冻结 Observer，写入 Activation 初始 Scale/Offset；
8. 进入 Q1 前，才从当前 FP Weight 按输出通道初始化 Weight Scale；
9. 开启 Activation/Weight/Output FakeQuant，执行 Q1。

Q0 必须执行双路径等价测试：同一模型权重、同一输入、同一 dtype 下，普通 FP 模型与 Q0 Wrapper 输出 `max_abs_diff=0`。若底层确定性限制无法位精确比较，允许的唯一降级门槛为 FP32 `≤1e-7`、FP16 `≤1 ULP`，并须在报告中记录 Kernel 与原因。

Q0 报告必须明确记录：

- Activation/Weight FakeQuant 状态；
- Observer 覆盖帧数和 Main/Tele、ISO、亮度、温度桶分布；
- 每个 Activation 量化器的范围、Scale、Offset、MSE 和初始饱和率；
- 每个 Weight 量化器进入 Q1 前的初始化来源和时间点；
- FP 等价测试的最大误差及是否通过。

任何 Weight FakeQuant 在 Q0 被调用、任何 Observer 输出被量化、或下游范围依赖临时量化结果，均直接判定 Q0 失败。

### 12.4 Per-channel Weight LSQ Gradient Factor

LSQ Scale 梯度缩放统一使用：

$$
g=\frac{1}{\sqrt{N\times Q_p}}
$$

其中 W8 的 `Qp=127`。`N` 的定义冻结为：

|量化对象|N 的定义|
|---|---|
|Per-tensor Activation|当前 Activation Tensor 的全部元素数|
|普通 Conv2d Per-channel Weight|`(Cin/groups)×Kh×Kw`|
|Depthwise Conv2d Per-channel Weight|`1×Kh×Kw`|
|Linear Per-channel Weight|`in_features`|

禁止在 Per-channel Weight 中使用整个 Weight Tensor 的 `numel()`。Scale 的每个输出通道使用相同 `N_channel` 公式独立缩放；对称 Weight 不学习 Offset。Activation LSQ+ 的 Scale/Offset 继续按 Per-tensor `N_tensor` 缩放。

`lsq_gradient_audit_v7_0.json` 必须逐层记录：模块路径、算子类型、Weight Shape、Channel Axis、`N_channel`、`Qp`、期望 Factor、实际 Factor 和一致性结果。实际值与公式值的相对误差须 `≤1e-7`。

### 12.5 Q1/Q2/Q3

- Q1 只训练量化参数，执行 2k Step；Q1 是固定拓扑量化门禁，不负责结构选择；
- Q1 后只允许对失败层每次扩张 5% 范围，每次扩张必须重新验证并记录；
- 任一层最终 `saturation_rate>=0.001` 直接失败；
- LSQ+ Offset 学习率按当前 Scale 缩放，避免窄范围层网格漂移；
- Q2 联合训练固定拓扑权重和量化参数，执行 50k～80k Step；
- Q3 使用发布全尺寸执行 10k Step，固定量化网格，只更新允许的模型参数；
- Q3 冻结量化参数前后，同一输入的前向结果必须完全一致；
- Q3 后重新执行所有量化、FiLM、ONNX 和画质门禁。

### 12.6 SimpleGate 与 Lite-SCA 整数语义

SimpleGate：

```text
INT8 Left × INT8 Right
        │
INT32 Element-wise Multiply
        │
Paired Per-tensor Scale
        │
Requant + Saturate
        │
INT8 Gate Output
```

两分支必须具有可审计的 Branch Scale 和共同 Gate Output Scale。禁止直接执行 INT8 饱和乘法。

Lite-SCA 在 INT8 区域内执行：

- GAP 使用足够宽的累加器并 Requant；
- C×C 1×1 Conv 使用 W8A8；
- HardSigmoid 使用常量 Clip/Scale 分段线性图；
- Feature×Channel Scale 使用 INT32 中间结果和统一 Requant；
- 输出重新进入所属 Block 的 INT8 Spatial Project 路径。

必须单独报告 GAP/ReduceMean、HardSigmoid、Mul 的算子落点、Cast、DDR 和融合结果。出现 CPU/GPU 回退或未批准 FP16 岛时直接 No-Go。

## 13. Stage3/Middle FiLM 量化审计

### 13.1 审计目标

FiLM 审计必须测量真正进入 Stage3 和 Middle Dynamic Affine 的张量，禁止用受保护的 ConditionEncoder 输出差异代替 FiLM 量化误差。

ConditionEncoder 仅执行 FP16 健康检查：

- 公共 FP32→FP16 Cast 数量为 1；
- 三个 Head Shape 分别为 64、96、224；
- 输出不存在 NaN/Inf；
- Main/Tele 合法 Condition 均产生有效参数。

上述检查不计入 Stage3/Middle 量化误差结论。

### 13.2 三路径审计

对同一份 QAT 实值权重、同一批输入和同一组冻结 Scale/Zero-point，分别执行：

1. **FP Shadow**：旁路 Stage3/Middle 的四个量化器，执行 FP Dynamic Affine；
2. **FakeQuant Path**：启用 Feature/Gamma/Beta/Output FakeQuant；
3. **Integer Reference**：显式执行 INT8 Feature×INT8 Gamma→INT32 Product、对齐 Beta、INT32 Add、统一 Requant 和 INT8 输出。

FakeQuant Path 与 Integer Reference 必须先把训练期连续 Offset 冻结为同一个 INT8 Zero-point，再共用完全一致的 Scale、Zero-point、Qmin/Qmax。禁止直接拿训练期连续 Offset 的 FakeQuant 输出与取整 Zero-point 的整数参考比较，否则测到的是网格冻结差异，不是整数算术等价误差。

FP Shadow 必须取自 QAT 模型当前实值张量，避免把 QAT 权重训练漂移误算为量化误差。每帧通过 Hook 捕获：

- Stage3 Pre-FiLM Feature `N×48×192×256`；
- Stage3 Gamma/Beta Affine `N×48×1×1`；
- Stage3 Post-FiLM Output；
- Middle Pre-FiLM Feature `N×112×96×128`；
- Middle Gamma/Beta Affine `N×112×1×1`；
- Middle Post-FiLM Output。

审计使用 Q0 的 ≥4,096 帧并流式计算，不得把全部 Feature 常驻内存。Main/Tele 各至少 2,048 帧；P99 使用确定性 Reservoir 或固定 Histogram 近似，并记录算法和容量。

### 13.3 误差指标与门禁

Stage3/Middle、Main/Tele、Feature/Gamma/Beta/Output 分别报告：

- 样本数和有效元素数；
- Mean Absolute Error；
- RMSE；
- P99 Absolute Error；
- Max Absolute Error；
- SQNR；
- Saturation Rate；
- NaN/Inf 数量；
- Integer Accumulator Absolute Max；
- INT32 Overflow 标志。

核心公式：

$$
SQNR=10\log_{10}\frac{E[x_{fp}^2]}{E[(x_{fp}-x_q)^2]+\epsilon}
$$

必须同时比较 `FP Shadow↔FakeQuant`、`FakeQuant↔Integer Reference` 和 `FP Shadow↔Integer Reference`。

硬门槛：

- FakeQuant 与 Integer Reference 的 Output `max_abs_error≤output_scale`，即不超过一个输出量化步长；
- 所有相关量化器 `saturation_rate<0.001`；
- Main/Tele 在 Stage3/Middle 均有有效样本；
- NaN/Inf 数量为 0；
- `int32_overflow=false`；
- 冻结 Scale、Zero-point、Axis 和 Qmin/Qmax 与 ONNX Q/DQ 完全一致。

任一 Stage 或 Camera 失败均直接 No-Go。ATC 融合仍须目标图验证，软件整数等价通过不能将 `dynamic_affine_target_pending` 自动改为 false。

## 14. ONNX、ATC 与 OM

### 14.1 唯一静态 ONNX

V7.0 只发布一个 opset 19 ONNX：

```text
packed_raw: FP16 [1,4,768,1024]
condition:  FP32 [1,24]
noise_pred: FP16 [1,4,768,1024]
```

公共图要求：

- `fixed_topology_id=V7-FIXED-16x32x48x112`；
- Condition 直接 Cast 数量恰好为 1；
- 公共输出明确为 FP16；
- Q/DQ Zero-point 为 INT8，Weight Q/DQ Axis=0；
- 禁止动态 Shape、动态 Gate/Slice、LayerNorm、PixelShuffle 和非白名单算子；
- Nearest Resize Scale 为编译期常量；
- Lite-SCA 的 GAP、Conv、HardSigmoid、Mul 均为静态 Shape；
- Stage3/Middle 的 Feature/Gamma/Beta/Output 具有显式、可追踪的 Q/DQ；
- ONNX Runtime 只用于数值一致性，不作为部署性能证据。

### 14.2 ATC 审计

商用目标 ATC/DDK 可用后必须检查：

1. Conv、Depthwise Conv 与相邻 Q/DQ 的融合；
2. Static SimpleGate 是否保持 INT8×INT8→INT32→Requant；
3. Lite-SCA GAP/Conv/HardSigmoid/Mul 的 NPU 落点和 DDR；
4. Stage3/Middle Dynamic Affine 是否无 `DQ→FP16 Mul/Add→Q`；
5. Stage2 FP16、Residual Add FP16 与 INT8 主干间的 Cast 数量；
6. Nearest Resize + Conv 是否无 CPU/GPU 回退；
7. Q/DQ Zero-point DType 和 Axis 是否未被工具链改写；
8. 峰值内存、Workspace、频率档、P50/P95/P99 和超时；
9. 整图 NPU 覆盖率是否为 100%。

### 14.3 OM 原则

只对固定拓扑生成：

```text
dark_preview_ryyb_4x3_v7_0_int8_fp16.om
```

无目标 DDK 时导出流程必须返回失败闭锁报告，禁止生成占位或伪 OM。目标端失败时保持 No-Go，不得静默换用旧模型、其他通道或未评审量化策略。

## 15. 性能预算与 Runtime 集成

### 15.1 AI 节点硬门槛

|指标|量产门槛|初始状态|
|---|---:|---|
|P50|≤6ms|待真机|
|P95|≤8ms|待真机|
|P99|≤9ms|待真机|
|硬超时|10ms|待真机|
|NPU 覆盖率|100%|待 ATC/真机|
|CPU/GPU AI 回退|0|待真机|

### 15.2 整链规划预算

|节点|规划预算|
|---|---:|
|RAW 准备、BLC/BPC/LSC、Pack/Queue|5～8ms|
|AI NPU|6～9ms|
|Subtract/Clamp/Unpack 与后级 ISP|10～15ms|
|总计|`<33ms`|

整链必须在真实 Preview 调度、Camera 切换、Fence、Cache 和热稳态条件下验证 30fps。

### 15.3 暗光触发与回退

暗光触发使用带 Enter/Exit 滞回和连续帧计数的状态机，Condition 第 23 维用于平滑 Ramp。触发阈值由版本化 Runtime Profile 管理，不固化在模型权重中。

以下情况必须 Bypass：

- Camera/Sensor/Lens 或 RAW Domain/Profile 不合法；
- Condition 无效；
- NPU、OM、Buffer、Fence 或 Cache 异常；
- 单帧达到 10ms 硬超时；
- 连续异常达到 Runtime Profile 熔断门槛；
- 温度、功耗或内存进入平台保护状态。

回退只允许传统 ISP NR，不允许 CPU/GPU 执行同一 AI 模型。

## 16. 测试与验收矩阵

### 16.1 接口和 RAW 正确性

- 四种 RYYB 相位 Pack/Unpack 位精确；
- Main/Tele 使用不同相位时仍形成相同 `[R,Yr,Yb,B]` 语义；
- Odd Crop、非法相位、非法 Condition、BLC/BPC/LSC 状态或 Hash 不匹配被拒绝；
- Formatter 不二次减 Black Level，Digital Gain 位于 AI Unpack 后；
- Static I/O Shape/DType、Strength=0 恒等路径和 Residual 符号正确；
- DMA-BUF FD 池化、Stride、Offset、Fence、Cache、生命周期、超时恢复和 0 Byte CPU memcpy 通过。

### 16.2 固定模型结构

- 发布 Feature Width 严格为 `[16,32,48,112]`；
- Encoder `[2,2,4]`、Middle `4`、Decoder `[2,2,2]`；
- Lite-SCA 恰好位于 Stage3 四个 Block 和 Middle 四个 Block；
- Stage1、Stage2、Decoder 无 Lite-SCA；
- FiLM Head 输出严格为 `64/96/224`；
- 图中不存在 LayerNorm、PixelShuffle 和动态 SimpleGate；
- 参数量为 695,284，MAC 为 31,004,354,048，模型/Topology/ONNX 三方一致；
- FiLM、Lite-SCA、DWConv、Skip 和量化器 Shape 一致。

### 16.3 Q0 FP 校准

- Observer 和 FakeQuant 有独立状态开关；
- Q0 Activation/Output Observer 开启但原样透传；
- Q0 所有 Activation/Weight/Output FakeQuant 均关闭；
- Q0 Conv/Linear 使用原始 FP Weight；
- 普通 FP 模型与 Q0 Wrapper 满足冻结等价门槛；
- Weight Scale 只在 Q0 完成、进入 Q1 前从 FP Weight 初始化；
- ≥4,096 帧且 Main/Tele 等量，Reservoir 覆盖后续 Camera/ISO 桶；
- 报告无临时量化导致的下游范围污染。

### 16.4 LSQ 与 INT8 API

- Per-channel Conv Weight 的 `N_channel=(Cin/groups)×Kh×Kw`；
- Depthwise Weight 的 `N_channel=Kh×Kw`；
- Linear Weight 的 `N_channel=in_features`；
- Per-tensor Activation 使用整个 Activation Tensor 元素数；
- Gradient Factor 审计相对误差 `≤1e-7`；
- FakeQuant API 不接受非 INT8 位宽；
- Weight 为 INT8 对称 Per-channel，Activation 为 INT8 Per-tensor；
- ONNX Q/DQ Zero-point 为 INT8，Weight Axis=0；
- 图中不存在 UINT8、INT16 或伪多位宽路径；
- 每个量化器饱和率 `<0.001`。

### 16.5 FiLM 与导出

- ConditionEncoder 只作为受保护 FP16 健康检查；
- Stage3/Middle 直接捕获真实 Feature/Gamma/Beta/Output；
- Main/Tele 分别报告 MAE、RMSE、P99、Max、SQNR 和饱和率；
- FakeQuant 与整数参考 Output 误差不超过一个输出 Scale；
- NaN/Inf 为 0，INT32 无溢出；
- Intro/Ending/Stage2 FiLM/Residual Add 为 FP16；
- ONNX opset 19、固定 Shape、公共输出 FP16、单一 Condition Cast；
- ATC 图无 Dynamic Affine FP16 回退、Lite-SCA CPU/GPU 回退或隐藏 Cast 风暴。

### 16.6 画质和时序

- Main/Tele 分别统计 RAW PSNR、SSIM、Tone-domain PSNR/SSIM、ΔE00 和暗部纹理；
- 独立报告 ISO、Analog/Digital Gain、Exposure、Temperature、亮度和场景类型桶；
- 检查 R-Y、Y-B、Yr-Yb 色噪和 Crosstalk；
- Blind Test 和主观评测覆盖平坦暗区、肤色、文字、细纹理、高亮饱和和运动场景；
- Pseudo Temporal 与真实连续帧分别报告 Flicker、纹理损失、拖影和遮挡边界；
- 时序收益不得突破单帧画质硬门槛。

### 16.7 真机量产验收

- 商用 ATC 生成唯一 OM，NPU 覆盖 100%；
- AI P50≤6ms、P95≤8ms、P99≤9ms、10ms 硬超时；
- Dark Photo Preview 整链稳定 30fps；
- 每帧额外 CPU memcpy 为 0 Byte；
- 峰值内存、Workspace、功耗和频率档达标；
- 10,000 帧稳定性、10/30 分钟热稳态通过；
- Main/Tele 切换、App 前后台、休眠恢复、超时熔断和传统 ISP 回滚通过。

## 17. 发布制品与 Manifest

### 17.1 唯一固定拓扑制品

V7.0 发布目录应包含：

```text
model_v7_0_mixed_qat.safetensors
dark_preview_ryyb_4x3_v7_0_mixed.onnx
dark_preview_ryyb_4x3_v7_0_int8_fp16.om
topology_v7_0_fixed.json
fixed_topology_report_v7_0.md
quant_policy_v7_0_mixed.json
q0_fp_calibration_report_v7_0.json
lsq_gradient_audit_v7_0.json
film_quantization_audit_v7_0.json
lite_sca_quantization_audit_v7_0.json
onnx_export_report_v7_0.json
atc_compile_report_v7_0.json
target_profile_report_v7_0.json
model_manifest_v7_0.json
condition_schema_v2.json
sensor_profiles_ryyb.json
unpack_profiles_ryyb.json
raw_domain_profile_v7_0.json
bpc_profiles_ryyb.json
lsc_profiles_ryyb.json
noise_profiles_ryyb.json
reference_isp_profile.json
buffer_contract_v1.json
```

不生成候选 Selection Report、开发候选状态文件或被淘汰拓扑的可执行制品。商用 DDK 不可用时，OM、ATC Report 和 Target Profile Report 必须明确缺失或失败闭锁，不得填充伪成功内容。

### 17.2 Manifest Hash 与状态

`model_manifest_v7_0.json` 至少记录：

- Model、Weight、Topology、Quant Policy、ONNX 和 OM Hash；
- Condition Schema、Sensor、Unpack、RAW Domain、BPC、LSC、Noise 和 Reference ISP Hash；
- Buffer Contract Version；
- Static Input/Output Shape 与 DType；
- `fixed_topology_id=V7-FIXED-16x32x48x112`；
- Feature Width `[16,32,48,112]`、Lite-SCA 位置、Block 数和 FiLM Head Shape；
- 参数量、MAC 及统计工具版本；
- Q0 FP Calibration、LSQ Gradient、FiLM Quantization 和 ONNX Export Report Hash；
- `v7_0_architecture_frozen`、`topology_selection_complete`、`quantization_semantics_frozen`；
- `dynamic_affine_target_pending`、`target_validated`、`release_ready`；
- ATC 版本、SoC Version、固件、设备、频率档和 Profiling 条件；
- AI 时延、NPU 覆盖、CPU memcpy、功耗、温度和稳定性证据路径。

任何关键 Hash 不匹配都必须拒绝加载，禁止部分替换模型、Profile、Topology 或 Quant Policy。

## 18. Go/No-Go

只有以下证据全部满足，才能设置：

```text
dynamic_affine_target_pending=false
target_validated=true
release_ready=true
```

量产 Go 条件：

1. Main/Tele 各 5,000 组真实 RYYB 数据、Scene 隔离、Blind Test 和数据卡通过；
2. RAW Domain、物理 CFA、Pack/Unpack、Condition 和全部 Profile Hash 契约通过；
3. 唯一固定拓扑完成 P0/P1，结构、参数量、MAC 和画质门槛通过；
4. Q0 同时旁路 Activation/Weight FakeQuant，FP 等价和校准覆盖通过；
5. Per-channel Weight LSQ Gradient Factor 审计逐层通过；
6. INT8-only API、Q/DQ DType、Zero-point、Axis 和饱和率通过；
7. Stage3/Middle FiLM 的 FP/FakeQuant/Integer 三路径审计通过；
8. Dense、剪枝、KD、Temporal、Full Resolution 和 Mixed QAT 画质门槛全部通过；
9. SimpleGate、Lite-SCA 和 Dynamic Affine 的整数语义通过；
10. 商用 ATC 生成唯一 OM，图中无非预期 FP16 或 CPU/GPU 回退；
11. Main/Tele 独立画质、时序和主观盲测通过；
12. AI 6/8/9/10ms 与整链 30fps 通过；
13. DMA-BUF/Fence/Cache、0 Byte CPU memcpy、内存和 Camera 切换通过；
14. 10,000 帧、10/30 分钟热稳态、功耗和平台保护策略通过；
15. 传统 ISP Bypass、超时熔断和版本回滚通过；
16. Manifest、制品 Hash、工具链和全部审计报告可追溯。

任一项缺失或失败均为 No-Go。开发机 CPU 冒烟、解析参数量、理论 MAC 或 ORT 延迟不能替代目标端证据。

## 19. 工程实施映射

本文定义后续代码实施要求，但本文交付本身不包含代码改动。

|能力|V7.0 实施方向|
|---|---|
|Model|冻结 `[16,32,48,112]`、Head `64/96/224` 和唯一 Topology ID|
|Pruning|Dense 只剪到唯一固定拓扑，删除多候选排序和可执行制品|
|Q0|拆分 Observer/FakeQuant 开关，Activation/Weight FakeQuant 全旁路|
|LSQ|Per-channel Weight 使用单输出通道元素数计算 Gradient Factor|
|Quant API|替换为 INT8-only `LearnableInt8FakeQuant`，删除伪多位宽语义|
|FiLM Audit|捕获 Stage3/Middle 真实输入，执行 FP/FakeQuant/Integer 三路径审计|
|Training|S0/S1→P0 160k/220k→P1 10k→Q0→Q1 2k→Q2 50k～80k→Q3 10k|
|Export|Static ONNX、INT8 Q/DQ、单 Cast、Lite-SCA 与 Dynamic Affine 图审计|
|Release|V7.0 Manifest、固定拓扑制品、ATC/真机证据和失败闭锁|
|Runtime|DMA-BUF 零拷贝、Vector 后处理、10ms 超时和传统 ISP Bypass|

## 20. 主要风险与控制

|风险|影响|控制措施|
|---|---|---|
|固定拓扑不再有候选回退|画质或时延失败阻断发布|P0/P1/Q1 失败直接 No-Go，通过正式 V7.x 变更重新评审|
|Q0 Weight FakeQuant 未真正关闭|Activation 范围被量化权重污染|独立开关、调用计数、FP 双路径等价和报告硬门禁|
|Per-channel LSQ 使用整 Tensor 元素数|Weight Scale 梯度过小|逐层记录 `N_channel` 和 Factor，公式相对误差门禁|
|FiLM 审计只测 ConditionEncoder|Dynamic Affine 真实误差不可见|Hook Stage3/Middle，三路径、逐 Camera、逐 Tensor 报告|
|API 位宽语义与 Q/DQ 不一致|导出出现错误 DType/Range|INT8-only API，拒绝非 8bit 配置，ONNX DType 审计|
|Lite-SCA ReduceMean/Mul 落到非 NPU|延迟和功耗失控|静态图、整数参考、100% NPU 硬门槛|
|FP16 Residual Add 产生 Cast 风暴|融合失败、DDR 增加|逐 Stage 统计 Cast/QDQ，目标图门禁|
|Dynamic Affine 回退 FP16|精度策略失真|拒绝 `DQ→FP16 Mul/Add→Q`，保持 Pending 状态|
|RYYB 相位或 Y 通道交换|颜色伪影|Profile 驱动、四相位位精确测试|
|BPC/LSC 域不一致|训练部署域偏移|状态与 Hash 准入，非法即 Bypass|
|Main/Tele 数据不平衡|共享模型偏置|各 5,000 组、Patch Batch `4+4`、分 Camera 门禁|
|无真机时过早承诺性能|项目风险不可见|目标端项目保持 Pending，只报告可复现证据|

## 21. 最终版本定义

V7.0 的冻结关键词为：

> **Conditional MobileNAFNet-W16**
>
> **Fixed Feature Width `[16,32,48,112]`**
>
> **Middle=4 + Stage3/Middle Lite-SCA**
>
> **16 Channel NPU Alignment**
>
> **FP16 Condition/Boundary + W8A8 INT8 Backbone**
>
> **True-FP Q0 Calibration**
>
> **Per-channel LSQ Gradient Scaling**
>
> **Stage3/Middle FiLM Quantization Audit**
>
> **INT8-only FakeQuant/QDQ Semantics**
>
> **Static Shape Full Tensor Single Pass**
>
> **RYYB Sensor-conditioned Noise Model**
>
> **RAW Residual Noise Prediction**
>
> **DMA-BUF Zero-copy Runtime**

V7.0 固定 `[16,32,48,112]` 为唯一产品拓扑。Dense `[16,32,64,128]` 只承担训练和剪枝初始化职责，不能进入发布目录。训练链、量化语义、公共接口、发布制品和 Go/No-Go 门禁不得在制品生成阶段临时改变。

V7.0 是最终量产技术基线，不是未经验证即可发布的声明。完成真实 Main/Tele 数据训练、Q0/Q1/Q2/Q3、所有软件审计、商用 ATC 编译和 Kirin 9000 真机门禁前，`dynamic_affine_target_pending=true`、`target_validated=false`、`release_ready=false` 不得改变。

## 22. 参考基线

1. `AI ISP 暗光拍照预览 RAW 降噪详细开发设计 V6.3.md`：RAW 域、Condition、数据、损失、Runtime 和目标端门禁的工程基线。
2. `AI ISP V6.3 项目开发指导与学习文件.md`：已有开发流程与工程约束参考。
3. `docs/V6.3 CPU全阶段验证报告.md`：仅作为历史工程链路证据，不作为 V7.0 固定拓扑画质或量产证据。
4. `docs/V6.3开发过程记录.md`：用于追溯既有实现边界和 V7.0 变更来源。

## 23. 本地工程验证快照

2026-08-12 已完成 V7.0 CPU 工程闭环：Teacher、Dense Student、KD/Temporal、固定拓扑剪枝恢复、P1、Q0/Q1、Q2/Q3、静态 ONNX、Q0/LSQ/FiLM/Lite-SCA 审计与 Manifest 均成功生成；Q0 FP 等价精确相等，FiLM 四个 Stage/Camera 桶通过；Python 回归测试为 `67 passed`（已删除 4 个仅验证旧候选的测试）。

该快照使用 SIDD smoke 配置，只证明代码路径、状态机、数值审计和制品闭锁可运行。真实 RYYB、商用 ATC、唯一 OM 与 Kirin 9000 真机证据仍缺失，因此状态继续保持：

```text
dynamic_affine_target_pending=true
target_validated=false
release_ready=false
```
