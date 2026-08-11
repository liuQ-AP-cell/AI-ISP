# AI ISP 暗光拍照预览 RAW 降噪详细开发设计 V6.3

> 文档状态：V6.3 Final 量产开发方案，架构冻结、候选重新选优（2026-08-11）
>
> 目标平台：Huawei Mate40 Pro / Kirin 9000 Da Vinci NPU
>
> 目标模式：Dark Scene Photo Preview，30fps 预览
>
> 模型方向：Conditional MobileNAFNet-W16 + Lite-SCA + Mixed Precision LSQ+ QAT
>
> 历史工程基线：[GitHub `v6.1` 分支](https://github.com/liuQ-AP-cell/AI-ISP/tree/v6.1)
> 说明：本文中的参数量、MAC 和时延若未明确标注为“实测”，均为设计目标或解析估算，不代表麒麟 9000 已验证结论。

```text
v6_3_architecture_frozen=true
development_selected=false
engineering_front_runner_id=P36H-16
selection_evidence=cpu_smoke_only
real_ryyb_selection_pending=true
precision_policy=fixed_v6_3_mixed_lsqplus
dynamic_affine_target_pending=true
target_validated=false
release_ready=false
```

## 0. 执行摘要

V6.3 在 V6.1 已完成的数据准入、RYYB Pack/Unpack、ConditionSchemaV2、时序损失、16 通道结构化剪枝、LSQ+ 混合精度 QAT、静态 ONNX、DMA-BUF Runtime 契约和失败闭锁基础上，冻结新的量产候选架构：

- Dense Student 使用 `[16,32,64,128]` 四级通道、Encoder `[2,2,4]`、Middle `4`、Decoder `[2,2,2]`；
- Encoder Stage3 和 Middle 的每个 MobileNAFBlock 增加 Lite-SCA，Stage1、Stage2 和 Decoder 不增加；
- 删除 LayerNorm，保留 Static SimpleGate、Depthwise Conv、双残差和 Nearest Resize + Conv；
- Condition MLP/Head、Stage2 FiLM 和公共边界使用 FP16，Backbone、Lite-SCA、Stage3/Middle Dynamic Affine 使用 INT8；
- 继续采用 RAW Noise Residual Prediction，模型外执行 `RAW_out=clamp(RAW_in-noise_pred,0,1)`；
- 固定 `1×4×768×1024`、Full Tensor Single Pass，不使用 Dynamic Shape、Tile 或 Stitch；
- Main/Tele RYYB 继续共用一个条件式模型，RGGB Ultrawide 走传统 ISP NR。

V6.1 选中的 `P36-16=[16,32,48,96]` 来自 `Middle=2` 且没有 Lite-SCA 的旧拓扑。V6.3 改变了参数分布、MAC、Activation、量化敏感度和可能的 NPU 算子落点，因此 V6.1 的候选排序只能作为历史工程证据，不能直接继承为 V6.3 发布结论。V6.3 CPU 冒烟已对新拓扑重新执行候选恢复、P1、Q0/Q1、Q2/Q3、静态 ONNX 与制品闭锁，SIDD `smoke_only` 条件下工程排序首位为 `P36H-16`。该结果只证明工程链和候选相对排序可运行，`development_selected` 仍为 false，真实 RYYB 重新选优是量产前置条件。

当前没有真实 Main/Tele RYYB 完整训练结果、商用 ATC/DDK 和麒麟 9000 真机证据。本文不宣称 OM 可用、Dynamic Affine 或 Lite-SCA 已融合、100% NPU、AI P95≤8ms、30fps、功耗或热稳定性已经通过。

### 0.1 V6.1 到 V6.3 的冻结变化

|项目|V6.1 工程基线|V6.3 冻结处理|
|---|---|---|
|Dense Middle Block|2|4|
|Feature Calibration|无 Lite-SCA|Encoder Stage3 与 Middle 每个 Block 加 Lite-SCA|
|Dense 参数量|660,836 实现值|947,300 解析估算与代码审计值一致|
|剪枝结论|P36-16 开发模拟获胜|旧结论仅作历史对照，V6.3 重新选优|
|RAW Pipeline|BLC/LSC 后准入|明确 BLC→BPC→LSC，元数据增加 `bpc_applied=true`|
|量化|FP16+INT8 LSQ+|延续并增加 Lite-SCA INT8 审计、FP16 Residual Add|
|状态|`development_selected=true`|V6.3 CPU smoke 工程排序首位为 `P36H-16`；`development_selected=false`，真实 RYYB 选优与目标端验证仍 Pending|

### 0.2 不变的工程原则

- 物理 CFA 相位与模型语义通道分离，禁止按 Camera 名猜 RYYB 相位；
- Formatter 禁止二次减 Black Level；
- 模型公共 Condition 保持 FP32，图内只允许一次 FP32→FP16 Cast；
- 量产路径禁止逐像素 CPU 后处理、额外 CPU memcpy 和 CPU/GPU AI 回退；
- 无目标 DDK 时不生成伪 OM，不以 CPU ONNX Runtime 延迟冒充 NPU 性能；
- 画质、时延、内存、功耗和热稳定性只以目标数据与目标设备的可复现结果为准。

## 1. 项目目标与范围

### 1.1 产品目标

面向 Huawei Mate40 Pro / Kirin 9000 的 Dark Photo Preview，建设一套可由 Camera HAL、AI Runtime 和后级 ISP 集成的 RAW 域 AI 降噪节点：

|项目|V6.3 目标|
|---|---|
|SoC|Kirin 9000 Da Vinci NPU|
|Camera|RYYB Main + RYYB Tele，共享一个模型|
|输入域|Linear Post-BLC/BPC/LSC、Pre-Digital-Gain RAW|
|模型输入|`packed_raw FP16[1,4,768,1024]` + `condition FP32[1,24]`|
|模型输出|`noise_pred FP16[1,4,768,1024]`|
|模型|Conditional MobileNAFNet-W16 V6.3|
|Dense 参数量|约 947,300，硬目标 `≤1M`|
|发布精度|Mixed Precision FP16 + W8A8 INT8 LSQ+|
|部署|Static ONNX opset 19 → ATC → 单一 OM|
|推理|Full Tensor Single Pass|
|AI 节点目标|P50≤6ms、P95≤8ms、P99≤9ms、10ms 硬超时|
|整链目标|Dark Photo Preview 稳定 30fps，单帧 `<33ms`|
|数据目标|10,000 组真实 RYYB，Main/Tele 各 5,000 组|

参数量、ROM `<2MB`、AI `6～9ms`、功耗和 30fps 均为量产目标。只有目标工具链编译后的唯一 OM 在真机上完成 profiling，才能将这些项目记录为“已通过”。

### 1.2 负责范围

- Main/Tele RYYB Linear RAW 的单帧 Noise Residual Prediction；
- 暗部随机噪声、读噪、行列噪声、RYYB 通道相关噪声、色噪和纹理保真；
- 多 Sensor Condition、FiLM 和单模型共享；
- Teacher、Dense Student、KD、时序稳定训练、结构化剪枝、恢复和 QAT；
- Static ONNX、OM 编译、图审计、Manifest、Hash 与回滚制品；
- Camera HAL/AI Runtime 的 DMA-BUF、Fence、Cache、一致性和失败闭锁契约；
- Main/Tele 独立画质、时序、时延、内存、功耗和热稳态验收。

### 1.3 不负责范围

- RGGB Ultrawide；该 Camera 使用传统 ISP NR，不进入 V6.3 模型；
- Demosaic、AWB、CCM、Tone Mapping、Sharpen、JPEG/Display 等后级 ISP 的产品实现；
- HDR 多帧融合、光流或时序状态在 Runtime 内的实时推理；
- 4K30 视频录制降噪；本项目的 30fps 指 Dark Photo Preview 支路；
- 在缺少真实目标数据、商用 DDK 和真机证据时宣称量产完成。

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
Conditional MobileNAFNet-W16 V6.3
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

AI 节点接收的 Packed Tensor 对应上游 `2048×1536` 物理 RYYB 4:3 支路。Pack 后空间尺寸减半，形成 `1024×768`；NCHW 表达为 `[1,4,768,1024]`。

### 2.2 RAW Domain

V6.3 输入域冻结为：

```text
LINEAR_POST_BLC_BPC_LSC_PRE_DGAIN
```

V6.3 `main` 只接受上述新状态，旧 `LINEAR_POST_BLC_LSC_PRE_DGAIN` 枚举仅保存在 `v6.1` 分支。Manifest 必须同时携带并校验：

```json
{
  "blc_applied": true,
  "bpc_applied": true,
  "lsc_applied": true,
  "formatter_subtract_black_level": false,
  "digital_gain_position": "after_ai_unpack"
}
```

RAW Domain Profile 已升级到 V6.3，并将 BPC 状态纳入其 Hash。若上游 BPC 未执行、状态未知或 Profile 不匹配，AI 节点必须 Bypass；不得在 Formatter 内临时执行另一套 BPC。

归一化唯一公式为：

$$
x=\operatorname{clip}\left(\frac{raw_{post\_lsc}}{white-black},0,1\right)
$$

其中 `raw_post_lsc` 已完成 BLC/BPC/LSC。Formatter 不得再次减去 Black Level。`digital_gain` 只作为 Condition 描述 AI 输出后计划施加的增益，不表示该增益已作用于输入 Tensor。

### 2.3 RYYB 物理相位与语义通道

V6.3 文档中的 `[R,Y1,Y2,B]` 在公共工程接口中继续使用 V6.1 已冻结的 `[R,Yr,Yb,B]`：

- `Yr`：Sensor Profile 中与 R 所在行/列关系对应的第一类 Y 像素；
- `Yb`：Sensor Profile 中与 B 所在行/列关系对应的第二类 Y 像素；
- `Y1/Y2` 只是概念名称，不能代替物理相位注册，也不能在增强后任意交换。

支持四种 2×2 物理相位：`ryyb`、`byyr`、`yryb`、`ybyr`。Main 和 Tele 可以使用不同相位，但模型输入语义必须相同。Pack 与 Unpack 必须由同一个 Sensor Profile 和 Unpack Profile 驱动，满足：

```text
2D RAW → Semantic Pack → Semantic Unpack → 2D RAW
```

位精确可逆。禁止固定输出 `ryyb`，禁止按 `main/tele` 名称推断相位。

所有 Crop 的 `x/y/width/height` 必须为非负偶数；90°/270° Rotation 会改变 CFA 语义，训练和量产均禁止。

### 2.4 Static Shape 决策

V6.3 只允许：

```text
packed_raw: [1,4,768,1024]
condition:  [1,24]
```

Static Shape 用于在 ATC 编译阶段确定 UB/L2 Buffer、Tensor Lifetime、Workspace 和算子融合，避免 Runtime 动态分配、动态 Slice 与形状分支。V6.3 不提供 Dynamic Shape、多 Profile OM、Tile 或 Stitch 发布分支。

## 3. 公共 Tensor 与 Condition 接口

### 3.1 模型 I/O

|名称|DType|Shape|语义|
|---|---|---|---|
|`packed_raw`|FP16|`[1,4,768,1024]`|归一化 `[R,Yr,Yb,B]`|
|`condition`|FP32|`[1,24]`|ConditionSchemaV2|
|`noise_pred`|FP16|`[1,4,768,1024]`|与输入同格点的 RAW Noise Residual|

Condition 在公共接口保持 FP32，Condition Encoder 入口执行唯一一次显式 FP32→FP16 Cast。禁止在每个 FiLM Head 或 Apply 节点重复 Cast。

### 3.2 ConditionSchemaV2

24 维 Condition 保持 V6.1 的字段顺序和编码，不在 V6.3 中重排：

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

量产只允许 Main 和 Tele 的合法 Camera/Sensor/Lens 组合。`metadata_valid=false`、字段越界、Profile Hash 不匹配或 One-hot 非法时必须 Bypass。

`enhancement_strength` 只在模型图内缩放一次 `noise_pred`。`strength=0` 时模型路径必须满足可解释的恒等输出，Runtime 不得二次缩放。

### 3.3 Residual 输出

模型不直接预测 Clean RAW，只输出：

$$
noise_{pred}=f_\theta(x,c)
$$

后处理执行：

$$
raw_{out}=\operatorname{clip}(x-noise_{pred},0,1)
$$

Noise Residual Prediction 可减小模型输出动态范围，降低对颜色和低频亮度的破坏，并为 INT8 主干提供更稳定的学习目标。OM 只输出 `noise_pred`；Subtract/Clamp 和 Semantic Unpack 位于 OM 外的 NPU/ISP Vector 后处理接口。

## 4. DMA-BUF 与 Runtime 契约

公共共享接口使用 DMA-BUF，不强制 ION，也不默认要求物理连续。允许 IOMMU/scatter-gather；仅当平台驱动明确要求时才使用 CMA Heap。

冻结规则：

- Stream 初始化阶段导入 FD 一次并池化复用；同一 Buffer Index 不得逐帧更换 FD 或尺寸；
- 每帧只传 Buffer Index、FD、Offset、Stride、Valid Region 和 Producer Fence；
- 每帧额外 CPU `memcpy=0 Byte`、`map/unmap=0`；
- Producer/Consumer Fence 单调递增，按顺序等待并支持硬超时回收；
- 明确 Producer Cache Clean、Consumer Cache Invalidate 和 Buffer 生命周期；
- 输入准备目标 `1.0ms`、输出后处理目标 `0.7ms`；首次导入后 Fence/Cache 同步 `≤0.2ms` 仅为优化目标；
- 生产路径禁止逐像素 CPU Subtract、Clamp、Pack 或 Unpack；
- NPU 不可用、Fence 超时、Manifest/Hash 不匹配或输出异常时，立即 Bypass 到传统 ISP NR，不使用 CPU/GPU AI 冒充回退。

Runtime 状态机保持：

```text
IDLE → NPU_IN_FLIGHT → CONSUMER_READY → IDLE
```

必须覆盖 Busy、Fence 乱序、FD 替换、额外拷贝、Cache 错误和超时恢复测试。

## 5. Conditional MobileNAFNet-W16 V6.3

### 5.1 Dense 冻结配置

```yaml
model: Conditional MobileNAFNet-W16-V6.3
image_channels: 4
base_width: 16
encoder_blocks: [2, 2, 4]
middle_blocks: 4
decoder_blocks: [2, 2, 2]
feature_channels: [16, 32, 64, 128]
condition_dim: 24
film_injection: [encoder_stage_2, encoder_stage_3, middle]
lite_sca: [encoder_stage_3, middle]
upsample: nearest_resize_plus_conv
output_semantics: noise_pred
```

### 5.2 网络拓扑

```text
packed_raw [1,4,768,1024]
        │
Intro Conv, 4→16, FP16
        │
Encoder Stage1: C16, 2×MobileNAFBlock
        │
Stride-2 Conv
        │
FiLM Stage2 Apply, FP16
Encoder Stage2: C32, 2×MobileNAFBlock
        │
Stride-2 Conv
        │
FiLM Stage3 Apply, INT8 Dynamic Affine
Encoder Stage3: C64, 4×MobileNAFBlock + Lite-SCA
        │
Stride-2 Conv
        │
FiLM Middle Apply, INT8 Dynamic Affine
Middle: C128, 4×MobileNAFBlock + Lite-SCA
        │
Nearest Resize + Conv + Skip, C64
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

|Stage|Dense Channel|Packed Resolution|FiLM|Lite-SCA|
|---|---:|---:|---|---|
|Input|4|`768×1024`|—|—|
|Stage1|16|`768×1024`|无|无|
|Stage2|32|`384×512`|FP16|无|
|Stage3|64|`192×256`|INT8|每 Block 一个|
|Middle|128|`96×128`|INT8|每 Block 一个|

全部结构通道按 16 对齐，适配 Da Vinci Cube 的 16×16 计算。禁止生成 8 对齐但非 16 对齐的发布通道，避免隐式 Padding 和无效 MAC。

### 5.4 参数量说明

V6.1 Dense Student（Middle=2、无 Lite-SCA）实现参数量为 660,836。按 V6.3 定义解析增加：

- 两个 C128 Middle Block：203,776 参数；
- 四个 C64 Lite-SCA 与四个 C128 Lite-SCA：82,688 参数。

得到 Dense V6.3 解析估算：

$$
660836+203776+82688=947300
$$

该结果满足 `≤1M` 目标，但仍必须由 V6.3 实际模型、冻结拓扑和导出 ONNX 重新统计。解析值不得直接写入发布 Manifest 的实测字段。

## 6. MobileNAFBlock 与 Lite-SCA

### 6.1 MobileNAFBlock V6.3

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

V6.3 保留 NAFNet 的 SimpleGate、Depthwise Conv、Residual Scaling 和 FFN 思路，删除 LayerNorm2D。LayerNorm 的动态统计、Reduce/Div/Sqrt 链路和量化敏感性不适合本项目的静态 INT8 NPU 路径。

SimpleGate 的切点必须在构造期冻结为常量，禁止导出动态 Slice、动态 Split 或依赖运行时 Shape 的门控图。

### 6.2 Lite-SCA

每个指定 Block 的 Lite-SCA 定义为：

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

HardSigmoid 使用可导出的分段线性语义：

$$
hsigmoid(x)=\frac{\operatorname{clip}(x+3,0,6)}{6}
$$

位置冻结如下：

- Encoder Stage3 的 4 个 MobileNAFBlock：启用；
- Middle 的 4 个 MobileNAFBlock：启用；
- Encoder Stage1、Stage2：禁用；
- 所有 Decoder Block：禁用。

该布局在低分辨率层恢复部分通道校准能力，同时避免在 `768×1024` 和 `384×512` 高分辨率层引入额外全图 Channel Scale、Q/DQ 和 DDR 开销。

### 6.3 Upsample

Decoder 统一使用：

```text
Nearest Resize ×2 → 3×3 Conv
```

不使用 PixelShuffle/DepthToSpace，避免 CFA 语义混淆、额外 Reshape 和目标端不确定算子落点。Resize Scale 固定为 2，不允许动态尺寸输入。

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

FiLM Head 输出：

|注入位置|Dense Feature C|Head 输出 `γ+β`|
|---|---:|---:|
|Stage2|32|64|
|Stage3|64|128|
|Middle|128|256|

剪枝后 FiLM Head 必须与目标通道同步重建；Condition 的 24 个物理语义维度不得删除或重排。

### 7.2 FiLM 公式

$$
F'=F\left(1+0.1\operatorname{HardTanh}(\gamma)\right)
+0.1\operatorname{HardTanh}(\beta)
$$

其中：

$$
\operatorname{HardTanh}(x)=\operatorname{clip}(x,-1,1)
$$

Head 权重和 Bias 采用零初始化，使初始调制接近恒等映射。

### 7.3 精度映射

|模块|冻结精度|
|---|---|
|Condition 公共输入|FP32|
|Condition MLP/FiLM Head|FP16|
|Stage2 FiLM Apply|FP16|
|Stage3 FiLM Apply|INT8 Dynamic Affine|
|Middle FiLM Apply|INT8 Dynamic Affine|

Stage3/Middle 必须验证 Feature、Gamma、Beta、Bias 累加和统一 Requant 的整数语义。若 ATC 图出现 `DQ→FP16 Mul/Add→Q`，则不满足 V6.3 发布要求。

## 8. 数据、增强与 RYYB 噪声模型

### 8.1 数据目标

V6.3 目标为 10,000 组真实 RYYB 数据：

|Camera|目标组数|独立训练场景下限|验证下限|Blind Test 下限|
|---|---:|---:|---:|---:|
|Main|5,000|3,000|300|500|
|Tele|5,000|3,000|300|500|

一组数据应包含可追踪的 Noisy RAW、Clean Reference 或可生成 Clean Reference 的对齐 Burst、Sensor/Camera/Lens Profile、曝光/增益/温度、BLC/BPC/LSC 状态与 Hash。Train、Validation 和 Blind Test 必须按 Scene 隔离，不得发生同一 Burst、同一场景或相邻帧泄漏。

Q0 至少使用 4,096 帧，Main/Tele 各 2,048 帧，可从训练/专用校准池抽取，但不得使用 Blind Test。SIDD 仅用于 Shape、梯度、剪枝、QAT、导出和状态机冒烟，不作为 RYYB 画质或量产选优证据。

### 8.2 Online Dynamic Crop

- Patch 训练使用 Packed RAW `256×256` Online Crop；
- Patch Batch 固定为 `4 Main + 4 Tele`，防止共享模型向单 Camera 偏置；
- 全尺寸适配、Q0 校准、导出和发布验证使用 Batch=1；
- 允许偶数起点的 Crop、水平/垂直翻转和 180° Rotation；
- 禁止 90°/270° Rotation；
- 不使用离线复制扩增，不把扩增样本计入真实数据规模。

### 8.3 RYYB 相关噪声

不使用单一独立 Poisson-Gaussian 近似。冻结相关噪声模型：

$$
\Sigma(x,c)=A(c)\operatorname{diag}\left(a(c)\odot\max(x,0)\right)A(c)^T
+\Sigma_{read}(c)
$$

其中：

- `c` 包含 Sensor、ISO、Analog/Digital Gain、Exposure 和 Temperature；
- `a(c)` 为四通道 Shot Noise 系数；
- `A(c)` 描述 R-Y、Y-B 和两个 Y 通道之间的 Crosstalk/相关性；
- `Σ_read(c)` 为信号无关的 Read Noise 协方差。

实现必须检查系数非负、协方差对称和半正定，并分别采样 Shot/Read 相关项。不同 Camera、ISO 和温度桶不得共用未经标定的协方差。

## 9. Loss 与 Preview 时序稳定性

### 9.1 Student 总损失

V6.3 延续 V6.1 已验证的损失定义：

$$
L=L_{RAW}+0.5L_{Tone}+0.1L_{Gradient}+0.1L_{FeatureKD}
+0.05L_{AttentionKD}+0.05L_{Temporal}+0.01L_{Gate}
$$

- `L_RAW`：Linear Packed RAW 重建损失；
- `L_Tone`：经版本化 RYYB Reference ISP 后的 RGB/Luma 损失；
- `L_Gradient`：边缘和暗部纹理梯度保持；
- `L_FeatureKD`：Stage3/Middle Teacher-Student 特征蒸馏；
- `L_AttentionKD`：Stage3/Middle 通道绝对值均值空间图蒸馏；
- `L_Temporal`：同一 Clean 下不同噪声或对齐连续帧的输出一致性；
- `L_Gate`：SimpleGate 两分支量化 Scale 约束。

### 9.2 Pseudo Temporal Loss

网络输出是 Noise Residual。不同噪声 realization 的正确 residual 本来就不同，因此禁止直接约束 `noise_pred_1≈noise_pred_2`。V6.3 使用降噪结果一致性：

$$
z_i=\operatorname{clip}(x+n_i,0,1)
$$

$$
r_i=f_\theta(z_i,c),\qquad
y_i=\operatorname{clip}(z_i-r_i,0,1)
$$

$$
L_{temp}=\frac{\left\|M\odot(y_1-y_2)\right\|_1}{\sum M}
$$

$$
M=M_{valid}M_{motion}M_{sat}
$$

$$
M_{sat}=\mathbf{1}_{x<0.98}\mathbf{1}_{z_1<0.98}\mathbf{1}_{z_2<0.98}
$$

`λ_temp` 默认 0.05，只允许在 0.02～0.05 范围搜索。真实连续帧训练或验证必须先做运动对齐，并使用 Forward/Backward Flow 一致性生成遮挡 Mask。推理模型仍为单帧无状态，不增加 Runtime 帧缓存。

## 10. 分阶段训练与选优流程

### 10.1 冻结顺序

|阶段|模型/精度|主要目标|退出条件|
|---|---|---|---|
|T0|Conditional NAFNet-W32 Teacher FP32|学习 RAW Restoration|Main/Tele 分桶画质达标|
|S0|Dense W16 V6.3 FP32|独立监督收敛|无 KD 也具备稳定基线|
|S1|Dense W16 KD/Temporal|Feature、Attention 和时序蒸馏|单帧画质和 Flicker 门槛通过|
|P0|三个 16 对齐候选|真实结构化剪枝与恢复|前向、反向、重载、拓扑验证通过|
|P1|各候选 FP16 全尺寸|适配 `768×1024` 分布|全尺寸画质和显存策略通过|
|Q0|各候选 Observer|Main/Tele 平衡校准|不少于 4,096 帧，范围有效|
|Q1|各候选 LSQ+ 探针|短程 FakeQuant 画质和饱和率|硬门槛通过后选唯一候选|
|Q2|唯一候选 Mixed QAT|量化恢复|50k～80k Step 或收敛|
|Q3|唯一候选 Full-Resolution QAT|最终全尺寸适配|10k Step、量化参数冻结|
|E0|冻结导出|ONNX/OM/Manifest|全部图审计和真机门禁通过|

Teacher、Student、KD、剪枝候选和 QAT 必须使用相同的数据分割、RAW Domain、Sensor Profile 和 Reference ISP 版本，禁止通过数据或评测口径差异帮助某个候选胜出。

### 10.2 显存与 Batch

- Patch 阶段逻辑 Batch=8，固定 Main/Tele 各 4；显存不足时使用梯度累积保持逻辑比例；
- Full Resolution 阶段 Batch=1，可启用 Activation Checkpointing；
- Q0 为 Batch=1，Observer 只透传并收集统计；
- Full-Resolution Q3 必须保持 FakeQuant/量化边界与发布图一致，不得回退为纯 FP16 Fine Tune；
- 最终 Q3 后重新执行饱和率、Q/DQ、静态 Shape 和全尺寸数值验证。

## 11. 16 通道结构化剪枝与重新选优

### 11.1 候选定位

Dense V6.3 与三个重点候选的解析估算如下。MAC 口径为发布 Shape 下 Conv、Depthwise Conv 和 Linear 的乘加次数；Add、Mul、Resize、GAP、Clip、Q/DQ 和 Cast 不计入 MAC，但必须进入节点数、Activation、Workspace 与 DDR 报告。

|角色|Feature Width|参数量估算|参数下降|MAC估算|MAC下降|
|---|---|---:|---:|---:|---:|
|Dense V6.3|`[16,32,64,128]`|947,300|0|38.05G|0|
|Middle 温和对照|`[16,32,64,112]`|815,348|约 13.9%|36.34G|约 4.5%|
|V6.3 目标带候选|`[16,32,48,128]`|822,628|约 13.2%|32.53G|约 14.5%|
|历史 P36 激进对照|`[16,32,48,96]`|582,276|约 38.5%|29.54G|约 22.4%|

以上数值由 V6.3 冻结结构解析得到，只用于开发规划。Lite-SCA、剪枝依赖传播和实际导出实现完成后，必须用同一统计工具重新生成；若实现值不同，以实际发布拓扑报告为准。

10%～15% 是 V6.3 的优先资源收益带，不是允许伪造的候选名称。`[16,32,48,96]` 不得继续标注为“10%～15% 剪枝”；它是用于验证更激进压缩是否仍保持画质的历史对照。

### 11.2 剪枝规则

- 使用真实 Dependency Graph 改变 Conv、DWConv、Skip、FiLM Head、Lite-SCA 和 Decoder 的 Tensor Shape；
- 所有发布通道保持 16 的倍数；
- 不主动剪 Intro、Ending、Stage1、Condition Encoder、Condition 物理语义和公共 I/O；
- Lite-SCA 的 C×C Conv 必须随所属 Stage 通道同步裁剪；
- Static SimpleGate 两分支、Depthwise groups、Residual Scale 和量化器通道必须同步；
- 每个候选必须通过前向、反向、保存/加载、拓扑重建和静态 ONNX 导出；
- 非结构化稀疏不计入端侧剪枝成果。

### 11.3 唯一候选选择

三个候选分别完成恢复、P1、Q0 和 Q1 后，先过硬门槛，再按以下顺序选择：

1. Main/Tele 最差分桶 RAW、Tone 和主观画质；
2. 相对 Dense 的画质等价：RAW PSNR 回归不超过 0.03dB、SSIM 回归不超过 0.0005、ΔE00 增量不超过 0.1；
3. 高 ISO、温度、暗部纹理和时序 Flicker 无异常桶；
4. 实际发布 Shape MAC、Activation、Workspace 和 DDR；
5. Cast、Q/DQ、Lite-SCA 和 Dynamic Affine 的目标算子落点风险；
6. ORT P95 仅作开发代理，不作为 NPU 时延证据；
7. 参数量、ONNX 体积和制品复杂度。

选择完成后只允许唯一候选继续 Q2/Q3。未选候选仅保留不可执行指标摘要、Hash 和淘汰原因，不保留可执行权重、ONNX 或 OM。当前 CPU smoke 已设置：

```text
development_selected=false
engineering_front_runner_id=P36H-16
selection_evidence=cpu_smoke_only
real_ryyb_selection_pending=true
```

在真实 RYYB 开发候选尚未定点、目标端验证也未完成时保持：

```text
dynamic_affine_target_pending=true
target_validated=false
release_ready=false
```

## 12. Mixed Precision LSQ+ QAT

### 12.1 精度骨架

|模块|发布精度|
|---|---|
|`packed_raw` 公共输入|FP16|
|Intro Conv|FP16|
|Backbone Pointwise/DWConv|INT8|
|Static SimpleGate|INT8 输入，INT32 Multiply，INT8 Requant 输出|
|Lite-SCA|INT8 区域|
|Condition MLP/FiLM Head|FP16|
|Stage2 FiLM Apply|FP16|
|Stage3/Middle FiLM Apply|INT8 Dynamic Affine|
|MobileNAFBlock Residual Add|FP16|
|Ending Conv|FP16|
|`noise_pred` 公共输出|FP16|

权重固定为 Signed Symmetric Per-output-channel W8，激活固定为 Signed Per-tensor A8，并使用 LSQ+ 学习 Scale/Offset。不存在普通 LSQ、全 INT8、全 FP16 或多套发布精度分支。

### 12.2 Q0/Q1/Q2/Q3

- Q0 Observer 在 FP32/FP16 图上透传并收集统计，不执行临时 FakeQuant；
- 校准采用跨帧确定性 Reservoir，最多 64 个观察块，避免只覆盖最前面的 Camera/ISO；
- Main/Tele 等量，校准帧不少于 4,096；
- 初始范围保留 10% 对称余量；
- Q1 后只对失败层每次扩张 5%，每次重新验证；
- 任一层最终 `saturation_rate>=0.001` 直接失败；
- LSQ+ Offset 学习率按当前量化 Scale 缩放，避免窄范围层网格漂移；
- Q2 只训练唯一获胜候选；Q3 使用发布全尺寸完成最终量化适配。

### 12.3 SimpleGate 整数语义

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

两分支必须有可审计的 Branch Scale 和共同 Gate Output Scale。禁止直接执行 INT8 饱和乘法，禁止让两个分支使用未配对的量化网格。

### 12.4 Lite-SCA 量化语义

Lite-SCA 在 INT8 区域内执行：

- GAP 使用足够宽的累加器并 Requant 到后续激活网格；
- C×C 1×1 Conv 使用 W8A8；
- HardSigmoid 使用常量 Clip/Scale 的分段线性图；
- Feature×Channel Scale 使用 INT32 中间结果和统一 Requant；
- 输出重新进入所属 Block 的 INT8 Spatial Project 路径。

必须单独报告 GAP/ReduceMean、HardSigmoid、Mul 的算子落点、Cast 数量、DDR 访问和融合结果。出现 CPU/GPU 回退或未经批准的 FP16 岛时直接 No-Go。

### 12.5 Dynamic Affine

Stage3/Middle 必须显式定义 Feature/Gamma/Beta 的 Scale 和 Zero-point、INT8 Feature×Gamma、INT32 Bias 累加和统一 Requant。Q/DQ Reference 图应包含 Feature/Gamma/Beta 的显式 Q/DQ。

标准 Q/DQ 不能保证 ATC 自动融合，因此在目标图验证前始终保持 `dynamic_affine_target_pending=true`。

## 13. ONNX、ATC 与 OM

### 13.1 唯一静态 ONNX

V6.3 只导出一个 opset 19 ONNX：

```text
packed_raw: FP16 [1,4,768,1024]
condition:  FP32 [1,24]
noise_pred: FP16 [1,4,768,1024]
```

公共图要求：

- Condition 直接 Cast 数量恰好为 1；
- 公共输出明确为 FP16，不因 FakeQuant 或算子提升漂移为 FP32；
- 禁止动态 Shape、动态 Gate/Slice、LayerNorm、PixelShuffle 和非白名单算子；
- Nearest Resize 的 Scale 为编译期常量；
- Lite-SCA 的 GAP、Conv、HardSigmoid、Mul 均为静态 Shape；
- FP32 Q/DQ Reference 可用 ONNX Runtime 检查数值一致性；CPU ORT 延迟不作为部署性能证据。

### 13.2 ATC 审计

商用目标 ATC/DDK 可用后必须检查：

1. Conv、Depthwise Conv 和相邻量化节点的融合；
2. Static SimpleGate 是否保持 INT8×INT8→INT32→Requant；
3. Lite-SCA GAP/Conv/HardSigmoid/Mul 的 NPU 落点和 DDR 访问；
4. Stage3/Middle Dynamic Affine 是否无 `DQ→FP16 Mul/Add→Q`；
5. Stage2 FP16、Residual Add FP16 和 INT8 主干之间的 Cast 数量；
6. Nearest Resize + Conv 是否无 CPU/GPU 回退；
7. 峰值内存、Workspace、频率档、P50/P95/P99 和超时；
8. 整图 NPU 覆盖率是否为 100%。

### 13.3 OM 原则

仅对重新选优后的唯一 V6.3 候选生成：

```text
dark_preview_ryyb_4x3_v6_3_int8_fp16.om
```

无目标 DDK 时导出流程必须返回失败闭锁报告，禁止生成占位或伪 OM。若唯一候选在目标端失败，应重新进入 V6.3 候选开发流程，不得静默启用已淘汰模型或切换到未评审量化策略。

## 14. 性能预算与 Runtime 集成

### 14.1 AI 节点硬门槛

|指标|量产门槛|状态|
|---|---:|---|
|P50|≤6ms|待真机|
|P95|≤8ms|待真机|
|P99|≤9ms|待真机|
|硬超时|10ms|待真机|
|NPU 覆盖率|100%|待 ATC/真机|
|CPU/GPU AI 回退|0|待真机|

### 14.2 整链规划预算

|节点|规划预算|
|---|---:|
|RAW 准备、BLC/BPC/LSC、Pack/Queue|5～8ms|
|AI NPU|6～9ms|
|Subtract/Clamp/Unpack 与后级 ISP|10～15ms|
|总计|`<33ms`|

该表用于系统集成分配，不替代 AI 节点 6/8/9/10ms 的独立门槛。整链必须在真实 Preview 调度、Camera 切换、Fence、Cache 和热稳态条件下验证 30fps。

### 14.3 暗光触发与回退

暗光触发使用带 Enter/Exit 滞回和连续帧计数的状态机，Condition 第 23 维用于平滑 Ramp。触发阈值由版本化 Runtime Profile 管理，不固化在模型权重中。

以下情况必须 Bypass：

- Camera/Sensor/Lens 或 RAW Domain/Profile 不合法；
- Condition 无效；
- NPU、OM、Buffer、Fence 或 Cache 异常；
- 单帧达到 10ms 硬超时；
- 连续异常达到 Runtime Profile 的熔断门槛；
- 温度、功耗或内存进入平台保护状态。

回退只允许传统 ISP NR，不允许 CPU/GPU 执行同一 AI 模型。

## 15. 测试与验收矩阵

### 15.1 接口和 RAW 正确性

- 四种 RYYB 相位 Pack/Unpack 位精确；
- Main/Tele 使用不同相位时仍形成相同 `[R,Yr,Yb,B]` 语义；
- Odd Crop、非法相位、非法 Condition、BLC/BPC/LSC 状态或 Hash 不匹配被拒绝；
- Formatter 不二次减 Black Level，Digital Gain 位于 AI Unpack 后；
- Static I/O Shape/DType、Strength=0 恒等路径和 Residual 符号正确；
- DMA-BUF FD 池化、Stride、Offset、Fence、Cache、生命周期、超时恢复和 0 Byte CPU memcpy 通过。

### 15.2 模型结构

- Encoder `[2,2,4]`、Middle `4`、Decoder `[2,2,2]`；
- Lite-SCA 恰好位于 Encoder Stage3 四个 Block 和 Middle 四个 Block；
- Stage1、Stage2、Decoder 无 Lite-SCA；
- 图中不存在 LayerNorm、PixelShuffle 和动态 SimpleGate；
- 所有结构通道按 16 对齐；
- Dense 参数量接近解析值并 `≤1M`；
- 剪枝后 FiLM、Lite-SCA、DWConv、Skip 和量化器 Shape 一致。

### 15.3 量化和导出

- Condition 公共 FP32，直接 Cast 数量为 1；
- Intro/Ending/Stage2 FiLM/Residual Add 为 FP16；
- Backbone、SimpleGate、Lite-SCA、Stage3/Middle FiLM 满足冻结 INT8 语义；
- SimpleGate 使用 INT32 Multiply，Lite-SCA Scale 使用宽累加后 Requant；
- 每层饱和率 `<0.1%`；
- Q/DQ Reference 与 FP32/FP16 Reference 数值一致；
- ONNX opset 19、固定 Shape、公共输出 FP16、无动态或非白名单算子；
- ATC 图无 Dynamic Affine FP16 回退、Lite-SCA CPU/GPU 回退或隐藏 Cast 风暴。

### 15.4 画质和时序

- Main/Tele 分别统计 RAW PSNR、SSIM、Tone-domain PSNR/SSIM、ΔE00 和暗部纹理；
- 独立报告 ISO、Analog/Digital Gain、Exposure、Temperature、亮度和场景类型桶；
- 检查 R-Y、Y-B、Yr-Yb 色噪和 Crosstalk；
- Blind Test 与主观评测覆盖平坦暗区、肤色、文字、细纹理、高亮饱和和运动场景；
- Pseudo Temporal 和真实连续帧分别报告 Flicker、纹理损失、拖影和遮挡边界；
- 时序收益不得突破单帧画质硬门槛。

### 15.5 真机量产验收

- 商用 ATC 生成唯一 OM，NPU 覆盖 100%；
- AI P50≤6ms、P95≤8ms、P99≤9ms、10ms 硬超时；
- Dark Photo Preview 整链稳定 30fps；
- 每帧额外 CPU memcpy 为 0 Byte；
- 峰值内存、Workspace、功耗和频率档达标；
- 10,000 帧稳定性、10/30 分钟热稳态通过；
- Main/Tele 切换、App 前后台、休眠恢复、超时熔断和传统 ISP 回滚通过。

## 16. 发布制品与 Manifest

### 16.1 唯一候选制品

选优完成后的 V6.3 发布目录应包含：

```text
model_v6_3_mixed_qat.safetensors
dark_preview_ryyb_4x3_v6_3_mixed.onnx
dark_preview_ryyb_4x3_v6_3_int8_fp16.om
topology_v6_3.json
quant_policy_v6_3_mixed.json
selection_report_v6_3.md
development_selection_v6_3.json
model_manifest_v6_3.json
condition_schema_v2.json
sensor_profiles_ryyb.json
unpack_profiles_ryyb.json
raw_domain_profile_v6_3.json
bpc_profiles_ryyb.json
lsc_profiles_ryyb.json
noise_profiles_ryyb.json
reference_isp_profile.json
buffer_contract_v1.json
onnx_export_report_v6_3.json
atc_compile_report_v6_3.json
target_profile_report_v6_3.json
```

在商用 DDK 不可用时，OM、ATC Report 和 Target Profile Report 必须明确缺失或失败闭锁，不得填充伪成功内容。

### 16.2 Manifest Hash 关系

`model_manifest_v6_3.json` 至少记录：

- Model、Weight、Topology、Quant Policy、ONNX 和 OM Hash；
- Condition Schema、Sensor、Unpack、RAW Domain、BPC、LSC、Noise 和 Reference ISP Hash；
- Buffer Contract Version；
- Static Input/Output Shape 与 DType；
- Lite-SCA 位置、Middle Block 数、Feature Width 和 FiLM 精度；
- `selected_candidate_id` 与 Selection Report Hash；
- `v6_3_architecture_frozen`、`development_selected`、`dynamic_affine_target_pending`、`target_validated`、`release_ready`；
- ATC 版本、SoC Version、固件、设备、频率档和 Profiling 条件；
- AI 时延、NPU 覆盖、CPU memcpy、功耗、温度和稳定性证据路径。

任何关键 Hash 不匹配都必须拒绝加载，禁止部分替换模型、Profile 或 Quant Policy。

## 17. Go/No-Go

只有以下证据全部满足，才能设置：

```text
dynamic_affine_target_pending=false
target_validated=true
release_ready=true
```

量产 Go 条件：

1. Main/Tele 各 5,000 组真实 RYYB 数据、Scene 隔离、Blind Test 和数据卡通过；
2. BLC/BPC/LSC、RAW Domain、物理 CFA、Pack/Unpack、Condition 和全部 Hash 契约通过；
3. V6.3 三候选完成相同流程比较并选出唯一方案；
4. Dense、剪枝、KD、Temporal、Full Resolution 和 Mixed QAT 画质门槛全部通过；
5. SimpleGate、Lite-SCA 和 Dynamic Affine 的整数语义与饱和率通过；
6. 商用 ATC 生成唯一 OM，图中无非预期 FP16 或 CPU/GPU 回退；
7. Main/Tele 独立画质、时序和主观盲测通过；
8. AI 6/8/9/10ms 与整链 30fps 通过；
9. DMA-BUF/Fence/Cache、0 Byte CPU memcpy、内存和 Camera 切换通过；
10. 10,000 帧、10/30 分钟热稳态、功耗和平台保护策略通过；
11. 传统 ISP Bypass、超时熔断和版本回滚通过；
12. Manifest、制品 Hash、工具链和测试报告可追溯。

任一项缺失或失败均为 No-Go。开发机的 CPU 冒烟、解析参数量、理论 MAC 或 ORT 延迟不能替代目标端证据。

## 18. 工程实施映射

V6.3 后续代码实施应按以下子系统收敛，本文本身不宣称这些改动已经完成：

|能力|实施方向|
|---|---|
|V6.3 Model|Middle 改为 4；增加 Lite-SCA；冻结位置与拓扑清单|
|Pruning|同步 Lite-SCA/FiLM/DWConv 依赖；重算三候选参数与 MAC；重新选优|
|QAT|增加 Lite-SCA W8A8、HardSigmoid、Scale Mul 和 FP16 Residual Add 审计|
|RAW Contract|加入 `bpc_applied`、BPC Profile/Hash 与兼容迁移|
|Training|Patch 逻辑 Batch `4+4`；V6.3 P0/P1/Q0/Q1/Q2/Q3 顺序|
|Export|V6.3 Static ONNX、算子白名单、单 Cast、Lite-SCA 与 Dynamic Affine 图审计|
|Release|V6.3 Manifest、唯一候选制品、ATC/真机证据和失败闭锁|
|Runtime|保持 DMA-BUF 零拷贝、Vector 后处理、10ms 超时和传统 ISP Bypass|

V6.1 文件、代码和制品保存在独立的 GitHub `v6.1` 分支；`main` 分支只维护 V6.3。任何历史分支结果均不得冒充 V6.3 证据，V6.3 必须通过自己的配置、测试、报告和 Manifest 独立证明状态。

## 19. 主要风险与控制

|风险|影响|控制措施|
|---|---|---|
|Middle=4 与 Lite-SCA 增加 MAC/DDR|P95 或功耗超标|提前做单 Block、SCA 和整图 ATC Profiling；重新选优|
|Lite-SCA ReduceMean/Mul 落到非 NPU|延迟和功耗失控|静态算子图、INT8 参考实现、100% NPU 硬门槛|
|FP16 Residual Add 产生 Cast 风暴|融合失败、DDR 增加|逐 Stage 统计 Cast/QDQ，目标图 No-Go 门禁|
|Dynamic Affine 回退 FP16|精度策略失真|拒绝 `DQ→FP16 Mul/Add→Q`，保持 Pending 状态|
|RYYB 物理相位或 Y 通道交换|颜色伪影|Sensor Profile 驱动、四相位位精确联合测试|
|BPC/LSC 域不一致|训练部署域偏移|BPC/LSC 状态与 Hash 准入，非法即 Bypass|
|Main/Tele 数据不平衡|共享模型偏置|各 5,000 组、Patch Batch `4+4`、分 Camera 门禁|
|Pseudo Temporal 误约束 Residual|过度平滑或降噪失效|只约束降噪输出，加入饱和/运动/遮挡 Mask|
|旧 P36 结果被直接继承|错误量产决策|V6.3 独立完成 CPU smoke 选优；真实 RYYB 继续重新选优|
|无真机时过早承诺性能|项目风险不可见|所有目标端项目保持 Pending，只报告可复现证据|

## 20. 最终版本定义

V6.3 的冻结关键词为：

> **Conditional MobileNAFNet-W16**
>
> **Middle=4 + Stage3/Middle Lite-SCA**
>
> **16 Channel NPU Alignment**
>
> **FP16 Condition/Boundary + INT8 Backbone**
>
> **Mixed Precision LSQ+ QAT**
>
> **Static Shape Full Tensor Single Pass**
>
> **RYYB Sensor-conditioned Noise Model**
>
> **RAW Residual Noise Prediction**
> **DMA-BUF Zero-copy Runtime**

V6.3 相比 V6.1 增加 Middle 容量和低分辨率 Lite-SCA，以提高暗部纹理恢复、RYYB 通道建模和多 Sensor 特征校准能力；同时延续 V6.1 对 RAW 物理域、量化、时序损失、零拷贝和目标端证据的严格约束。

V6.3 是当前冻结的量产开发候选架构，不是已经完成量产验证的产品版本。新拓扑、三候选恢复、CPU smoke 选优、QAT、静态 ONNX 与工程 Manifest 已实现；下一步必须用真实 Main/Tele RYYB 数据重新完成量产选优，并通过商用 ATC 和麒麟 9000 真机关闭 Lite-SCA、Dynamic Affine、时延、功耗和热稳定性风险。完成全部 Go/No-Go 之前，`target_validated=false` 与 `release_ready=false` 不得改变。

## 21. 参考基线

1. [GitHub `v6.1` 历史分支](https://github.com/liuQ-AP-cell/AI-ISP/tree/v6.1)
2. [V6.3 CPU 全阶段验证报告](./docs/V6.3%20CPU全阶段验证报告.md)
3. [V6.3 开发过程记录](./docs/V6.3开发过程记录.md)
4. [V6.3 项目开发指导与学习文件](./AI%20ISP%20V6.3%20项目开发指导与学习文件.md)
