我根据之前所有讨论内容、当前上传的《AI降噪策略分析.txt》以及后续针对**商业手机AI ISP量产化、麒麟9000 NPU部署、多帧/HDR统一增强、NAFNET结构优化、蒸馏、剪枝、QAT、Tile推理**的讨论，整理了一版最新的完整方案。

该版本相比之前 V16 主要做了进一步收敛：

1. **保留已经确定的核心路线**
   - RAW域 AI Enhancement
   - HDR/MFNR Fusion 后增强
   - W64 Teacher → W32 Student → Pruning → QAT
   - Kirin9000 INT8 NPU部署

2. **修正部分过度设计**
   - Metadata 不直接扩大到20D，而采用更适合量产的12~16D动态扩展方案
   - 保留Tile Scheduler管理，不把Tile信息强塞给网络
   - 参数目标回归 **8M以内INT8**
   - 采用8通道对齐，而非16通道

3. **增强商业化能力**
   - 增加Tile Consistency
   - Feature + Attention蒸馏
   - HDR/MFNR/Multi-camera统一模型
   - RAW + RGB联合约束训练

---

# NAFNET-Kirin9000 AI RAW Enhancement Engine

## 商业旗舰手机ISP量产方案 V17.0



---

# 1. 项目目标

## 建设目标

开发一个面向手机旗舰SoC的：

> AI RAW Enhancement Engine

替代传统RAW NR，实现：

- RAW智能去噪
- HDR Fusion后增强
- MFNR Fusion后增强
- 多摄RAW增强
- 夜景细节恢复
- 高ISO噪声抑制
- AI ISP前端增强


目标平台：

|项目|指标|
|-|-|
SoC|麒麟9000|
部署|NPU INT8|
模型|NAFNET|
输入|Bayer RAW|
输出|增强RAW|
参数|≤8M|
延迟|30~60ms|
场景|Capture优先|

---

# 2. 商业ISP Pipeline定位

最终ISP架构：

```
Sensor RAW

↓

RAW Calibration

(BLC/DPC/LSC/Normalize)

↓

HDR Fusion / MFNR Fusion

↓

AI RAW Enhancement

(NAFNET INT8)

↓

AI Demosaic

↓

RGB ISP

(AWB/CCM/Tone Mapping)

↓

JPEG/HEIF
```


核心原则：

## AI Enhancement不负责Fusion

而负责：

> Fusion后的RAW质量提升


---

# 3. 输入输出设计


## 输入RAW


Sensor RAW经过：

- Black Level Correction
- Defect Pixel Correction
- Lens Shading Correction
- Gain Normalization


之后：

Packed Bayer:


```
N×4×H×W
```


通道：

|Channel|内容|
|-|-|
0|R|
1|Gr|
2|Gb|
3|B|


数据：

FP32训练

INT8部署


---

# 4. Metadata Conditioning设计


最终采用：

## 12~16维Condition


避免20D过拟合。


推荐：

```
Metadata:

N×16
```


---

## Sensor信息

|Index|参数|
|-|-|
0|ISO|
1|Exposure|
2|Analog Gain|
3|Digital Gain|
4|Noise Level|
5|Black Level|


---

## Fusion信息

|Index|参数|
|-|-|
6|Source Mode|
7|Fusion Confidence|
8|Motion Score|
9|Ghost Score|


Source Mode：

```
Single RAW =0

HDR Fusion=0.5

MFNR=1
```


---

## Camera信息

|Index|参数|
|-|-|
10|Camera ID|
11|Sensor ID|
12|Resolution|
13|Lens Type|


---

## Scene信息

|Index|参数|
|-|-|
14|Low Light Score|
15|Enhancement Strength|


---

# 5. 模型架构


## Teacher


# NAFNET-W64


用途：

提供旗舰画质。


结构：

```
width=64


Encoder:

[2,2,6,8]


Middle:

4


Decoder:

[2,2,2,2]

```


---

# Student Full


## NAFNET-W32 Full


最终确定：

```
width=32


Encoder:

[2,2,6,8]


Middle:

4


Decoder:

[2,2,2,2]

```


原因：

相比：

[2,2,4,8]

增加Stage2容量：

优势：

- 暗部纹理更好
- HDR融合残留恢复更强
- 夜景细节提升


---

# Deployment


## NAFNET-W32 Pruned


目标：


|指标|目标|
|-|-|
参数|6~8M|
量化|INT8|
通道|8 channel alignment|
平台|Kirin9000 NPU|


---

# 6. 网络结构优化


## Conditional NAFNet


结构：

```
RAW

+

Metadata


↓

Condition Encoder


↓

FiLM


↓

NAFBlock
```


---

FiLM注入位置：


推荐：

```
Encoder Stage0

Encoder Stage3

Middle
```


原因：

- Stage0控制低频噪声
- Stage3控制高级语义
- Middle控制全局恢复


---

# 7. 训练路线


## Stage 1

# W64 Teacher训练


目标：

获得最高PSNR/SNR。


Loss：

```
L=

RAW Reconstruction

+

RGB Reconstruction

+

Perceptual
```


---

# Stage 2

# W32 Full训练


独立训练。


原因：

避免Teacher结构限制。


---

# Stage 3

# Teacher → Student蒸馏


采用：

## 三层蒸馏


### 1.Output KD


```
Teacher Output

↓

Student Output

```


---

### 2.Feature KD


约束：

```
Encoder0

Encoder3

Middle
```


---

### 3.Attention KD


约束：

Feature Attention Map。


---

最终：

```
Loss:

Ltotal=

Lgt

+

λ1 Loutput

+

λ2 Lfeature

+

λ3 Latten
```


---

# 8. Tile Consistency训练


这是商业部署关键。


原因：

50MP无法一次输入。


必须Tile。


---

训练方式：

随机生成：

两个Overlap Tile。


例如：


Tile A:

```
1024×1024
```


Tile B:

```
1024×1024
```


Overlap:

64 pixel


---

约束：

```
Output_A_overlap

≈

Output_B_overlap
```


Loss:


```
Ltile
=
|A-B|
```


---

作用：

解决：

- Tile seam
- 亮度跳变
- 纹理断裂


---

# 9. 结构化剪枝


## 目标


W32 Full

↓

W32 Pruned


---

剪枝比例：

推荐：

## 10~15%


最佳：

12.5%


---

策略：


## Encoder

10%~15%


原因：

保护纹理。


---

## Middle

15%


原因：

冗余最大。


---

## Decoder

5%~10%


原因：

保护恢复能力。


---

保护：

不剪：

- Intro
- Ending
- Condition Head
- LayerNorm
- NAFBlock beta/gamma


---

通道：

统一：

## 8 Channel Alignment


适配NPU。


---

# 10. Pruned恢复训练


双Teacher：

## Teacher1

W64

负责：

画质能力迁移。


## Teacher2

W32 Full

负责：

结构迁移。


---

Loss：


```
0.6 Reconstruction

0.2 Output KD

0.15 Feature KD

0.05 Tile Consistency
```


---

# 11. INT8 QAT


流程：

```
FP32 Pruned

↓

Fake Quant

↓

QAT

↓

INT8 Engine

```


---

量化：

Weight:

INT8 per-channel


Activation:

INT8


---

# 12. 高分辨率部署


支持：

50MP RAW。


例如：

8192×6144


Tile:


```
1024×1024

Overlap=64
```


---

推理：


```
RAW Frame

↓

Tile Scheduler

↓

NAFNET INT8

↓

Gaussian Blend

↓

Enhanced RAW
```


---

# 13. Tile融合


采用：

Gaussian Weighted Blending


公式：

```
Output

=

Σ(weight×Tile)

/Σ(weight)

```


解决：

- 拼接边缘
- 亮度变化
- 纹理不连续


---

# 14. 多场景统一模型


单模型支持：


## Single RAW

```
Mode=0
```


## HDR

```
Mode=0.5
```


## MFNR

```
Mode=1
```


## Multi Camera

Camera ID控制。


---

优势：

不用：

- Night模型
- HDR模型
- MFNR模型

多个模型维护。


---

# 15. AI Demosaic联合优化


进一步提升旗舰效果。


训练：

```
RAW Enhancement

↓

AI Demosaic

↓

RGB
```


联合Loss：

```
Ltotal

=

LRAW

+

λLRGB

+

λP
```


原因：

最终用户看：

RGB照片。


---

# 16. 麒麟9000部署估算


最终模型：

```
NAFNET-W32 Pruned INT8
```


参数：

6~8M


Tile：

1024×1024


预计：


单Tile：

8~15ms


50MP：

12 Tile


并行：

4 Tile


整体：

```
40~60ms
```


满足：

旗舰拍照模式。


---

# 17. 最终商业架构


```
              Sensor RAW


                  |

          RAW Calibration


                  |

        HDR/MFNR Fusion


                  |

 =================================

        AI RAW Enhancement


        NAFNET-W32 INT8


        RAW 4CH

        Metadata


 =================================


                  |

          Enhanced RAW


                  |

          AI Demosaic


                  |

              RGB ISP


                  |

              JPEG/HEIF

```


---

# 最终方案定位

该方案已经从：

> RAW降噪模型


升级为：

> **旗舰手机AI ISP中的AI RAW Enhancement Engine**

核心技术路线：

**Calibration RAW<br>
→ Unified Conditional NAFNET<br>
→ INT8 NPU Deployment<br>
→ AI Demosaic<br>
→ RGB ISP**

---

## 最终推荐量产配置（冻结版）


|模块|方案|
|-|-|
Backbone|NAFNet|
Teacher|W64|
Student|W32|
Encoder|[2,2,6,8]|
Middle|4|
Decoder|[2,2,2,2]|
Condition|16D Metadata|
蒸馏|Output+Feature+Attention|
剪枝|10~15%结构化|
Alignment|8 Channel|
量化|INT8 QAT|
参数|6~8M|
输入|4CH RAW|
输出|4CH RAW|
部署|Kirin9000 NPU|
Latency|30~60ms|

这版方案可以作为当前 **“NAFNET 麒麟9000 AI ISP量产设计基线 V17.0”**。
