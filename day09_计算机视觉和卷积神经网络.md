# day09_计算机视觉和卷积神经网络

## 1. 计算机视觉概述

### 1.1 核心概念：什么是计算机视觉

- **定义**：计算机视觉是一门让**计算机模仿人类视觉能力**的交叉学科，融合了人工智能、图像处理、光学、数学，核心目标是让机器从图像、视频等视觉数据中**感知、理解、分析并做出决策**。简单的说就是让计算机“看懂”图像或多维数据的含义。
- **本质**：在人类眼中，图像是颜色、形状、光影和语义（如：这是一只猫）。但在计算机眼中，**图像没有任何语义，它只是一个巨大的二维或三维数字矩阵**（像素值范围在 0 到 255 之间）。因此计算机视觉的本质，就是设计算法将这些无意义的像素矩阵，转化为有物理意义或语义层面的结构化信息（如坐标、类别、概率）。

### 1.2 简明发展史：从几何到深度学习

1. **起源与“夏季视学项目”（1966年）**：

   麻省理工学院（MIT）的 Seymour Papert 教授给学生布置了一个暑期作业：“利用一个夏天，把摄像机连接到计算机上，让计算机描述它看到了什么”。虽然是一个假期作业，但是人类最终花了几十年时间才真正在这个问题上有所突破，这也向我们证明了视觉感知的复杂性。

2. **手工特征时代（1990s - 2010s）**：

   研究人员依靠数学功底手动设计各种特征算子（如 SIFT 算子、HOG 特征）。人们通过比对这些几何特征的数学指标来识别物体。由于其泛化能力极差，计算机视觉长期难以走出实验室。

3. **深度学习爆发（2012年 - 至今）**：

   2012 年的 ImageNet 图像分类大赛中，AlexNet 凭借卷积神经网络（CNN）一举夺冠，错误率比传统方法降低了近 10%。CV 正式进入数据驱动时代，模型的特征提取不再依靠人工设计，而是通过海量数据自动学习。

### 1.3 应用现状与行业落地

计算机视觉已经全面演进并渗透到各行各业，主要可以划分为三大场景：

1. **传统感知类（工业中流砥柱）**：
   - **智能安防与人脸识别**：刷脸支付、门禁。
   - **工业质检（Defect Detection）**：在高速流水线上利用视觉算法检测芯片、屏幕、零件表面的微小瑕疵，替代人工肉眼检测。
   - **自动驾驶感知网络**：利用多路摄像头进行 3D 目标检测、车道线识别和语义分割（如 Tesla 的纯视觉 FSD 方案）。
2. **生成式视觉（AIGC）**：
   - 基于扩散模型（Diffusion Models）的图像生成与视频生成（如文生视频大模型），在广告设计、游戏美术、影视特效行业实现全面降本增效。
3. **具身智能与大模型融合（前沿趋势）**：
   - 视觉大语言模型（VLM）让机器人不仅能看到物体，还能理解物体的逻辑关系（例如：“帮我拿一瓶货架上最健康的饮料”）。

### 1.4 代码演示：“数字化”的图像

我们之前也说过，图像在计算机内部就是一个二维或三维数组（张量），且看下面的代码。

例子1：

```python
import numpy as np
import matplotlib.pyplot as plt

image1 = np.array([
    [0, 16, 32],
    [48, 64, 96],
    [128, 192, 255]
])
plt.imshow(image1, cmap='gray')
plt.show()
```

例子2：

```python
import numpy as np
import matplotlib.pyplot as plt

image2 = np.array([
    [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    [[255, 255, 0], [255, 0, 255], [0, 255, 255]],
    [[63, 127, 191], [191, 127, 63], [63, 191, 63]],
])
plt.imshow(image2)
plt.show()
```

例子3：

```python
import torchvision
from torchvision import transforms

# 下载 MNIST 数据集（手写数字数据集）
mnist_data_train = torchvision.datasets.MNIST('data', train=True, download=True, transform=transforms.ToTensor())
mnist_data_test = torchvision.datasets.MNIST('data', train=False, download=True, transform=transforms.ToTensor())
image3, label = mnist_data_train[0]
plt.imshow(image3[0, :])
plt.show()
```

输出：

<img src="assets/digital_image_mnist_1.png">

例子4：

```python
import torch

image4 = torch.where(image3[0, :] > 0, 1, 0)
plt.imshow(image4, cmap='gray')
plt.show()
```

输出：

<img src="assets/digital_image_mnist_2.png">

例子5：

```python
x1, x2, x3 = mnist_data_train[0], mnist_data_train[1], mnist_data_train[2]
x1, x2, x3 = x1[0], x2[0], x3[0]
image5 = torch.stack((x1[0], x2[0], x3[0]), dim=0)
plt.imshow(image5.permute(1, 2, 0))
plt.show()
```

输出：

<img src="assets/digital_image_mnist_3.png">

## 2.  空间结构先验信念

#### 1. 用 MLP 处理图像的“参数灾难”

讲解卷积神经网络之前，我们先来算一笔账，如果要使用之前的 MLP 来训练一个识别图像的神经网络模型，会遇到什么问题。

- **场景**：输入一张标准的 1080P 彩色图像，分辨率为 $\small{1920 \times 1080}$，通道数为 3（RGB）。

- **特征数量**：$\small{N = 1920 \times 1080 \times 3 = 6,220,800}$

- **参数数量**：假设隐层非常保守地只设置 1000 个神经元。如果使用全连接，单单这一层全连接层的权重矩阵 $\small{W}$ 的参数量就高达：

  $\small{\text{Parameters} = 6,220,800 \times 1000 = 6,220,800,000}$。

- **结论**：如此恐怖的参数量，不仅对显存和算力提出了极高要求，极少的数据量更会导致模型陷入严重的过拟合。MLP 忽略了图像作为二维网格数据的本质特性，把每个像素都当成了彼此完全独立的特征。

#### 2. 图像的两大物理规律

为了打破参数灾难，我们需要向网络灌输“先验知识”（Prior），即人类对视觉世界的常识。这些常识可以归纳为两点：

- **信念一：局部性（Locality）/ 空间局域性**
  - **解释**：图像中一个像素的含义，是由它周围的邻居决定的。比如看一个像素是黑色，你不知道它是什么；但如果它周围一圈都是黑色像素，组合起来可能就是一条猫胡须的边缘。
  - **结论**：寻找特征时，神经元不需要看整张图，只需要聚焦于一个局部区域（感受野的雏形）。
- **信念二：平移不变性（Translation Invariance）**
  - **解释**：一只猫无论出现在图像的左上角、正中央还是右下角，它都是一只猫。我们用来检测“猫耳朵”的视觉特征提取器，在图像的任何位置都应该起作用。
  - **结论**：在图像的一个位置学到的特征检测器，可以同样应用到图像的其他任何位置（权重共享的雏形）。

如果把一张猫的照片所有像素随机打乱（Shuffle），虽然每个像素的值没变（信息总量没变），但人类和 MLP 还能认出这是猫吗？人类认不出来了，因为**空间结构被破坏了**；而未优化的 MLP 面对打乱前后的图像，训练难度完全一样。这精准地证明了 MLP 缺乏对空间结构的感知能力。MLP 就像是闭着眼睛去记整张拼图的所有细节；而具备空间先验的网络，则是拿着放大镜在整张图上巡视，寻找特定的局部线条和图案。

<img src="assets/spatial_structure.png">

**CNN 的本质，就是一种将“局部性”和“平移不变性”这两种空间先验信念，通过结构设计（局部连接与权重共享）强行约束在网络中的神经网络。** 这种约束极大地缩减了搜索空间，把参数量从百亿级拉低到了万级，才让计算机视觉真正走向实用。

## 3. 什么是卷积

### 3.1 一维卷积（1D Convolution）

从时间的维度来理解。卷积在传统信号处理中是“翻转再相乘”，但在深度学习中，我们通常直接使用**互相关（Cross-Correlation）**，统称为卷积。假设我们在监测股票价格或气温变化（一维序列）。今天的气温不仅受今天影响，还受昨天、前天的余温影响。

举个例子：给定一个一维输入序列 $X$ 和一个一维卷积核（滤波器）$K$：

- 输入：$X = [1, 2, 3, 4, 5]$
- 卷积核：$K = [0.5, 0.5]$（平滑滤波器）
- **滑窗计算过程**：
  1. 窗口停在 $[1, 2]$，输出：$1 \times 0.5 + 2 \times 0.5 = 1.5$
  2. 窗口向右移动一步，停在 $[2, 3]$，输出：$2 \times 0.5 + 3 \times 0.5 = 2.5$
  3. 依次类推，得到输出：$[1.5, 2.5, 3.5, 4.5]$

一维卷积核就像是一个固定大小的窗口，在长条形的数据上“滑行”，如下图所示。

<img src="assets/convolution_1d.png">

大家可以试一试用 Python 代码来实现上面的操作。

### 3.2 二维卷积（2D Convolution）

图像是二维的网格结构，所以滑动窗口从“线”变成了“面”，如下图所示。

<img src="assets/convolution_2d.png">

我们对上图稍作解释：

1. **输入（Input）**：一个二维矩阵（如 $6 \times 6$ 像素）。
2. **卷积核（Kernel/Filter）**：一个更小的二维矩阵（如 $3 \times 3$），它是**特征检测器**。
3. **步长（Stride）**：窗口每次移动的格子数（默认是 1）。

卷积运算的计算方法如下所示，例如我们有一个简单的 $3 \times 3$ 输入和一个 $2 \times 2$ 卷积核，计算方式如下所示。

第一个窗口对应的值是： $\small{1 \times 1 + 2 \times 0 + 0 \times 2 + 4 \times 1 = 5}$，第二个窗口对应的值是：$\small{2 \times 1 + 3 \times 0 + 4 \times 2 + 1 \times 1 = 2 + 0 + 8 + 1 = 11}$，第三个窗口对应的值是：$\small{0 \times 1 + 4 \times 0 + 2 \times 2 + 3 \times 1 = 7}$，第四个窗口对应的值是：$\small{4 \times 1 + 1 \times 0 + 3 \times 2 + 0 \times 1 = 10}$。

| 输入（$\small{3 \times 3}$）                                 | 卷积核（$\small{2 \times 2}$）               | 输出（$\small{2 \times 2}$）                   |
| ------------------------------------------------------------ | -------------------------------------------- | ---------------------------------------------- |
| $\begin{matrix} 1 & 2 & 3 \\ 0 & 4 & 1 \\ 2 & 3 & 0 \end{matrix}$ | $\begin{matrix} 1 & 0 \\ 2 & 1 \end{matrix}$ | $\begin{matrix} 5 & 11 \\ 7 & 10 \end{matrix}$ |

这里，大家也可以试一试用 Python 代码来实现上面的操作，看看计算结果跟文档上的是否一致。

### 3.3 填充（Padding）

不知道大家有没有发现上面的卷积运算的问题，主要的问题有两个：

1. **图像越卷越小**：每次卷积后，边界像素由于不够地方“放格子”，输出矩阵的尺寸必然会萎缩。如果网络很深，卷几层图像就变成 $\small{1 \times 1}$ 了。
2. **边缘信息丢失**：中央像素被卷积核扫过的次数远多于四个角落的像素。角落像素只参与了一次计算，边缘信息被稀释了。

我们可以使用填充（Padding）的技术手段来解决上面的问题，在输入图像的四周人为的加上一圈“保护垫”（通常填 0）。加上 Padding 之后，卷积运算的输出和输入大小一致（Same 卷积），如下图所示。

<img src="assets/padding.png">

引入填充后，我们可以使用下面的公式来计算输出的大小。
$$
H_{out} = \lfloor\frac{H_{in} - K_h + 2P}{S_h}\rfloor + 1
$$

$$
W_{out} = \lfloor\frac{W_{in} - K_w + 2P_w}{S_w}\rfloor + 1
$$

其中，$\small{H_{in}}$ 是输入特征图的高度（Input Height），指原始图像或上一层网络输出的三维张量在空间维度上的原始高度（像素数）；$\small{K_h}$ 是卷积核的高度（Kernel Height），即检测器的垂直跨度。它决定了滑动窗口一次“盖住”多少个像素；$\small{P}$ 是填充大小（Padding），为了保护边缘信息，在输入矩阵的上下四周人为补 0 的圈数。因为上下都要补，所以公式里是 $\small{2P}$，加了 Padding 后，整个可以被扫描的空间变成了 $\small{H_{in} + 2P}$；$\small{S}$ 是步长（Stride），是卷积核在输入特征图上每次向右或向下滑动的格子数（像素数），如果不做特殊声明，PyTorch 中的默认步长是 1。注意，步长决定了特征图下采样（也称为稀疏化）的剧烈程度，如果 $\small{S=2}$，意味着窗口每次跳过 2 个格子，输出的尺寸会变成原来的 $\frac{1}{2}$。公式 2 中 $\small{W_{in}}$、$\small{K_w}$、$\small{S_w}$ 的含义就不再赘述了，大家对照公式 1 进行理解。

### 3.4 权重共享（Weight Sharing）

为了解决参数灾难的难题，CNN 引入了权重共享。我们做一个简单的对比：

- **MLP 的做法**：连线密密麻麻。每一个输入像素到每一个隐层神经元都有一个独立的权重。

- **CNN 的做法**：不管图像有多大，同一个卷积核（比如上面的 $\small{2 \times 2}$ 或 $\small{3 \times 3}$ 矩阵，只有 4 个或 9 个权重参数）在整张图上滑动。在各个位置扫瞄时，用的都是这同一个矩阵里的参数。


权重共享意味着，我们在图像左上角提取“垂直边缘”的规律，可以直接用来提取右下角的“垂直边缘”。这就把**模型的参数总量直接和卷积核的大小挂钩，而与输入图像的尺寸解耦**。

## 4. 卷积如何有益于图像处理

讲到这里不知道大家心中有没有这么一个疑问：为什么这几个矩阵乘加数字，就能实现计算机视觉？它在工程上到底是怎么抽丝剥茧提取出图像特征的？接下来，我们就来揭开卷积核的神秘面纱。

### 4.1 经典图像处理中的卷积：算子直觉

在深度学习诞生之前，数字图像处理（DIP）领域就已经使用了几十年的卷积。当时，卷积核的参数不是学出来的，而是数学家和工程师们手工推导并硬编码出来的。我们给大家展示几个经典的经典算子（Kernel），大家就能够感受到不同的参数组合能赋予卷积核截然不同的“视觉超能力”。

我们先准备好图像，如下所示。

```python
import matplotlib.pyplot as plt

img = mnist_data_train[58][0][0, :]
plt.imshow(img)
plt.show()
```

输出：

<img src="assets/original_image.png">

#### 1. 边缘检测（Edge Detection）：Sobel 算子

图像的边缘本质上是像素值发生剧烈变化（梯度大）的地方。

- **垂直边缘检测核 $\small{K_x}$**：
  $$
  K_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}
  $$

- **物理直觉**：当它划过一个纯色区域（如全白）时，左边和右边抵消，输出为 0（无边缘）；当它划过左黑右白的边界时，左边减去小值，右边加上大值，输出一个极大的正数。这就精准地把**垂直边缘**给勾勒了出来。

- **代码实现**：

    ```python
    from scipy.signal import convolve
    
    img = mnist_data_train[58][0][0, :]
    v_edge_filter = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    filtered_img = convolve(img, v_edge_filter)
    plt.imshow(filtered_img, cmap='gray')
    plt.show()
    ```
    
    输出：
    
    <img src="assets/edge_image_1.png">

对应的，我们还可以给出水平边缘检测核 $\small{K_{y}}$，如下所示：
$$
K_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}
$$
这个核的顶部全是负数，底部全是正数。当它遇到上黑下白的边界（即像素在垂直 $\small{Y}$ 方向发生剧烈突变）时，它会输出极大的正数，这就能把横着的“水平边缘”（如地平线、桌子沿）精准地勾勒出来，大家可以自行试一试。

```python
h_edge_filter = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
filtered_img = convolve(img, h_edge_filter)
plt.imshow(filtered_img, cmap='gray')
plt.show()
```

输出：

<img src="assets/edge_image_2.png">

大家再看看下面的这个核，猜测一下它能解决什么问题。
$$
K = \begin{bmatrix} -1 & -1 & 1 \\ -1 & 8 & -1 \\ -1 & -1 & 1 \end{bmatrix}
$$

#### 2. 图像锐化（Sharpening）

让图像的边缘变得更加清晰，对比度更高。

- **锐化核 $\small{K_{sharp}}$**：
  $$
  K_{sharp} = \begin{bmatrix} 0 & -1 & 0 \\ -1 & 5 & -1 \\ 0 & -1 & 0 \end{bmatrix}
  $$

- **物理直觉**：把当前中心像素放大 5 倍，同时减去周围上下左右像素的值。这会极大地放大中心像素与邻域的差异，从而增强细节。

- **代码实现**：

    ```python
    sharp_filter = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    filtered_img = convolve(img, sharp_filter)
    plt.imshow(filtered_img, cmap='gray')
    plt.show()
    ```
    
    输出：
    
    <img src="assets/sharpen_image.png">

#### 3. 图像模糊（Gaussian Blur）

去除噪点，平滑图像。

- **均值模糊核 $\small{K_{blur}}$**：
  $$
  K_{blur} = \frac{1}{9} \begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix}
  $$
  
- **物理直觉**：取周围 9 个像素的平均值作为当前点的新值，突兀的噪点（如极高值）就会被稀释掉。

- **代码实现**：

    ```python
    blur_filter = np.ones((3, 3)) / 9
    filtered_img = convolve(img, blur_filter)
    plt.imshow(filtered_img, cmap='gray')
    plt.show()
    ```
    

重点来了，在过去我们需要无数专家去精调这些算子，而深度学习的革命性在于，我们只需要搭建好网络结构，这些卷积核里的每一个数字（参数），都会通过反向传播算法自动学习得到最适合当前任务的特征检测器。

### 4.2 深度卷积的特征层级（Hierarchy of Features）

当多个卷积层堆叠在一起时，网络表现出了惊人的**层级抽象能力**，这也是 CNN 有益于图像处理的核心逻辑。

1. **低层**：靠近输入端的卷积层，感受野较小。它们学出来的核几乎全和 Sobel 算子类似，负责捕捉**方向、边缘、线条、色彩斑点**等基础几何信息。
2. **中层**：随着网络加深，后续的卷积层将低层的线条组合起来，开始呈现**纹理（如条纹、格子）和局部形状（如圆形、三角形、眼睛/车轮的轮廓）**。
3. **高层**：接近输出端的卷积层，感受野极大。它们将局部形状拼装成高层语义概念，如**完整的狗脸、猫耳朵、汽车车身**。此时，特征图已经不再具有人类直观的视觉美感，但对计算机而言，它代表了高度浓缩的**抽象语义**。

### 4.3 行业现状与技术演进

给大家说说当前的行业现状，主要包括以下几点：

1. 2D CNN 在传统视觉任务中的绝对统治力。在智能安防（目标检测/人脸识别）、工业质检（缺陷检测）、医疗影像分析（病灶分割）、自动驾驶（感知网）等落地项目中，以 ResNet、YOLO 系列为代表的 2D CNN 依然是绝对的工业顶梁柱。原因在于其计算效率极高、对硬件极其友好（各芯片厂商针对卷积都有极致的算子加速优化）、所需训练数据量相对较小。
2. Vision Transformer (ViT) 与 CNN 的融合割据。自 2020 年 ViT 诞生以来，基于 Attention 机制的模型在各大打榜数据集（如 ImageNet）上超越了纯 CNN。
    - **优势**：打破了卷积的“局部性”限制，一上来就能看清“全局”，上限极高。
    - **痛点**：ViT 缺乏空间结构的“硬编码先验”，导致它对数据极度贪婪（没有几百万张图根本训不动），且在高分辨率图像上计算量呈平方级爆炸。
    - **现状**：当前顶尖的工业架构（如 ConvNeXt、MobileViT、RepVGG）多采用融合策略，即再网络浅层使用 CNN 提取局部特征并降低分辨率，在深层使用 Transformer 提取全局语义。

3. 大模型时代（2024-2026）的图像多模态现状。当前以 **LLaVA、Qwen-VL、GPT-4o** 为代表的多模态大模型（VLM）正在重塑计算机视觉。它们通常使用一个预训练好的 **Vision Tower（如 CLIP-ViT 或 SigLIP）** 作为视觉特征提取器，将图像编码为 Token，再喂给大语言模型（LLM）。未来的视觉工程师不仅要懂怎么用 CNN 抠像素、练分割，更要懂如何做**多模态对齐（Alignment）**与**视觉大模型的微调（PEFT）**。

### 4.4 工程上的最佳实践与避坑指南

在实际编写 PyTorch 代码或部署模型时，以下是工业界沉淀出来的核心最佳实践：

1. 统一使用 $\small{3 \times 3}$ 卷积核。在早期的视觉网络（如 AlexNet），人们喜欢用 $\small{11 \times 11}$ 或 $\small{7 \times 7}$ 的大卷积核。但现在的共识是：**尽量只用 $\small{3 \times 3}$ 的小卷积核。**两个串联的 $3 \times 3$ 卷积层，其有效感受野和一个 $5 \times 5$ 的卷积层完全一样，但参数量和计算量更小。此外，两个 $\small{3 \times 3}$ 之间可以多插入一个激活函数（如 ReLU），从而**引入更多的非线性拟合能力**。
1. 结构重参数化（Structural Re-parameterization），多分支网络（如 ResNet 的残差连接）在训练时泛化性好，但在线上推理（Inference）时由于内存频繁读写（Memory Access Cost, MAC），速度会变慢；而直筒网络（如 VGG）推理速度极快，但不好训练。目前的最佳实践是采用 **RepVGG** 的思路，训练时用多分支（包含 $\small{3 \times 3}$、$\small{1 \times 1}$ 和恒等映射分支），在部署前通过数学公式把它们融合成一个单一的 $\small{3 \times 3}$ 卷积核。
1. 算子对齐与内存对齐。在编写 PyTorch 逻辑时，确保输入输出通道数（Channels）是 8 或 16 的倍数（最好是 32、64、128）。因为，NVIDIA GPU 的 Tensor Cores 在处理维度是 8 或 16 倍数的矩阵乘法时，能触发硬件级别的最高速并行计算。如果整成一个 31 通道，硬件会通过 Padding 补齐，反而浪费算力并增加耗时。

## 5. 添加池化以减少对象移动

不难发现卷积层对位置非常敏感，如何让网络对对象的微小移动、旋转或变形保持鲁棒（即获得局部平移不变性）并在工程上优雅地降低计算量，是接下来必须要解决的痛点问题。

### 5.1 池化层的核心概念与直觉

#### 1. 为什么要“减少对象移动”的影响？

- **痛点**：假设我们在训练一个手写数字识别模型。数字 “8” 在图像正中央，和向右平移了 2 个像素的数字 “8”，在经过卷积层后，其激活值所在的位置会发生明显的偏移。如果网络后面的全连接层过度拟合了特定的像素位置，模型就会失效。
- **方案**：池化层。池化层的核心理念：不需要知道这个特征具体的绝对坐标在哪里，只需要知道这个区域内有没有这个特征。

#### 2. 最大池化（Max Pooling）与平均池化（Avg Pooling）

池化本质上是一种下采样（Downsampling）操作，它同样有一个在特征图上滑动的窗口，但窗口内没有权重参数，只有纯粹的统计计算。

- **最大池化（Max Pooling）**：提取窗口内的**最大值**。最大值代表了该区域**最强烈的特征信号**（例如边缘最明显的地方）。它只关心特征有没有出现，不在乎它具体在窗口的左上角还是右下角，如下图所示。

    <img src="assets/max_pool.png">

- **平均池化（Avg Pooling）**：计算窗口内所有像素的**平均值**。保留整体背景或平滑特征，倾向于保留全局的能量信息。

#### 3. 手算演示与平移鲁棒性证明

准备一个 $\small{4 \times 4}$ 的单通道特征图，使用 $\small{2 \times 2}$ 窗口，步长 Stride=2 的 Max Pooling：

| 原始特征图 $\small{X}$                                       | 向右平移 1 像素后的 $\small{X_{shift}}$                      |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| $\begin{bmatrix} 9 & 0 & 0 & 0 \\ 0 & 1 & 2 & 0 \\ 0 & 0 & 4 & 1 \\ 1 & 0 & 0 & 3 \end{bmatrix}$ | $\begin{bmatrix} 0 & 9 & 0 & 0 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & 0 & 4 \\ 0 & 1 & 0 & 0 \end{bmatrix}$ |
| **Max Pooling 输出 $\small{Y}$**                             | **Max Pooling 输出 $\small{Y_{shift}}$**                     |
| $\begin{bmatrix} 9 & 2 \\ 1 & 4 \end{bmatrix}$               | $\begin{bmatrix} 9 & 2 \\ 1 & 4 \end{bmatrix}$               |

虽然原始输入向右错位移动了，但由于 Max Pooling 粗犷的提取了局部最大值，输出矩阵竟然完全没有发生变化。这就是池化能够“减少对象移动影响”的道理。

### 5.2 池化层的 PyTorch 代码落地

我们看看代码中如何实现最大池化以及现代网络更偏爱的**全局平均池化（Global Average Pooling）**。

```python
import torch
import torch.nn as nn

class PoolingDemo(nn.Module):
  
    def __init__(self):
        super().__init__()
        # 1. 标准最大池化：最常用于网络中间的特征降维
        # kernel_size=2, stride=2 会使 H 和 W 减半
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 2. 全局平均池化：用于替代 Flatten + 巨型 Linear
        # 无论输入维度是多少，强制输出尺寸为 [B, C, 1, 1]
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> tuple:
        x_max = self.max_pool(x)
        x_global = self.global_avg_pool(x)
        return x_max, x_global


if __name__ == '__main__':
    # 模拟特征图：Batch=16, Channel=64, H=16, W=16
    mock_features = torch.randn(16, 64, 16, 16)
    model = PoolingDemo()
    max_out, global_out = model(mock_features)
    print(f'标准最大池化后维度: {max_out.shape}')     # ???
    print(f'全局平均池化后维度: {global_out.shape}')  # ???
```

### 5.3 行业现状与工业级工程最佳实践

在实际做工业级 CV 项目部署时，关于池化层的选型和优化有以下几条不容忽视的铁律：

1. 行业现状：用“跨步卷积（Strided Convolution）”替代 Max Pooling。

    - **趋势**：如果去翻看近年来前沿的视觉模型（如 ConvNeXt、Swin Transformer 或较新的 YOLO 版本），会发现纯粹的 `nn.MaxPool2d` 出现频率大幅降低。

    - **原因**：Max Pooling 的下采样规则是硬编码的（固定取最大），不含可学习参数。现代工业界更倾向于通过**设置卷积层的 `stride=2`** 来实现下采样。让网络自己去学习在降低分辨率时应该保留哪些信息，通常能带来 0.5% ~ 1% 的精度提升。


2. 分类器标配：用 `AdaptiveAvgPool2d((1, 1))` 解除全连接层尺寸锁死。

    - **历史痛点**：在早期的 VGG 网络中，卷积后面直接跟 `nn.Flatten()`。这就要求输入的图像尺寸必须**死死固定**（比如必须是 $224 \times 224$）。如果输入了一张 $512 \times 512$ 的图，Flatten 后的维度会暴增，撞到 `nn.Linear` 上直接崩掉。

    - **最佳实践**：在特征提取网络和全连接层之间，插入一个 `nn.AdaptiveAvgPool2d((1, 1))`。不管前面的卷积层把图像搞成了多大（可能是 `[B, 512, 10, 10]`，也可能是 `[B, 512, 16, 16]`），经过自适应全局池化后，通通变成 `[B, 512, 1, 1]`。模型从此**解除了对输入图像分辨率的硬性限制**，全连接层参数量暴减，且模型能够平滑支持多尺度输入训练（Multi-scale Training）。
    - **背景说明**：全局平均池化（Global Average Pooling, GAP）最早由 Min Lin 等人在 2013 年的论文《Network In Network》中提出，并被 ResNet 发扬光大。在网络末端引入 GAP，除了能打破输入分辨率限制外，还带来了三个极其硬核的底层工程与数学好处：① 从根本上降低了过拟合问题（全连接是过拟合的温床）；② 完美的“空间平移不变性”（GAP 抹去了物体在图片中的“绝对坐标”，却保留了物体的“全局存在感”）；③ 天然的“可解释性”桥梁，催生了 CAM（类激活映射）。


3. 性能优化大坑：避免过度使用大尺寸池化。
    - **工程避坑**：在网络浅层（靠近输入端），绝对不要使用类似 $\small{4 \times 4}$ 或更大窗口的池化。浅层特征图饱含空间细节（如微小的瑕疵、边缘），过早、过大的池化会造成**不可逆的信息荒漠化**。降维操作应当伴随着通道数的增加（即分辨率减半的同时，通道数翻倍），循序渐进。


池化层帮我们解决了对象移动造成的空间不稳定性。但如果我们的训练集里根本就没有翻转过、旋转过、在角落里的样本，网络在真实世界里遇到了还是会抓瞎。既然我们不能指望用户每次上传的照片都完美居中，我们该如何在数据源头上解决这个问题？ 不要着急，我们先构造出一个 CNN，然后再给大家讲解如何实现数据增强。

## 6. 第一个 CNN

### 6.1 准备工作

在构建我们的第一个 CNN 之前，还有几个要点要跟大家说清楚，否则很容易遇到因张量维度不匹配导致的梯度崩溃。所以，需要先帮大家了解每一层权重矩阵的具体形态与内存布局，在脑海里建立起一幅高度具象化的几何流动画面。 数据流在穿过 `nn.Conv2d` 时，它的 $\small{H}$ 和 $\small{W}$（长宽）在顺着滑窗公式做**空间维度的收缩或保持**；而它的 Channel（通道）则伴随着“多过滤器机制”，完成了一次**旧通道特征的融合消隐与全新特征空间的扩增重构**。

#### 1. 核心铁律一：单核卷多通道（融合降维）

- **场景**：输入是一张彩色图，维度为 `[3, H, W]`。

- **机制**：我们的一个卷积核（Filter）绝对不能是扁平的二维，它必须是一个三维实体，其深度（通道数）必须严格等于输入特征图的通道数，也就是说这个卷积核的尺寸是 `[3, k_h, k_w]`。

- **计算**：卷积核的 3 个通道同时在图像的 R、G、B 通道上滑动，各自计算出矩阵乘加结果后，把这 3 个通道的值加在一起，再加上偏置（Bias），最终融合成一个单通道的二维平面，如下图所示。

    <img src="assets/multi_channel_single_filter.png">

#### 2. 核心铁律二：多核生成多通道（特征提取与升维）

- **场景**：我们不能只提取一种特征（比如只提取水平边缘），我们需要同时提取边缘、纹理、色彩等 64 种特征。

- **机制**：使用 64 个独立的卷积核（每个核都是 `[3, k_h, k_w]` 结构）。

- **计算**：这 64 个核各自运行完毕，产生 64 个单通道平面。我们将它们在通道维度上堆叠（Stack）起来，就得到了一个维度为 `[64, H_out, W_out]` 的新特征图，如下图所示。

    <img src="assets/multi_channel_multi_filters.png">

### 6.2 通过展平将卷积层与线性层混合

卷积层和池化层负责特征提取（在三维张量空间倒腾），而分类器通常需要全连接层（`nn.Linear`）来输出最终的类别概率（在一维向量空间倒腾）。

- **方法**：`torch.flatten()` 的任务就是把一个三维特征图 `[C, H, W]` 拉直成一维向量 $\small{C \times H \times W}$。
- **对齐**：必须手算确定展平后的维度。如果最后的特征图是 `[16, 4, 4]`，那么紧接着的全连接层的 `in_features` 必须死死对齐 $\small{16 \times 4 \times 4 = 256}$。如果对不齐，PyTorch 在前向传播时会直接报运行时维度不匹配错误（`RuntimeError`）。

### 6.3 PyTorch搭建CNN模型

在掌握了上面的理论知识后，我们就可以搭建 CNN 模型了，代码如下所示。

```python
import torch
import torch.nn as nn


class FirstCNN(nn.Module):
    
    def __init__(self, num_classes: int=10):
        super().__init__()
        
        # 1. 组织特征提取网络 (Feature Extractor)
        self.feature_extractor = nn.Sequential(
            # 输入: [B, 3, 32, 32]
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),     # 行业标配：批归一化，稳定分布
            nn.ReLU(inplace=True),  # inplace=True 节约显存开销
            # 卷积后的输出: [B, 16, 32, 32]
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 池化后的输出: [B, 16, 16, 16]
            
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # 卷积后的输出: [B, 32, 16, 16]
            nn.MaxPool2d(kernel_size=2, stride=2)
            # 池化后的最终输出: [B, 32, 8, 8]
        )
        
        # 2. 引入工业级全局自适应平均池化（GAP）彻底打破输入分辨率限制
        # self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        # 3. 展平层
        self.flatten = nn.Flatten()
        
        # 4. 分类器 (Classifier)
        # 没有 2 的情况下，输入特征维度：32 * 8 * 8 = 2048
        # 加入 2 的情况下，输入特征维度：32 * 1 * 1 = 32
        self.classifier = nn.Sequential(
            nn.Linear(in_features=32 * 8 * 8, out_features=128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),  # 行业标配：缓解全连接层的严重过拟合
            nn.Linear(in_features=128, out_features=num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 前向传播
        x = self.feature_extractor(x)
        # x = self.global_avg_pool(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x


if __name__ == '__main__':
    # 模拟一个 Batch 大小为 16 的 CIFAR-10 图像数据 [B, C, H, W]
    mock_input = torch.randn(16, 3, 32, 32)
    model = FirstCNN(num_classes=10)
    
    print('开始维度校验'.center(40, '='))
    print(f'{"输入数据维度".rjust(10)}: {mock_input.shape}')
    features = model.feature_extractor(mock_input)
    print(f'{"特征提取输出维度".rjust(8)}: {features.shape}')
    output = model(mock_input)
    print(f'{"最终分类输出维度".rjust(8)}: {output.shape}')
    print('维度校验完成'.center(40, '='))
```

当然，更为简便的方法是安装 `torchinfo` 库并使用 `summary` 函数来获得网络的信息，代码如下所示。

```python
from torchinfo import summary

summary(model, input_size=mock_input.shape)
```

### 6.4 行业现状与工程最佳实践

1. `Conv2d` 后必跟 `BatchNorm2d`。几乎没有任何一个现代 CNN 架构是单跑 `Conv2d + Activation` 的。

    - **最佳实践**：必须形成三位一体的条件反射：**`Conv2d` $\rightarrow$ `BatchNorm2d` $\rightarrow$ `ReLU`**。

    - **注意事项**：如果后面要接 `BatchNorm2d`，前面的 `Conv2d` 务必设置 **`bias=False`**。因为 BatchNorm 的减均值操作会把偏置项（Bias）的作用完全抵消掉，留着它只会白白浪费显存和计算量。


2. 内存效率密码：`inplace=True`。在激活函数 `nn.ReLU(inplace=True)` 中打开 `inplace` 开关。它会直接在原内存上修改数据，而不是开辟新内存来存储激活后的张量。在大模型时代或高分辨率图像训练中，这个小习惯能帮你**抠出可观的显存空间**。

3. 告别手算维度：利用动态推理或 `Lazy` 算子。每次修改卷积层，都要重新手算全连接层的 `in_features`，虽然不麻烦但是要记住重新计算。可以使用延迟初始化算子，例如使用 `nn.LazyLinear(out_features=128)`。这样你不需要指定输入维度，PyTorch 会在第一次执行 `forward` 传入真实张量时，动态推导并自动补齐全连接层的输入特征数。

4. 动态网络可视化（排错神器）。工作中不要盲猜网络结构。写完模型后，第一时间用 **`torchinfo`** 库打印网络架构报告。上面的代码已经演示过了，此处不再赘述。

## 7 数据增强（Data Augmentation）

接下来，我们从数据源头切入，通过“数据增强”技术人为扩充数据集，抑制模型过拟合，提升其在真实复杂工业场景下的泛化能力。

### 7.1 数据增强的核心价值

1. 为什么要进行数据增强？

    - **痛点场景**：工业质检（如输电线塔螺栓缺陷检测）或医疗影像（如罕见眼底病变）项目中，真实缺陷样本极其稀缺（可能只有几百张）。如果直接送入 CNN 训练，拥有数百万参数的模型会瞬间“死记硬背”住这些图片的每一个像素细节，发生严重的**过拟合（Overfitting）**。

    - **核心思想**：利用人类的先验知识，对既有图片进行不改变语义的数字图像变换（如旋转、缩放、裁剪、色彩抖动），从而**欺骗模型，让它误以为见到了全新的数据**，如下图所示。
    
        <img src="assets/data_augmentation.png">


2. 常见增强算子的适用场景。

   | 增强方法 | 变换手段                                     | 应对场景                                                     |
   | -------- | -------------------------------------------- | ------------------------------------------------------------ |
   | 几何变换 | 随机裁剪 (Crop)、翻转 (Flip)、旋转 (Rotate)  | 解决目标在画面中**大小不一、朝向不同、位置偏离**的问题（如航拍飞机可能朝向任何方向）。 |
   | 色彩光照 | 亮度 (Brightness)、对比度 (Contrast)、饱和度 | 模拟真实世界中**早晚光照变化、相机曝光过度/不足、天气阴晴**带来的干扰。 |
   | 信息擦除 | 随机擦除 (Random Erase)、Cutout              | 强迫模型**不要过度依赖某个单一特征**。例如把猫的脸部擦除一部分，逼着模型去学习猫的爪子或尾巴特征，极大提升对**局部遮挡**的鲁棒性。 |

### 7.2 数据增强的代码落地

在工业界，目前主流的数据增强流水线已经从早期的 `torchvision.transforms` 升级到了专为计算机视觉加速设计的第三方库 Albumentations（基于 OpenCV，速度极快），或者使用 Torchvision 官方近年强推的 V2 算子（全面支持 GPU 算子加速和多模态同步变换）。下面的代码演示如何使用 Torchvision V2 规范搭建一套生产环境级别的数据增强 Pipeline。

```python
import torch
import torch.nn as nn
from PIL import Image
from torchvision.transforms import v2


def get_industrial_train_transforms():
    """
    构建符合工业界训练标准的经典数据增强流水线
    """
    return v2.Compose([
        # 1. 几何变换：随机裁剪到 224x224，并带有尺度的随机缩放(Scale)和宽高比抖动(Aspect Ratio)
        v2.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),
        
        # 2. 镜像翻转：50% 概率水平翻转
        v2.RandomHorizontalFlip(p=0.5),
        
        # 3. 光照色彩抖动：工业界应对室外光线不均的杀手锏
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        
        # 4. 转换数据类型并归一化
        v2.ToImage(),
        # scale=True 会自动判定你的输入是 uint8
        v2.ToDtype(torch.float32, scale=True),
        # 从李飞飞的 ImageNet 中统计出来的经验值
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        
        # 5. 信息擦除：转换为 Tensor 之后进行局部随机抹除
        v2.RandomErasing(p=0.2, scale=(0.02, 0.1), value='random')
    ])


def get_industrial_val_transforms():
    """
    验证集/测试集：严禁进行带有随机性的破坏性增强，只能做确定性中心对齐
    """
    return v2.Compose([
        v2.Resize(size=(256, 256)),
        v2.CenterCrop(size=(224, 224)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


if __name__ == "__main__":
    guido_image = Image.open('guido.jpg')
    img_tensor = v2.ToImage()(guido_image)

    train_transform = get_industrial_train_transforms()

    # 可以传入 PILImage 对象
    output_1 = train_transform(guido_image)
    result = v2.ToPILImage()(output_1)
    result.show()

    # 可以传入 Tensor 对象
    output_2 = train_transform(img_tensor)
    result = v2.ToPILImage()(output_2)
    result.show()

    print(f"原始尺寸: {img_tensor.shape}")
    print(f"增强流 1 尺寸: {output_1.shape} | 均值: {output_1.mean():.4f}")
    print(f"增强流 2 尺寸: {output_2.shape} | 均值: {output_2.mean():.4f}")
```

### 7.3 行业现状与工业级工程最佳实践

数据增强在工业界落地时，绝非“把所有算子拉满”那么简单，以下几条是核心的闭坑指南与前沿现状：

1. 行业现状：统治级的高阶增强（Mixup 与 CutMix）

    - **Mixup**：将两张不同类别的图片（如猫和狗）按照随机比例 $\lambda$ 像素级线性相加，标签也变为 $[\lambda \cdot \text{cat} + (1-\lambda) \cdot \text{dog}]$。它打破了非黑即白的分类界限，极大平滑了模型的决策边界。

    - **CutMix**：直接从图 A 上剪下一块区域，贴到图 B 的对应位置。比传统的 Random Erasing 更进一步的是，它被贴上的地方充满了另一张图的有效语义，效率更高。


2. 严禁在测试/验证集上开启随机增强。这会导致同一个样本每次测试输出的预测概率都在变，造成业务系统极其不稳定，测试集只能做固定的 `Resize`、`CenterCrop` 和 `Normalize`。

3. 必须提防“打破语义标签”的增强。数据增强必须严格遵守领域先验知识，否则会变成“脏数据”，举两个例子：
    - **医疗眼底图像/缺陷检测**：如果病变的“左侧”和“右侧”代表不同的医学诊断，或者特定瑕疵只可能垂直出现，那么随意进行水平/垂直翻转就是致命的。
    - **手写数字识别（MNIST）**：对数字 “6” 进行 180 度翻转，它就变成了 “9”。这时候如果标签还写着 “6”，网络就会产生严重的认知混乱。


4. 性能优化：将数据增强移至 GPU

    - **算力瓶颈**：当 GPU 算力足够强（如你手头的 RTX 50 系列）时，如果仍使用 CPU 处理每秒数百张图片的解码、裁剪、旋转，会发现 GPU 利用率极低，CPU 被死死卡在 100%。

    - **最佳实践**：① 使用 Torchvision V2 的 `v2.Compose` 并直接将数据载入 GPU 后再执行 Transforms；② 在超大型工业流水线中，推荐引入 NVIDIA 的 DALI 库（Data Loading Library），实现全流程的硬解码与 GPU 级像素变换，彻底解放 CPU 瓶颈。


## 8. 实战练习：构建企业级图像分类流水线

下面，我们以著名的 CIFAR-10 数据集为例，为大家演示如何使用 CNN 解决图像分类任务。CIFAR-10 数据集 5 万张训练图像、1 万张测试图像、10 个类别、每个类别有 6000 个图像，图像大小 $\small{32 \times 32}$，如下图所示。

<img src="assets/cifar10.png">

> **说明**：The classes are completely mutually exclusive. There is no overlap between automobiles and trucks. "Automobile" includes sedans, SUVs, things of that sort. "Truck" includes only big trucks. Neither includes pickup trucks.

搭建 CNN 网络的代码如下所示。

```python
import torch
import torch.nn as nn


class FirstCNN(nn.Module):
    """卷积神经网络模型"""

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # 特征提取网络：由小卷积核级联组成
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # 核心解耦：自适应全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        return self.classifier(x)
```

我们先给模型生成一个摘要，看看我们的卷积神经网络长什么样子。

```python
from torchinfo import summary


def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')  # 针对 macOS 用户的硬件加速
    else:
        device = torch.device('cpu')
    print(f'当前运行设备: {device}')

    model = FirstCNN(num_classes=10).to(device)
    print("\n========= 正在生成模型网络 Summary 报告 =========")
    summary(model, input_size=(4, 3, 32, 32), device=device)

    
if __name__ == '__main__':
    main()
```

将模型的训练和验证封装成函数，代码如下所示。

```python
def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    """
    完成一个轮次的自动混合精度（AMP）自适应训练闭环
    
    该引擎能够根据当前运行的硬件环境，自动选择 float16 (CUDA) 或 bfloat16 (MPS/CPU) 
    低精度算子加速前向传播，并在反向传播中自适应进行梯度缩放防下溢或常规求导。

    :param model: 待训练的神经网络模型
    :param dataloader: （训练集）数据加载器
    :param criterion: 损失函数
    :param optimizer: 优化器
    :param scaler: 梯度缩放器（仅在 CUDA 下激活以防止 float16 梯度下溢）
    :param device: 当前代码绑定的物理计算设备（'cuda', 'mps' 或 'cpu'）
    :return: 返回当前轮次的加权平均损失和训练准确率构成的二元组
    """
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    amp_dtype = torch.float16 if device.type == 'cuda' else torch.bfloat16

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        # 前向传播与损失计算
        # PyTorch 会在后台立刻接管所有的前向传播计算（自动识别算子并切分精度）
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
            outputs = model(images)
            loss = criterion(outputs, labels)

        # 反向传播三步曲
        optimizer.zero_grad(set_to_none=True)

        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # 统计
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


@torch.inference_mode()
def validate(model, dataloader, criterion, device):
    """
    完成一个轮次的模型验证与性能评估
    
    在极致优化的推理模式下关闭梯度计算图跟踪，并自适应匹配与训练期完全对齐的
    混合精度前向传播，从而精确、高效地计算验证集上的损失与准确率。

    :param model: 待验证的神经网络模型
    :param dataloader: （验证集）数据加载器
    :param criterion: 损失函数
    :param device: 当前代码绑定的物理计算设备（'cuda', 'mps' 或 'cpu'）。
    :return: 返回当前验证轮次的加权平均损失和验证准确率构成的二元组
    """
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    amp_dtype = torch.float16 if device.type == 'cuda' else torch.bfloat16

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
       
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total
```

接下来，我们加载数据集并创建 `DataLoader`。

```python
import torch
import torch.nn as nn
import torchvision

from torch.utils.data import DataLoader
from torchinfo import summary
from torchvision.transforms import v2


def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')  # 针对 macOS 用户的硬件加速
    else:
        device = torch.device('cpu')
    print(f'当前运行设备: {device}')
    
    # 创建模型
    model = FirstCNN(num_classes=10).to(device)
    
    # 数据转换和增强
    train_transform = v2.Compose([
        v2.RandomResizedCrop(size=(32, 32), scale=(0.8, 1.0)),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ColorJitter(brightness=0.1, contrast=0.1),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ])
    valid_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ])
    
    # 加载数据集 
    cifar10_train = torchvision.datasets.CIFAR10(
        root='data',
        train=True,
        download=False,
        transform=train_transform
    )
    cifar10_valid = torchvision.datasets.CIFAR10(
        root='data',
        train=False,
        download=False,
        transform=valid_transform
    )

    # 构建工业级数据加载器
    train_loader = DataLoader(
        dataset=cifar10_train,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    print(f'训练集加载成功！总样本数: {len(cifar10_train)}, 迭代批次: {len(train_loader)}')
    valid_loader = DataLoader(
        dataset=cifar10_valid,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    print(f'验证集加载成功！总样本数: {len(cifar10_valid)}, 迭代批次: {len(valid_loader)}')

    
if __name__ == '__main__':
    main()
```

> 注意：如果希望联网下载 CIFAR-10 数据集，需要在代码中添加下面的行，然后将 `CIFAR10` 的 `download` 参数修改为 `True`。
>
> ```python
> import ssl
> 
> # 配置 HTTPS 上下文环境（允许非验证环境）
> ssl._create_default_https_context = ssl._create_unverified_context
> ```

接下来，我们进入训练模型的环节，代码如下所示。

```python
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision

from torch.utils.data import DataLoader
from torchinfo import summary
from torchvision.transforms import v2


def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')  # 针对 macOS 用户的硬件加速
    else:
        device = torch.device('cpu')
    print(f'当前运行设备: {device}')
    
    # 创建模型
    model = FirstCNN(num_classes=10).to(device)
    
    # 数据转换和增强
    train_transform = v2.Compose([
        v2.RandomResizedCrop(size=(32, 32), scale=(0.8, 1.0)),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ColorJitter(brightness=0.1, contrast=0.1),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ])
    valid_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ])
    
    # 加载数据集 
    cifar10_train = torchvision.datasets.CIFAR10(
        root='data',
        train=True,
        download=False,
        transform=train_transform
    )
    cifar10_valid = torchvision.datasets.CIFAR10(
        root='data',
        train=False,
        download=False,
        transform=valid_transform
    )

    # 构建工业级数据加载器
    train_loader = DataLoader(
        dataset=cifar10_train,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    print(f'训练集加载成功！总样本数: {len(cifar10_train)}, 迭代批次: {len(train_loader)}')
    valid_loader = DataLoader(
        dataset=cifar10_valid,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    print(f'验证集加载成功！总样本数: {len(cifar10_valid)}, 迭代批次: {len(valid_loader)}')
    
    # 损失函数（交叉熵损失函数）
    criterion = nn.CrossEntropyLoss()
    # 优化器（AdamW）
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    # 梯度缩放器（CUDA优化）
    scaler = torch.amp.GradScaler(device.type) if device.type == 'cuda' else None

    print('\n========= 启动正式训练流水线 =========')
    best_valid_accuracy = 0.0

    EPOCHS = 16
    for epoch in range(1, EPOCHS + 1):
        print(f'开始第{epoch}轮训练:')
        start_time = time.perf_counter()
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        valid_loss, valid_accuracy = validate(model, valid_loader, criterion, device)
        epoch_time = time.perf_counter() - start_time
        
        # 打印训练和验证日志
        print(f'poch [{epoch:>2d}/{EPOCHS}] | 耗时: {epoch_time:.3f}s | '
              f'Train Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2%} | '
              f'Valid Loss: {valid_loss:.4f}, Accuracy: {valid_accuracy:.2%}')

        # 保存最优模型权重（验证集准确率破纪录时）
        if valid_accuracy > best_valid_accuracy:
            best_valid_accuracy = valid_accuracy
            torch.save(model.state_dict(), 'best_cifar10_model.pth')

    print(f'\n训练结束! 最优验证集准确率: {best_valid_accuracy:.2%}, 模型参数已持久化!')

    
if __name__ == '__main__':
    main()
```

接下来，我们对训练好的模型加以验证，代码如下所示。

```python
import torch
import torchvision
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.transforms import v2


@torch.inference_mode()
def evaluate_final_metrics(model, dataloader, device, classes):
    """预测并打印多维度评估报告"""
    model.eval()
    all_preds, all_labels = [], []

    for images, labels in dataloader:
        images = images.to(device)
        if device.type in ['cuda', 'cpu']:
            amp_dtype = torch.bfloat16 if device.type == 'cpu' else torch.float16
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                outputs = model(images)
        else:
            outputs = model(images)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    print("\n========= 工业级模型多维度评估报告 =========")
    print(confusion_matrix(all_labels, all_preds))
    print(classification_report(all_labels, all_preds, target_names=classes, digits=4))


def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')  # 针对 macOS 用户的硬件加速
    else:
        device = torch.device('cpu')

    # 注意: 这里需要导入之前编写的 FirstCNN 类
    model = FirstCNN(num_classes=10).to(device)
    model.load_state_dict(torch.load('best_cifar10_model.pth', weights_only=True))

    cifar10_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    valid_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ])
    cifar10_valid = torchvision.datasets.CIFAR10(
        root='data',
        train=False,
        download=False,
        transform=valid_transform
    )
    valid_loader = DataLoader(
        dataset=cifar10_valid,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    evaluate_final_metrics(model, valid_loader, device, cifar10_classes)


if __name__ == '__main__':
    main()
```

输出：

```
              precision    recall  f1-score   support

    airplane     0.8242    0.7970    0.8104      1000
  automobile     0.9058    0.8850    0.8953      1000
        bird     0.7345    0.6280    0.6771      1000
         cat     0.7033    0.5570    0.6217      1000
        deer     0.7380    0.7660    0.7517      1000
         dog     0.6996    0.7640    0.7304      1000
        frog     0.7317    0.8890    0.8027      1000
       horse     0.8556    0.8060    0.8301      1000
        ship     0.8942    0.8870    0.8906      1000
       truck     0.8115    0.9170    0.8610      1000

    accuracy                         0.7896     10000
   macro avg     0.7898    0.7896    0.7871     10000
weighted avg     0.7898    0.7896    0.7871     10000
```

最后，我们尝试用训练好的模型进行预测，代码如下所示。

```python
import torch

from PIL import Image
from torchvision.transforms import v2


def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    # 注意: 此处需要导入 FirstCNN 类
    model = FirstCNN()
    model.load_state_dict(torch.load('best_cifar10_model.pth', map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    image_transform = v2.Compose([
        v2.Resize((32, 32)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ])
    raw_image = Image.open('image_test1.png').convert('RGB')
    img_tensor = image_transform(raw_image).unsqueeze(0).to(device)
    
    cifar10_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

    with torch.inference_mode():
        outputs = model(img_tensor)
        probabilities = outputs.softmax(dim=1)
        confidence, predicted_idx = probabilities.max(dim=1)
        print(f'Result: {cifar10_classes[predicted_idx]}, Confidence: {confidence.item():.2%}')


if __name__ == '__main__':
    main()
```

输出：

```
Result: dog, Confidence: 95.40%
```

## 9. 经验分享与总结

在计算机视觉（CV）的发展史中，经典的分类 CNN 模型不仅刷新了 ImageNet 的纪录，更是奠定了现代深度学习底层架构（如残差连接、分组卷积、注意力机制）的基石，如下表所示。

| 年代 | **名称**                         | 参数量 | ImageNet成绩 | 核心优缺点    | 历史地位（工程启示）                                 |
| ------------ | ------------------------------------ | -------------- | ------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 2012     | **AlexNet**                          | ~61 M          | ~57.0%                          | 首次验证了 GPU 加速 + 深度 CNN 的毁天灭地威力；引入 Dropout 和 ReLU 激活函数。但参数量巨大且集中在全连接层，结构较粗糙，计算效率低下 | 深度学习元纪元的开端，直接把当年视觉领域的传统算法（SIFT等）打入历史 |
| 2014     | **VGGNet**                | ~138 M         | ~71.5%                          | 架构极其纯粹优雅，全网锁死 $\small{3 \times 3}$ 小卷积核和 $\small{2 \times 2}$ 最大池化，模块化堆叠。但内存占用极高，前向传播非常吃显存 | 证明了网络越深，特征提取能力越强的直观真理 |
| 2014     | **GoogLeNet**      | ~7 M           | ~69.8%                          | 引入 Inception 模块（多尺度并行卷积）；参数量仅为 VGG 的 1/20，极其轻量高效。 | 首次探索了非线性拓扑结构与网络宽度的可能性，引入了 $\small{1 \times 1}$ 卷积进行降维。 |
| 2015     | **ResNet**             | ~25.6 M        | ~76.2% | 史诗级发明 残差连接（Skip Connection），彻底解决了网络加深时的“梯度消失/退化”绝症 | 现代深度学习的第一分水岭，残差连接至今仍是 Transformer 架构、扩散模型的绝对核心底层 |
| 2016     | **DenseNet**        | ~8 M           | ~75.0%                          | 特征极致复用（Dense Block 全连接），每一层都强行拼接之前所有层的特征图，参数利用率拉满。由于在内存中需要频繁执行 `torch.cat` 拼接操作，导致极其消耗显存 | 将“特征复用”推向了极端的艺术，适合小样本、医疗影像等特征稀缺的数据集 |
| 2017     | **MobileNet**    | ~3.5 M  | ~72.0%                   | 引入深度可分离卷积（Depthwise Separable Conv），将计算量斩断 8 到 9 倍；极其适合手机等边缘端。 | 移动端/嵌入式 CV 的开山鼻祖，彻底打破了“深度学习只能跑在服务器上”的硬件神话 |
| 2017     | **ResNeXt**           | ~25 M          | ~77.8%                          | 提出 分组卷积（Group Convolution）与基数（Cardinality）概念，用相同的参数量碾压标准 ResNet | 完美融合了 GoogLeNet 的多分支思想与 ResNet 的残差结构，是至今工业界最爱魔改的 Backbone 之一 |
| 2017     | **SENet**           | ~28 M          | ~77.7%                          | 视觉注意力机制先驱，引入 Squeeze-and-Excitation 模块，让网络自动学习不同特征通道的重要程度 | ImageNet 竞赛的收官之作（最后一届冠军），开启了计算机视觉领域的“注意力机制”热潮 |
| 2019     | **EfficientNet** | ~5.3 M         | ~77.1%      | 独创混合缩放定律（Compound Scaling）成比例、优雅地同时缩放网络的深度、宽度和输入分辨率。训练过程对超参数极其敏感，高度依赖强化学习。 | 靠数学建模和神经网络架构搜索（NAS） 降维打击人工设计网络的典范，常年霸占各种 Kaggle 竞赛榜单 |
| 2022     | **ConvNeXt**       | ~28 M          | ~82.1%                          | 纯 CNN 架构，全盘吸收 ViT（Vision Transformer）的设计思想与微观训练技巧。 | 证明了 CNN 只要换上现代化的训练流水线，依然能打 |

大家如果对上述的 CNN 模型有兴趣，可以去了解它们的工作原理和网络结构，相信一定会大有收获。当然，PyTorch 中对上面的CNN 模型也有封装，你可以在 `torchvision.models` 中找到对应的类，你甚至可以直接使用它们的权重（开箱即用）或者通过微调来适配自己的数据集。下面的代码展示了如何开箱即用 ResNet50 的参数。

```python
import torch

from PIL import Image
from torchvision import models
from torchvision.transforms import v2

# 加载强大的预训练模型（ResNet50）
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
categories = models.ResNet50_Weights.DEFAULT.meta['categories']
model.eval()

image_transform = v2.Compose([
    v2.Resize((224, 224)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
raw_image = Image.open('image_test4.png').convert('RGB')
im_tensor = image_transform(raw_image).unsqueeze(0)

# 直接开始推理（没有额外的训练微调）
with torch.inference_mode():
    outputs = model(im_tensor)
    probabilities = outputs.softmax(dim=1)
    confidence, predicted_idx = probabilities.max(dim=1)
    print(f'Result: {categories[predicted_idx]}, Confidence: {confidence.item():.2%}')
```

如果要使用自己的数据集对模型进行微调，代码如下所示。

```python
import torch
import torch.nn as nn
import torchvision

from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms import v2

# 加载强大的预训练模型（ResNet50）
model = resnet50(weights=ResNet50_Weights.DEFAULT)
# 获取最后一层全连接层（FC）输入端的特征
in_features = model.fc.in_features
# 强行把全连接层替换成适配10分类的新Linear
model.fc = nn.Linear(in_features, 10)

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
model = model.to(device)

train_transform = v2.Compose([
    v2.Resize((224, 224)),
    v2.RandomHorizontalFlip(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 自定义训练数据目录结构
# my_dataset/
# ├── train/
# │   ├── cat/
# │   │   ├── 001.jpg
# │   │   └── 002.jpg
# │   └── dog/
# │       ├── 001.jpg
# │       └── 002.jpg
train_dataset = torchvision.datasets.ImageFolder(root='/my_dataset/train', transform=train_transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)

criterion = nn.CrossEntropyLoss()
# 经验: 微调的节学习率（lr）必须要设置得非常小, 否则会破坏之前的训练成果!!!
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)

# 经验: 微调通常收敛极快, 不需要动辄练上百轮的训练, 几轮下来精度就很棒了!!!
EPOCHS = 4
for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    print(f'\nEpoch {epoch + 1} 结束!')
    print(f'平均 Loss: {running_loss / total:.4f}, Top-1 准确率: {correct / total:.2%}')

# 保存微调后的模型参数
torch.save(model.state_dict(), 'resnet50_custom_classifier.pth')
print('模型微调已完成!!!')
```

这里顺便提一下，将来的工业级项目开发中，如果你想要使用的模型 `torchvision` 中并不存在（例如有些发表不到三个月的 SOTA 模型官方没收录），这个时候可以考虑视觉圈民间的终极武器 `timm` 库（Torch Image Models）。

安装：

```bash
pip install timm
```

使用：

```python
import timm

model = timm.create_model('seresnet50', pretrained=True, num_classes=10)
```

到此为止，我们希望大家对卷积神经网络有了初步的认知，大家可以看看是否能够回答下面的面试问题。

1. **为什么不用 MLP 卷图像？**

    答：主要原因有两个：① 参数量会发生爆炸增长；② MLP 无法捕捉空间几何规律。

2. **CNN 的两大法宝是什么？**

    答：① 局部连接（Locality）捕捉空间局域特征；② 权重共享（Weight Sharing）实现参数量与输入分辨率的全面解耦。

3. **多通道是怎么流动的？** 

    答：卷积核的深度（通道数）必须对齐输入的通道数；输出特征图的通道数，由你部署了多少个独立的卷积核决定。

4. **池化解决了什么问题？** 

    答：通过粗粒度的下采样，过滤掉对象微小移动带来的噪点，为网络注入平移鲁棒性。

5. **数据增强的核心原则是什么？** 

    答：用人类先验数据伪造手段抑制网络死记硬背，但绝不能破坏或混淆原始标签的语义。
