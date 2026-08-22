# day05-06_深度学习与PyTorch入门

## 1. 什么是深度学习

深度学习（Deep Learning）是人工智能领域中最核心、最重要的技术之一，如下图所示。我们熟悉的大模型、ChatGPT、自动驾驶、人脸识别、AI 绘画、语音助手等，几乎全部建立在深度学习的基础之上。

<img src="assets/ai_ml_dl.png">

1. 人工智能（AI）的目标是让机器具备类似人类的智能行为。
2. 机器学习（Machine Learning）强调让机器从数据中自动学习规律。
3. 深度学习（Deep Learning）使用多层神经网络自动学习复杂特征和模式。

简单来说，**深度学习的本质就是使用深度神经网络模型**，让机器自动从海量数据中学习规律。这里的“深度”指的是神经网络模型的层次很多（如：64层、128层），这里的“学习”并不是像人类一样阅读和理解，而是**不断调整参数，使模型输出越来越接近真实答案**。例如我们给模型大量标记过的图片来训练它识别猫和狗，模型一开始完全不知道什么是猫什么是狗，但是模型会不断地**预测**、**计算误差**、**调整参数**、**再预测**。经过大量训练后，模型会学习到拥有哪些特征的更接近猫，拥有哪些特征的更接近狗，这就是所谓的学习。

我们再来简单的说一下神经网络模型，神经网络是一种受人脑神经元启发而设计的数学模型。人脑中，神经元彼此连接，信息不断传递，神经网络模仿了这种结构，但它的本质是大量的数学运算（尤其是矩阵乘法运算，GPU 擅长并行矩阵乘法运算），其公式如下所示。
$$
\mathbf{y} = f(W\mathbf{x} + \mathbf{b})
$$
其中，$\mathbf{x}$ 和 $\mathbf{y}$ 分别是输入向量和输出向量，$W$ 是权重（模型从数据中学到的核心规律），$\mathbf{b}$ 是偏置项（对运算结果进行平移微调），$f$ 是激活函数（引入非线性因素，解决复杂非线性问题）。

深度学习之所以强大，最关键的一点是它能**自动学习和提取特征**，实现“端到端”的学习（中间过程是黑盒子不需要人工干预），而传统的机器学习需要花大量的时间做特征工程，而这个过程又非常依赖于主观经验和统计思维。神经网络模型其实并不是新鲜玩意，深度学习为什么在近十多年突然爆发，主要有三个原因：**数据爆炸**（大数据）、**算力飞升**（GPU/TPU）、**算法突破**（CNN、RNN、Transformer 等）。当然，任何时候算法的地位都是举足轻重的，大家可以想一下，Transformer 架构的出现是不是改变了整个 AI 行业。下面的表格对比了深度学习和传统机器学习的差别。

| 维度         | 机器学习                                                     | 深度学习                                                     |
| ------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **数据依赖** | 小样本表现较好，数据量达到一定瓶颈后效果边际递减。           | 数据量越大、模型越深，效果越好（无上限）。                   |
| **特征工程** | 非常重要，需要专家手动提取和选择特征。                       | 自动提取，神经网络通过多层堆叠，自底向上自动组合出高阶特征。 |
| **算力需求** | CPU 即可胜任，几分钟到几小时内完成训练。                     | 极度依赖 GPU/TPU，有的训练需要数天甚至数月。                 |
| **可解释性** | 决策树、线性回归等模型的逻辑清晰，易于向业务方解释（白盒），可解释性高。 | 数亿到千亿参数交织，很难精准解释某个输出的物理意义，可解释性低。 |
| **适用场景** | 表格数据（Excel 结构化数据）、风控信用评分、客户流失预测等。 | 非结构化数据（图像、视频、语音、自然语言文本、大语言模型）。 |

> **经验**：如果你的样本只有几千条，千万别盲目上深度学习，传统机器学习（如 XGBoost、LightGBM）的效果通常会碾压深度学习。深度学习必须考虑硬件成本，如何进行多卡分布式训练、混合精度训练是必备技能。深度学习由于是“黑盒”，通常需要结合 SHAP 等可解释性工具来评估。实际工作中，不建议从头开始训练模型，通常都是“预训练+微调”或者“迁移学习”。

## 2. PyTorch环境安装

PyTorch 的初始版本由 Adam Paszke、Sam Gross、Soumith Chintala 等人牵头开发，由 Facebook 赞助。2017 年 1 月，Facebook 人工智能研究院（FAIR）团队在 GitHub 上开源了 [PyTorch](https://github.com/pytorch/pytorch)，它是一个简洁且高效快速的深度学习框架。目前，PyTorch 在学术界和工业界都得到了欢迎和认可。

> **说明**：目前全球工业界和学术界已经高度垄断，深度学习基本只需关注以下几个由大厂主导的最流行框架：
>
> 1. PyTorch（Meta / 开源社区）
>
>     - **地位**：目前学术界绝对的王者，且在大模型（LLM）和生成式 AI 时代已经成为工业界事实上的首选标准。
>
>     - **特点**：采用动态计算图。编写 PyTorch 代码就像写原生 Python 交互一样自然，报错信息直观。
>
>     - **生态**：拥有无敌的生态圈。例如 Hugging Face（Transformers 库）基本完全基于 PyTorch 驱动。
>
>     - **适用**：大语言模型（LLM）微调、计算机视觉（CV）、自然语言处理（NLP）研发及快速落地。
>
> 2. TensorFlow & Keras（Google）
>
>     - **地位**：老牌工业级霸主。虽然在学术界和大模型领域被 PyTorch 抢了风头，但在传统企业、移动端/边缘出海设备、广告推荐系统的工业流水线中，依然根基深厚。
>
>     - **特点**：早期采用静态计算图（2.0 后也支持动态，并深度集成了高层 API Keras）。它的核心优势在于工程化能力极强。
>
>     - **生态**：拥有完美的生产部署工具链。例如 TFX（端到端流水线）、TensorFlow Serving（高性能模型服务器）、TensorFlow Lite（手机/IoT 设备端部署）。
>
>     - **适用**：大型企业成熟的工业流水线部署、移动端/嵌入式设备 AI 落地。
>
> 3. JAX（Google）
>
>     - **地位**：后起之秀，高性能计算的“高精尖”武器。
>
>     - **特点**：它严格来说不是一个纯粹的深度学习框架，而是一个结合了 Autograd（自动求导）和 XLA（加速线性代数编译器）的高性能数值计算库。它遵循函数式编程范式，速度极快。
>
>     - **生态**：Google 的很多顶级大模型（如 Gemini 的部分组件）和顶尖 AI 实验室（如 DeepMind）在超大规模并行训练时会重度使用基于 JAX 及其上层库 Flax。
>
>     - **适用**：超大规模分布式训练、科学计算、对极致性能有追求的前沿 AI 研究。

### 2.1 安装

如果有 NVIDIA 的显卡，安装前可以先检查驱动版本，可以在 NVIDIA 控制面板上查看，也可以使用命令如下。

```bash
nvidia-smi
```

如果需要升级驱动，可以从下面的[官方网站](https://www.nvidia.cn/drivers/)上下载并安装。

<img src="assets/download_nvidia_driver.png" style="zoom:30%;">

首先还是创建虚拟环境，然后通过 conda 或者 pip 包管理工具安装 PyTorch。

1. 使用 conda 安装。

    - CPU

        ```bash
        conda install pytorch torchvision torchaudio -c pytorch
        ```

    - GPU

        ```bash
        conda install pytorch torchvision torchaudio pytorch-cuda=12.8 -c pytorch -c nvidia
        ```

2. 使用 pip 安装。

    - CPU

        ```bash
        pip install torch torchvision torchaudio
        ```

    - GPU

        ```bash
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
        ```

> **说明**：如果使用苹果 M 系列的芯片，安装方式跟 CPU 一致。

### 2.2 验证

安装后，可以通过下面的命令确认是否安装成功。

```bash
conda list
```

> **说明**：如果选择 GPU 的安装方式，上面的命令执行后会看到多个以 nvidia-cu 开头的包。

当然，我们也可以通过下面的代码进行确认，同时检查 CUDA 是否可用。

```python
import torch

print(torch.__version__)
```

检查 CUDA 是否可用以及 cuDNN 的版本。

```python
print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0))
print(torch.backends.cudnn.version())
```

使用苹果 M 系列芯片的，可以检查 MPS 是否可用。

```python
print(torch.backends.mps.is_available())
print(torch.backends.mps.is_built())
```

稍后，我们可以通过下面的代码来选择执行代码的设备。

```python
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
```

或者

```python
device = torch.device(
    'cuda' if torch.cuda.is_available() else
    'mps' if torch.backends.mps.is_available() else 
    'cpu'
)
```

### 2.3 重点

**PyTorch 和 CUDA 版本需要兼容**；对于 NVIDIA 驱动而言，驱动版本需要满足 PyTorch 所使用 CUDA Runtime 的最低要求。简单的说，PyTorch 使用的 CUDA 版本 ≤ NVIDIA 驱动支持的 CUDA 版本（你用 `nvidia-smi` 查看到的版本信息）。PyTorch 支持 MPS，但是要记住 MPS 不等于完全等价于 CUDA（可能遇到 **NotImplementedError** 运行时错误或者 **falling back to CPU** 警告），CUDA 对 PyTorch 算子的支持更完整。Windows 系统上安装 PyTorch 还有可能还需要打一些补丁包（如：Visual C++ Redistributable）。如果暂时搞不定这些问题，可以统一使用 CPU 版本，我们后面的案例基本上也能在 CPU 上跑，只是性能会稍微糟糕一些。

## 3. 创建和使用张量

张量（Tensor）是 PyTorch 中最为重要的数据类型，它的本质就是一个多维数组，类似于 NumPy 中的 ndarray 类型。你可以用它表示标量、向量（一维张量）、矩阵（二维张量）、时间序列、灰度图（三维张量）或更高维的数组，与此同时，它还承载了深度学习所需的两大核心超能力：**GPU 加速**与**自动求导**。

<img src="assets/tensors.png">

下表对 ndarray 和 Tensor 进行了简单的对比。

| **特性**     | ndarray                                           | Tensor                                              |
| ------------ | ------------------------------------------------- | --------------------------------------------------- |
| **诞生初衷** | 通用科学计算与数据分析                            | 深度学习、神经网络训练与推理                        |
| **硬件支持** | 仅支持 CPU（默认不支持 GPU 加速）                 | 完美支持 CPU、GPU、TPU 等                           |
| **自动求导** | 不支持（计算梯度需要手动写反向传播数学公式）      | 原生支持（通过`requires_grad=True`追踪计算图）      |
| **生态定位** | Python 科学计算栈的底层（pandas、scikit-learn等） | PyTorch 生态圈的底层（torchvision、transformers等） |

### 3.1 创建

我们可以使用下面的方式来创建 Tensor 对象。

```python
t1 = torch.tensor([1.1, 2.2, 3.3])
t2 = torch.tensor([[1, 2, 3], [4, 5, 6]])
t3 = torch.zeros((3, 2))
t4 = torch.zeros_like(t2)
t5 = torch.ones((3, 2))
t6 = torch.empty((3, 2))
t7 = torch.eye(5)
t8 = torch.arange(1, 10, 2)
t9 = torch.linspace(-1, 1, 21)
t10 = torch.rand(5, 3)
t11 = torch.randn(5, 3)
t12 = torch.randint(60, 101, (5, 3))
```

创建 Tensor 时，有三个关键的隐藏参数，这个三个参数是 Tensor 的灵魂。

1. `dtype`：数据类型，例如：`torch.float32`、`torch.float16`、`torch.int64`。
2. `device`：计算设备，默认是 CPU，如果在创建时就要放到显存里，需要指定该参数。如果创建张量时没有把张量放入显存，稍后可以通过`to`方法来完成该操作，但是会产生额外的性能开销。
3. `requires_grad`：是否需要梯度，如果这个 Tensor 是你要训练的参数，该参数必须设置为 True。

### 3.2 类型

PyTorch 提供了丰富的 CPU 和 GPU 对应的张量类型。我们最常用的是浮点型和整型，有的时候也会使用布尔型，如下表所示。

| 数据类型                             | 含义            | 大小   | **典型应用场景与避坑指南**                                   |
| ------------------------------------ | --------------- | ------ | ------------------------------------------------------------ |
| **`torch.float32`** (`torch.float`)  | 单精度浮点数    | 4 字节 | **默认浮点类型**。绝大多数网络权重、输入数据的标准格式。精度与速度的最佳平衡点。 |
| **`torch.float16`** (`torch.half`)   | 半精度浮点数    | 2 字节 | **混合精度训练（AMP）的主力**。显存减半，速度翻倍。由于动态范围小，直接训练容易遭遇**数值下溢（变成 0）**。 |
| **`torch.bfloat16`**                 | 大脑浮点数      | 2 字节 | **大模型训练标配**。虽然也是 16 位，但它的指数位与 float32 不同，不易溢出，比 float16 稳定得多，但需要现代 GPU（如 RTX 30/40/50 系列、A100/H100）支持。 |
| **`torch.float64`** (`torch.double`) | 双精度浮点数    | 8 字节 | **极少使用**（显存吞噬者且 GPU 计算极慢），OOM 风险！！！    |
| **`torch.int64`** (`torch.long`)     | 长整型          | 8 字节 | **索引、标签专用**。目标分类的标签（Label）、NLP 中的词向量索引（Token ID）、`nn.Embedding` 的输入，**必须**是 `int64`。 |
| **`torch.int32`** (`torch.int`)      | 标准整型        | 4 字节 | 几乎不怎么使用。                                             |
| **`torch.uint8`**                    | 无符号 8 位整型 | 1 字节 | 范围 0~255。常用于存储**原始灰度图像或 RGB 图像的像素值**（归一化之前的值）。 |
| **`torch.bool`**                     | 布尔型          | 1 字节 | **掩码（Mask）专用**。存储 `True/False`，常用于注意力机制（Attention）的 Padding Mask，或者通过条件表达式（如 `x > 0`）生成的比对矩阵。 |

> **说明**：可以通过 `torch.backends.mkldnn.is_available()` 判定你的硬件环境是否支持 `bfloat16` 类型。通常，RTX 30 以后基本都能支持，苹果 M2 以后都能支持，M1 不支持。

可以通过`dtype`属性了解张量的数据类型，如下所示。

```python
x = torch.randn(10)
print(x.dtype)
```

不同类型的张量在运算时会报错，转换类型有以下几种方式。

**方式一**：使用`to`方法。

```python
x = torch.arange(0, 10)
x = x.to(torch.float32)
```

**方式二**：使用类型方法。

```python
x = torch.randn(5, 3)
x_half = x.half()
x_long = x.long()
x_bool = x.bool()
```

**方式三**：使用`type`方法。

```python
x = torch.arange(0, 10)
x = x.type(torch.bfloat16)
```

**面试题**：为什么大模型都在用 `bfloat16`（BF16）而不是 `float16`（FP16）?

答：**FP16 的痛点**：FP16 的阶码（指数位）比较短，它能表示的最大数值只有 `65504`。在大模型训练中，梯度很容易超过这个范围导致 `NaN`（数值溢出），必须配合复杂的 `GradScaler`（梯度缩放）使用。**BF16 的改进**：Google 提出的 `bfloat16` 牺牲了精度（尾数位），把指数位做得和 `float32` 一模一样。这意味着 **BF16 拥有和 FP16 相同的内存占用（16位），却拥有和 FP32 完全相同的数值范围**。大模型训练时可以直接平替 FP32，基本不会发生突发的 `NaN`（上溢出）。

### 3.3 属性

张量有很多的属性，封装了用于设备调度、内存管理、动态计算图追踪等相关内容，有很多属性跟 ndarray 高度相似，可以通过 Tensor 对象的属性或方法来获取这些信息。

```python
x = torch.randn(3, 256, 256)
print(x.dtype)            # 数据类型
print(x.shape)            # 形状
print(x.size())
print(x.ndim)             # 维度数
print(x.numel())          # 元素个数
print(x.device)           # 计算设备
print(x.is_cuda)          # 是否在显存中
print(x.requires_grad)    # 是否追踪梯度
print(x.grad)             # 梯度值
print(x.is_leaf)          # 是否叶子节点（梯度在反向传播后会被保留）
print(x.is_contiguous())  # 内存是否连续
```

### 3.4 运算

1. 索引运算

    ```python
    x = torch.arange(24).reshape(4, 6)
    print(x[1:3, 2:])
    print(x[..., :3])
    print(x[[0, 3]])
    print(x[[1, 2], [3, 5]])
    print(x[x >= 10])
    print(x[None, :, :])  # 扩展
    ```

    > **注意**：切片索引、扩展操作与原张量共享内存，效率极高，不占用新的显存；布尔索引、花式索引会创建副本，有性能开销，但是相对更加安全，修改操作不影响原张量的数据。

    上面的索引运算类似于 NumPy 中的操作，大家并不陌生。在复杂的神经网络模型中，我们可能需要用一个动态变化的 Tensor 作为索引去提取数据，而且要求 GPU 硬件加速。为了解决这个问题，PyTorch 中提供了两个函数：`gather`和`scatter`，我们先来看看 `gather` 函数的用法，它负责把分散的数据收集起来，相当于我给你一张地址清单（index），你帮我把这些地方的数据取出来凑在一起。

    例子：

    ```python
    x1 = torch.arange(24).reshape(4, 6)
    labels = torch.tensor([[1], [3], [5]])
    result = torch.gather(x1, dim=1, index=labels)
    print(x1)
    print(result)
    ```

    输出：

    ```
    tensor([[ 0,  1,  2,  3,  4,  5],
            [ 6,  7,  8,  9, 10, 11],
            [12, 13, 14, 15, 16, 17],
            [18, 19, 20, 21, 22, 23]])
    tensor([[1],
            [9],
            [17]])
    ```

    例子：

    ```python
    x1 = torch.arange(24).reshape(4, 6)
    labels = torch.tensor([[1, 3, 5], [0, 2, 4]])
    result = torch.gather(x1, dim=1, index=labels)
    print(x1)
    print(result)
    ```

    输出：

    ```
    tensor([[ 0,  1,  2,  3,  4,  5],
            [ 6,  7,  8,  9, 10, 11],
            [12, 13, 14, 15, 16, 17],
            [18, 19, 20, 21, 22, 23]])
    tensor([[1, 3, 5],
            [6, 8, 10]])
    ```

    例子：

    ```python
    x1 = torch.arange(24).reshape(4, 6)
    labels = torch.tensor([[1, 3]])
    result = torch.gather(x1, dim=1, index=labels)
    print(x1)
    print(result)
    ```

    输出：

    ```
    tensor([[ 0,  1,  2,  3,  4,  5],
            [ 6,  7,  8,  9, 10, 11],
            [12, 13, 14, 15, 16, 17],
            [18, 19, 20, 21, 22, 23]])
    tensor([[6, 19]])
    ```

    `gather` 的应用场景如下所示。

    ```python
    import torch
    
    # 1. 模型的预测概率（2张图片，每张图有3个类别（猫、狗、猪）的概率）
    probs = torch.tensor([
        [0.1, 0.7, 0.2],
        [0.6, 0.1, 0.3],
    ])
    
    # 2. 真实的标签
    labels = torch.tensor([1, 2]).reshape(-1, 1)
    # 3. 收集正确类别的概率（在列维度 dim=1 上收集）
    target_probs = torch.gather(probs, dim=1, index=labels)
    print(target_probs)  # ???
    ```
    
    再来看看 `scatter`，它负责把数据分发到各个地方，相当于我给你一个或多个值（value / src）和一张投放位置清单（index），你把数据放进一个大容器里。
    
    ```python
    x2 = torch.zeros(4, 6)
    labels = torch.tensor([[1], [3], [5], [4]])
    result = torch.scatter(x2, dim=1, index=labels, value=1.0)
    # srcs = torch.tensor([[5.5], [6.6], [7.7], [8.8]])
    # result = torch.scatter(x2, dim=1, index=labels, src=srcs)
    print(result)
    print(result[..., 1:])
    ```
    
    输出：
    
    ```
    tensor([[0., 1., 0., 0., 0., 0.],
            [0., 0., 0., 1., 0., 0.],
            [0., 0., 0., 0., 0., 1.],
            [0., 0., 0., 0., 1., 0.]])
    tensor([[1., 0., 0., 0., 0.],
            [0., 0., 1., 0., 0.],
            [0., 0., 0., 0., 1.],
            [0., 0., 0., 1., 0.]])    
    ```
    
    > **说明**：大家看看上面的操作是不是相当于把数字标签处理成了独热编码（One-Hot），后续的切片是不是相当于 drop first 操作。
    
2. 算术运算

    ```python
    a = torch.tensor([11, 22, 33], dtype=torch.float32)
    b = torch.tensor([2, 3, 4], dtype=torch.float32)
    print(a + b)
    print(a - b)
    print(a * b)
    print(a / b)
    print(a // b)
    print(a ** b)
    print(a % b)
    ```

    > **提示**：上面的运算也可以换成方法调用，分别是`add`、`sub`、`mul`、`div`、`floor_divide`、`pow`、`remainder`，这些的运算并不会改变 a 和 b。其中，求余数也可以使用`fmod`方法，但`fmod`和`remainder`正负号逻辑不同，一个遵循 C++ 求模规则，一个遵循 Python 求模规则。
    >
    > **建议**：在生成对抗网络（GAN）的周期性步数或索引循环计算中，要使用`remainder`或`%`来避免出现负数，这种方式也更符合 Python 开发者的直觉。

3. 原地操作

    ```python
    a.add_(b)
    print(a)  # tensor([13., 25., 37.])
    a.sub_(b)
    print(a)  # tensor([11., 22., 33.])
    a.mul_(b)
    print(a)  # tensor([ 22.,  66., 132.])
    a.div_(b)
    print(a)  # tensor([11., 22., 33.])
    a.floor_divide_(b)
    print(a)  # tensor([5., 7., 8.])
    a.pow_(b)
    print(a)  # tensor([  25.,  343., 4096.])
    a.remainder_(b)
    print(a)  # tensor([1., 1., 0.])
    ```

    > **说明**：上面的运算直接修改原张量的数据，不开辟新的显存空间，在显存比较紧张的时候可以节省空间。

4. 矩阵乘法

    - 普通矩阵乘法

        <img src="assets/matrix_mul.png">

        ```python
        a = torch.tensor([[1, 2], [-1, 3], [4, -2], [5, -3]])
        b = torch.tensor([[3, 1, 2], [2, 1, -4]])
        # matrix multiply
        print(torch.mm(a, b))
        print(a @ b)
        ```

    - 批矩阵乘法

        > **说明**：相当于是多个矩阵同时做矩阵乘法，输入两个三维张量，两个张量的第一个维度必须完全一致（Batch 大小相同）。这种操作在 Transformer 中计算 Self-Attention 时（$Q \times K^{T}$）会用到。

        ```python
        Q = torch.randn(32, 12, 64)
        K_T = torch.randn(32, 64, 12)
        print(torch.bmm(Q, K_T))
        ```

    - 通用高维矩阵乘法：`torch.matmul()`。这个函数比`mm`和`bmm`更加聪明，如果输入高维矩阵，它会自动将前面的维度视为 Batch 维度，在最后的两个维度进行标准的矩阵乘法运算。

    - 向量内积和外积：`torch.inner(u, v)`和`torch.outer(u, v)`。

        ```python
        # 用户的观影偏好（喜剧片、推理片、言情片、恐怖片）
        user_embedding = torch.tensor([0.9, 0.8, 0.1, 0.2])
        
        # 三部不同的电影的属性特征
        movie_embedding = torch.tensor([
            [0.8, 0.6, 0.3, 0.0],
            [0.9, 0.1, 0.8, 0.2],
            [0.5, 0.9, 0.0, 0.3],
        ])
        
        scores = torch.inner(user_embedding, movie_embedding)
        user_norm = torch.linalg.norm(user_embedding)
        movie_norms = torch.linalg.norm(movie_embedding, dim=1)
        similarities = scores / (user_norm * movie_norms)
        print(similarities)
        ```

5. 统计归约

    ```python
    x = torch.randint(60, 101, (5, 3), dtype=torch.float32)
    # 求算术平均
    print(x.mean().round(decimals=1))
    print(x.mean(dim=0))
    print(x.mean(dim=1))
    # 找最大
    print(x.max())
    values, indices = x.max(dim=0)
    print(values)
    print(indices)
    # 求样本方差
    print(x.var())
    print(x.var(dim=0))
    print(x.var(dim=1))
    ```

6. 比较逻辑

    ```python
    x = torch.tensor([3, 5, 8, 2, 6])
    mask1 = x >= 5
    mask2 = x % 2 == 0
    mask3 = mask1 & mask2
    mask4 = ~mask3 | mask3
    mask5 = ~mask3 & mask3
    print(mask1)             # tensor([False,  True,  True, False,  True])
    print(mask2)             # tensor([False, False,  True,  True,  True])
    print(mask3)             # tensor([False, False, True, False, True])
    print(torch.all(mask1))  # tensor(False)
    print(torch.all(mask4))  # tensor(True)
    print(torch.any(mask2))  # tensor(True)
    print(torch.any(mask5))  # tensor(False)
    print(x[mask3])          # tensor([8, 6])
    ```

7. 排序头部值

    ```python
    x = torch.tensor([35, 12, 49, 77, 68, 52])
    # 排序
    values, indices = torch.sort(x)
    print(values)      # tensor([12, 35, 49, 52, 68, 77])
    print(x[indices])  # tensor([12, 35, 49, 52, 68, 77])
    # 头部值
    values, indices = torch.topk(x, 3)
    print(values)      # tensor([77, 68, 52])
    print(x[indices])  # tensor([77, 68, 52])
    ```

8. 选择替换

    在 GPU 上跑代码时，**绝对要避免使用 Python 的循环和分支结构**，因为那会让并行算力瞬间退化成单核串行。`torch.where` 就是为了在 GPU 上进行高并发条件分支而生的。举个例子，在目标检测或 NLP 中，我们经常需要把不满足条件的分数直接归零，或者将无效的 Padding 填为 -10000（防止其参与 Softmax 计算），这种情况下，`torch.where(condition, x, y)`函数就派上用场了。

    ```python
    logits = torch.tensor([[-1.5, 2.0, -0.5],
                           [ 3.1, -4.2, 0.0]])
    activated = torch.where(logits > 0, logits, torch.tensor(0.0))
    print(activated)
    ```

    输出：

    ```
    tensor([[0.0000, 2.0000, 0.0000],
            [3.1000, 0.0000, 0.0000]])
    ```

### 3.5 变形

在 PyTorch 中，张量变形是调整数据维度、适配神经网络模型不同层输入（如卷积层到全连接层、Transformer 的多头注意力拆分）的核心操作。

1. `tensor.view(*shape)`：改变形状，零拷贝，只改变张量的逻辑视图，与原张量共享底层物理内存，效率极高，但是要求张量在内存中必须是连续的。如果张量之前经过`transpose()`或`permute()`操作，直接调用`view()`方法会引发运行时错误。

2. `tensor.reshape(*shape)`：安全版本的`view()`，如果张量在内存中连续，它的行为跟`view()`完全一致；如果张量在内存中不连续，它会创建副本（在内存中连续）然后重塑形状。

    ```python
    x = torch.arange(12)
    y = x.view(3, 4)
    z = y.reshape(4, 3)
    print(y)
    print(z)
    ```

    如果执行下面的代码，你会发现x、y 和 z 对应的数据在内存中地址是完全相同的，这也印证了前面说到的零拷贝。

    ```python
    print(x.data_ptr())
    print(y.data_ptr())
    print(z.data_ptr())
    ```

3. `tensor.flatten()`：扁平化成一维，常用于卷积层输出的高维特征处理进入全连接层前的展平操作。

4. `tensor.t()`：适用于二维张量（矩阵），返回物理内存不连续的逻辑转置视图。

5. `tensor.permute(*dims)`：最强大的多维转置函数，可以调换多个维度的顺序。在计算机视觉中，PyTorch 要求图像格式是`[Batch, Channel, Height, Weight]`，而 Matplotlib 或 OpenCV 等库要求图像是`[Batch, Height, Weight, Channel]`格式，这种情况下就可以使用该方法进行转换。

    ```python
    import matplotlib.pyplot as plt
    
    img = torch.rand(3, 32, 32)
    plt.imshow(img.permute(1, 2, 0))
    plt.show()
    ```

6. `tensor.transpose(dim0, dim1)`：交换两个指定的维度。

7. `tensor.unsqueeze(dim)`：扩充维度，在指定的位置塞入一个大小为 1 的新维度。

8. `tensor.squeeze(dim)`：压缩维度，消除所有或指定的大小为 1 的维度。

    ```python
    batch_img = img.unsqueeze(0)
    print(batch_img.shape)     # torch.Size([1, 3, 32, 32])
    x = torch.randn(1, 3, 1, 5)
    print(x.squeeze().shape)   # torch.Size([3, 5])
    print(x.squeeze(0).shape)  # torch.Size([3, 1, 5])
    print(x.squeeze(1).shape)  # ???
    ```

9. `tensor.expand(*size)`：以广播的方式放大一个张量，只能放大等于 1 的维度。

    ```python
    x = torch.tensor([[1], [2]])
    y = x.expand(2, 4)
    print(y)
    ```

    输出：

    ```
    tensor([[1, 1, 1, 1],
            [2, 2, 2, 2]])
    ```

10. `tensor.repeat(*size)`：将每个维度按照指定的倍数进行复制扩展。

    ```python
    x = torch.tensor([1, 2])
    y = x.repeat(3, 4)
    print(y)
    ```

    输出：

    ```
    tensor([[1, 2, 1, 2, 1, 2, 1, 2],
            [1, 2, 1, 2, 1, 2, 1, 2],
            [1, 2, 1, 2, 1, 2, 1, 2]])
    ```

    > **提示**：在能触发广播机制或能用`expand()`的场景下，绝不应该使用`repeat()`，它会申请更多的显存，可能是潜在的性能杀手。 

### 3.6 转换

可以通过 `torch.from_numpy(ndarray)` 函数将 NumPy 的数组处理成张量，而且二者会共享内存，转换速度是常数级 $O(1)$，无论数组有多大，都是瞬间完成，极其节省内存。另一个函数 `torch.tensor(data)` 也可以将数组处理成张量，但转换时会在内存或显存中开辟一块全新的物理空间，并将数据复制过去（深拷贝）。转换后，两者没有任何血缘关系，修改互不影响。

```python
a1 = np.array([10.0, 20.0, 30.0], dtype='f4')
t1 = torch.from_numpy(a1)

# 修改数组元素对应的张量也会受影响
a1[0] = 99.0
print(t1)

# 查看两个对象对应的数据地址
print(a1.__array_interface__['data'][0])
print(t1.data_ptr())

a2 = np.array([10.0, 20.0, 30.0], dtype='f4')
t2 = torch.tensor(a2)

# 修改数组元素对应的张量不会受影响
a2[0] = 99.0
print(t2)
print(a2.__array_interface__['data'][0])
print(t2.data_ptr())
```

如果需要将张量处理成 NumPy 的数组，可以使用 `tensor.numpy()` 方法，这个操作相当于是`from_numpy()` 的逆操作，同样不复制数据，二者共享内存。如果想从张量转回数组且不想污染原来的张量，可以先调用 `.clone()` 创建一个副本，再调用 `.numpy()` 方法。

```python
t3 = torch.tensor([1, 2, 3])
a3 = t3.numpy()
a3[0] = 99
print(t3)
print(a3.__array_interface__['data'][0])
print(t3.data_ptr())
```

张量和数组互换的过程中有两个经典的坑，一个是**张量在 GPU 之上**，一个是**张量带有梯度追踪**。

1. NumPy 默认不支持 GPU。如果你的 Tensor 在显存里，直接调用 `.numpy()` 会直接崩掉。必须先用 `.cpu()` 将数据挪回内存，才能转成 NumPy 数组。

2. 如果一个张量正在参与动态计算图的梯度追踪（`requires_grad=True`），PyTorch 为了防止你破坏计算图的因果链，不允许你直接将其转为 NumPy。必须先调用 `.detach()` 斩断计算图，才能转换。

### 3.7 求导

数学中，导数（Derivative）的本质是为了解决一个核心问题，即**如何量化“瞬时”的变化**。设函数 $y = f(x)$ 在点 $x_0$ 的某个邻域内有定义。当自变量 $x$ 在 $x_0$ 处有一个增量 $\Delta x$ 时，函数相应的增量为 $\Delta y = f(x_0 + \Delta x) - f(x_0)$。如果当 $\Delta x \to 0$ 时，这两者比值的极限存在，那么这个极限值就称为函数 $f(x)$ 在点 $x_0$ 处的**导数**。记作 $f'(x_0)$ 或 $\frac{df}{dx}|_{x=x_0}$。

数学公式定义如下：
$$
f'(x_0) = \lim_{\Delta x \to 0} \frac{\Delta y}{\Delta x} = \lim_{\Delta x \to 0} \frac{f(x_0 + \Delta x) - f(x_0)}{\Delta x}
$$

> **提示**：导数不是一个普通的代数比值，而是一个**极限值**。它描述了函数在某一点上，因变量随自变量变化的敏感程度。

设函数 $y = f(x)$ 在点 $x_0$ 处可导。当自变量 $x$ 产生一个微小的变化量 $\Delta x$ 时，函数 $y$ 对应的**实际变化量**为：
$$
\Delta y = f(x_0 + \Delta x) - f(x_0)
$$
根据导数的定义，当 $\Delta x \to 0$ 时，$\frac{\Delta y}{\Delta x} \approx f'(x_0)$。如果我们把这个等式稍微变形，可以把实际变化量 $\Delta y$ 拆分为两部分：
$$
\Delta y = f'(x_0) \cdot \Delta x + o(\Delta x)
$$
这里的 $o(\Delta x)$ 是指比 $\Delta x$ 高阶的无穷小量（当 $\Delta x$ 极小时，这一项小到可以忽略不计）。于是，我们把其中与 $\Delta x$ 成正比的**线性主要部分**（即第一项），定义为函数在 $x_0$ 处的**微分**，记作 $dy$，有：
$$
dy = f'(x_0) \cdot \Delta x
$$
简单的说，**导数关注的是变化率**，**微分关注的是变化量**。下面的两种表格分别展示了常用初等函数的求导公式以及复合函数求导法则，希望对大家有所帮助。

<img src="assets/derivation.png">

<img src="assets/composite_function_derivation.png">

PyTorch 提供了一个核心引擎叫 **Autograd**（自动求导），它免去了我们手动推导和编写导数公式的麻烦。PyTorch 自动求导的核心机制可以概括为以下几点：

1. 计算图（Computational Graph）。当你创建一个张量（Tensor）并设置 `requires_grad=True` 时，PyTorch 开始像录像机一样记录该张量参与的所有数学运算。这些运算步骤会构建起一张有向无环图（DAG），叶子节点是输入参数，根节点是最终的输出。
2. 反向传播（Backpropagation）。当你在最终的输出张量上调用 `.backward()` 时，Autograd 引擎会沿着这张计算图**从后往前**依据微积分的**链式法则**自动计算梯度，并将结果存储在每个相关张量的 `.grad` 属性中。

下面我们看两个简单的例子。

例子1：
$$
f(x) = x^2 + 2x - 3 \\\\
f'(x) = 2x + 2
$$
例子2：
$$
f(x) = 1 - e^{-x} \\\\
f'(x) = e^{-x}
$$

```python
x = torch.tensor(2.0, requires_grad=True)
# forward
y = x * x + 2 * x - 3

# 调用 autograd 模块的 grad 函数求导
# print(torch.autograd.grad(outputs=y, inputs=x, create_graph=True)[0])

# 更为简单的做法（反向传播）
y.backward()
print(x.grad)  # tensor(6.)

# 清除之前计算的梯度
x.grad.zero_()

y = 1 - torch.exp(-x)
y.backward()
print(x.grad)  # tensor(0.1353)
```

 再看一个例子，大家自行计算权重和偏置项的导数分别是多少？

```python
# 模拟一个最简单的线性回归反向传播
w = torch.tensor([2.0], requires_grad=True)
b = torch.tensor([1.0], requires_grad=True)
x = torch.tensor([3.0])

# 前向传播
y = w * x + b

# 假设真实标签是 10，计算损失
loss = (10.0 - y) ** 2
# 反向传播（触发求导）
loss.backward()

print(w.grad)  # ???
print(b.grad)  # ???
```

> **提示1**：如果创建张量的时候没有指定 `requires_grad` 属性值为 `True`，可以通过张量的 `requires_grad_()` 方法就地修改张量的 `requires_grad `属性。

> **提示2**：如果 `y` 是一个包含多个元素的向量或矩阵（非标量），直接调用 `y.backward()` 会报错。此时你必须传入一个与 `y` 形状完全相同的权重张量 `gradient`（数学上称为雅可比矩阵的左乘向量），对其进行加权求和后再求导。这个值通过 `y.backward()` 方法的 `gradient` 参数进行指定。

> **提示3**：在深度学习中，有些场景（如模型评估、迁移学习特征提取）我们不希望计算梯度，因为追踪梯度会疯狂吞噬显存并拖慢速度。这个时候可以通过上下文管理器语法：`with torch.no_grad()` 进行阻断，在该上下文管理器包裹的代码块内，**所有运算都不会构建计算图，也不会追踪梯度**。

> **提示4**：开启了 `requires_grad=True` 的张量，千万不要对其使用下划线原地修改函数（如 `w.add_(1)`），这会直接破坏前向传播留在内存中的历史状态，导致 `.backward()` 运行时报出致命的运行时图结构损坏错误。

**面试题**：哪些张量可以访问它们的`grad`属性？

**答**：只有处于计算图最底层的叶子节点（如用户创建的权重 `W` 和 `b`）在反向传播后会保留 `.grad`。像 `loss`、`y` 这种通过中间计算产生的非叶子节点，它们的梯度在计算完毕后会被自动释放以节省显存。

## 4. 数据加载

如果要训练神经网络模型，数据加载与供给是第一步。如果说神经网络模型是一辆跑车，那么数据就是它的燃料，而 `DataLoader` 就是那根高并发、全自动的加油管。我们先来讨论一个问题，为什么不能使用 for 循环将数据喂给模型？

1. **无法并发读取**：Python 是单线程顺序读取数据的。当数据集很大（比如几百 GB 的图片）时，**GPU 算完一步后，必须死等 CPU 把下一张图片从硬盘读进内存**。此时 GPU 利用率极低，算力被严重浪费。
2. **内存容易爆炸**：如果一次性把整个数据集（几千万条数据）全部 `reshape` 并加载到显存里，普通的显卡会瞬间爆显存（OOM）。
3. **缺乏工业级数据洗牌**：无法优雅地打乱数据、分批次（Batch）供给，也无法处理最后剩余样本（Drop last）的逻辑。

`DataLoader` 就像一个精密的生产流水线调度员，它具有三大核心价值：

1. **分批供给（Batching）**：自动把上万条数据打包成一小批一小批（如每批 32 条），只有当前批次会被送入 GPU 暴算，极大地拯救了显存。
2. **多进程加速（Multi-process Loading）**：开启 `num_workers > 0` 时，它会启动多个子进程。当 GPU 正在计算当前 Batch 时，后台的 CPU 子进程已经在偷偷读取、解压并准备接下来的好几个 Batch 了，计算与 I/O 完美并行。
3. **数据洗牌 (Shuffling)**：每个 Epoch 自动对索引进行随机排列，打乱数据分布，防止模型产生局部记忆，确保训练的泛化性。

在 PyTorch 中，数据流的供给是由两个类协同完成的，缺一不可：

1. `Dataset`：数据集，它回答了“一共有多少条数据（`__len__`）？”以及“第 3 条数据长什么样（`__getitem__`）？”
2. `DataLoader`：数据加载器，它不关心数据的底层业务，它只负责从 `Dataset` 那里把零散的数据抠出来，打包成 Batch 交给模型。

我们先来看一个简单的例子，直接使用 `TensorDataset` 来构造数据集。

```python
from torch.utils.data import DataLoader, TensorDataset

x = torch.randn(128, 4)
y = torch.randint(0, 3, (128, ))

dataset = TensorDataset(x, y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)
for batch_x, batch_y in loader:
    print(f'{batch_x = }')
    print(f'{batch_y = }')
```

下面我们以鸢尾花数据集为例，看看如何来构造 `Dataset` 和 `DataLoader`。

```python
import torch
from sklearn.datasets import load_iris
from torch.utils.data import DataLoader, Dataset


class IrisDataset(Dataset):
  
    def __init__(self):
        super().__init__()
        iris = load_iris()
        self.X = torch.tensor(iris.data, dtype=torch.float32)
        self.y = torch.tensor(iris.target, dtype=torch.int64)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

      
if __name__ == '__main__':
    iris_dataset = IrisDataset()
    iris_loader = DataLoader(
        dataset=iris_dataset,   # 数据源
        batch_size=16,          # 每个 Batch 数据条数
        shuffle=True,           # 每个 Epoch 开始前自动打乱数据顺序
        num_workers=2,          # 开启几个子进程异步加载数据
        drop_last=False         # 最后剩下的数据是否丢弃
    )

    print(f"整个数据集共 {len(iris_dataset)} 条数据。")
    print(f"当 Batch_size=16 时，每个 Epoch 将会有 {len(iris_loader)} 次迭代。\n")

    for epoch in range(8):
        print(f"=== Epoch {epoch + 1} 开始 ===")
        for batch_idx, (batch_x, batch_y) in enumerate(iris_loader):
            print(f"\tStep {batch_idx}: 本批次特征形状 {batch_x.shape}, 标签形状 {batch_y.shape}")
            # 真实项目中循环中还有下面的动作
            # optimizer.zero_grad()
            # outputs = model(batch_x)
            # loss = criterion(outputs, batch_y)
            # loss.backward()
            # optimizer.step()
```

> **说明1**：创建 `DataLoader` 时，如果 `num_workers` 参数不是 0，因为要启动多进程，所以代码要放在 `if __name__ == '__main__'`中，否则创建子进程会报错。

> **说明2**：单卡或小数据集开发时，你可能感觉不到 `DataLoader` 的威力，甚至因为创建进程的开销，给你的体验还不如单进程模式；但在大模型、大图片等高并发、TB 级数据集的工业场景下，正是因为有了 `DataLoader` 的并发调度能力，昂贵的 GPU 芯片才不需要停下来干等，计算效率才能实现真正的最大化。

最后，我们再来说说 `DataLoader` 的重要参数，如下表所示。

| **参数名**      | **默认值** | **含义与调优方案**                                           |
| --------------- | ---------- | ------------------------------------------------------------ |
| `dataset`     | 无         | 必须传入的 `torch.utils.data.Dataset` 对象。                 |
| `batch_size`  | 1          | 每一批运送的样本数。**显存足够时，调大它可以让 GPU 矩阵并行度更高，训练更稳更快**。一般设置为 32、64、128、256。 |
| `shuffle`     | `False`    | 训练集**必须**设为 `True`，以打乱分布；验证集和测试集一般设为 `False`。 |
| `num_workers` | 0          | 异步加载数据的进程数。**生产环境中提升训练速度的绝杀参数**。一般根据服务器 CPU 核心数决定（如设为显卡数量的 4 倍，或者设为 4、8、16）。设为 0 代表只用主进程顺序读取。 |
| `pin_memory`  | `False`    | 如果显存充裕，且你的数据需要频繁从内存 `.cuda()` 拷到显卡上，**强烈建议设为 `True`**。它会把内存锁定在“锁页内存”中，数据传输速度会直接拉满。 |
| `drop_last`   | `False`    | 是否丢弃最后一个不够一个完整 Batch 的尾巴数据。如果是多卡分布式训练（DDP）或者 BatchNorm 层对 Batch 大小极度敏感，建议设为 `True`，防止最后那个很小的 Batch 导致梯度大幅抖动。 |

> **面试题**：DataLoader 的 pin_memory 是做什么的？
>
> `pin_memory=True` 会把 DataLoader 生成的 batch 放到页锁定内存（Pinned Memory）中。GPU 可以通过 DMA 直接从这块内存读取数据，避免从普通可分页内存到页锁定内存的额外复制，从而加速 CPU 到 GPU 的数据传输。通常需要与 `non_blocking=True` 配合使用，在 CUDA 训练场景下能提升数据加载和训练流水线的并行度，提高 GPU 利用率；CPU 训练时则没有意义。

这里，我们以学生刷题准备考试为例，再给大家讲讲 Dataset、Epoch、Batch Size、Iteration 这几个概念。

1. Dataset 是整个题库
    - 概念：训练模型所需的全部数据。
    - 类比：《五年高考三年模拟》，里面总共有 10000 道题。

2. Batch Size 是每次看几道题

    - 概念：模型在一次迭代中同时处理的样本容量。

    - 类比：你的大脑一次处理不了 10000 道题，所以你决定每次只看 100 道题，这里的 100 就是 Batch Size。

        **问题1**：为什么不一次只看 1 题？

        **问题2**：为什么不一次直接看 10000 题？ 

3. Iteration 是到书末尾翻看答案的次数
    - 概念：训练过程中反向传播更新模型参数的次数。
    - 类比：你每做完这 100 道题，就会翻到书末尾对一次答案，总结一下错题原因。如果你有 10000 道题，Batch Size 是 100，那么走完整个题库需要对 100 次答案。这 100 次对答案并反思的过程就是 100 个 Iteration。

4. Epoch 是把整个题库刷了几遍

    - 概念：整个数据集被模型完整处理过一次。

    - 类比：你把这 10000 道题从头到尾全部刷完了一遍，这叫完成了 1 个 Epoch。

        **问题3**：为什么要刷题要刷很多遍？

## 5. 实战演练

我们将鸢尾花数据集中花瓣的长度和宽度绘制成散点图，代码和运行效果如下所示。

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
petal_length, petal_width = X[:, 2], X[:, 3]
plt.scatter(petal_length, petal_width, marker='*')
plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.show()
```

输出：

<img src="assets/iris_petal_length_width.png" style="zoom:50%;">

从上图中不难看出，花瓣的长度和宽度存在正向线性相关性，如果我们想找出这个线性方程该怎么做呢？接下来，我们不借用任何现成的神经网络框架，只用原始的 Tensor 和刚才学到的自动求导，把一个线性方程训练出来，过程如下图所示。

<img src="assets/train_model.png">

```python
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_iris


class MyDataset(Dataset):
  
    def __init__(self):
        iris = load_iris()
        self.x = torch.tensor(iris.data[:, 2:3], dtype=torch.float32)  # 花瓣长度
        self.y = torch.tensor(iris.data[:, 3:4], dtype=torch.float32)  # 花瓣宽度
    
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ==========================================
# 1. 纯手写：获得DataLoader
# ==========================================
loader = DataLoader(MyDataset(), batch_size=16, shuffle=True)

# ==========================================
# 2. 纯手写：初始化参数（开启梯度追踪）- 拟合方程：y = w * x + b
# ==========================================
w = torch.randn(1, 1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

eta = 0.01  # 学习率

# ==========================================
# 3. 纯手写：训练迭代循环
# ==========================================
print("开始梯度下降优化...")
for epoch in range(8):
    total_loss = 0.0
    for batch_x, batch_y in loader:
        # Step1：前向传播（利用了张量乘法和广播机制）
        pred_y = w * batch_x + b
        # Step2：计算损失（纯张量计算获得均方误差）
        loss = torch.mean((pred_y - batch_y) ** 2)
        # Step3：自动求导（一键生成 w 和 b 的梯度）
        loss.backward()
        # Step4：更新权重（阻断计算图以便手动处理）
        with torch.no_grad():
            w -= eta * w.grad
            b -= eta * b.grad
            # 注意：必须手动清零梯度，否则下一次会累加
            w.grad.zero_()
            b.grad.zero_()
            
        total_loss += loss.item()
    print(f"Epoch {epoch + 1}, 平均损失 Loss: {total_loss / len(loader):.4f}")

# 输出最终结果
print(f"\n训练结束！得到的最终方程为: y = {w.item():.2f} * x + {b.item():.2f}")
```

> **思考1**：上面得到的最终方程可能并不是最优方程（损失的震荡），如果要得到最优方程，代码应该如何修改？

> **思考2**：今天我们自己用最原始的 Tensor 组合，手写了前向公式 $y = w \cdot x + b$、损失函数和两个反向传播公式（$w' = w - \eta \cdot \frac{\partial{L}}{\partial{w}}$、$b' = b - \eta \cdot \frac{\partial{L}}{\partial{b}}$）。 试想一下，如果神经网络有 100 层，我们难道要手写 100 个这样的公式吗？稍后，我们将引入 `nn.Module` 类来构建神经网络（参数管理、前向传播等）并利用 Autograd 引擎实现反向传播和参数更新，它们会把上面这一堆麻烦事，用寥寥几行代码全部自动化搞定！

## 6. 实操作业

有如下所示的特征和目标值，尝试训练一个模型，解决通过 X 预测 y 的问题（从 X 映射到 y）。

```python
import numpy as np
import matplotlib.pyplot as plt

X = np.linspace(0, 20, num=20000)
y = X + np.sin(X) * 2 + np.random.normal(size=X.shape)
plt.scatter(X, y)
plt.show()
```

期望：

<img src="assets/nonlinear_regression_fit.png">
