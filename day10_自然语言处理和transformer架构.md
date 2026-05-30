# day10_自然语言处理和transformer架构

自然语言处理（Natural Language Processing，NLP）是计算机科学和人工智能领域中的一个重要分支，旨在使计算机能够理解、生成和与人类语言进行交互。NLP 的应用场景广泛，包括文本分类、情感分析、机器翻译、语音识别、聊天机器人等。随着深度学习的迅猛发展，NLP 的研究也逐渐由传统的机器学习方法转向深度学习方法。经典的 NLP 方法依赖于特征工程和模型设计，而现代的深度学习方法则更多地依赖于数据驱动和自动特征学习。

## 1. NLP概述

### 1.1 什么是NLP

自然语言处理（Natural Language Processing，简称 NLP）是人工智能与语言学的交叉领域。简单来说，它是一门让计算机“听懂”、“读懂”并“学会使用”人类日常语言的文字与语音技术，如下图所示。它的核心目标是消除人机交互的语言障碍，让冰冷的计算机不再局限于执行固定的代码指令，而是能够像人类一样，理解文本背后的情绪、上下文的逻辑，甚至能进行写作、翻译和深度推理。

```mermaid
graph LR
    %% 样式定义
    classDef input fill:#e8f0fe,stroke:#4285f4,stroke-width:1.5px;
    classDef core fill:#e6f4ea,stroke:#34a853,stroke-width:1.5px;
    classDef output fill:#fef7e0,stroke:#fbbc05,stroke-width:1.5px;
    
    %% 节点
    subgraph A[1. 人类语言输入]
        In1[文本 / 语音]
    end

    subgraph B[2. NLP 核心技术层]
        direction TB
        B1["<b>NLU (自然语言理解)</b><br/>让机器'读懂'：分词、词性标注、情感分析、意图识别"]
        B2["<b>NLG (自然语言生成)</b><br/>让机器'会说'：文本摘要、文章续写、对话生成"]
    end

    subgraph C[3. 实际应用场景]
        direction TB
        C1[智能翻译]
        C2[智能客服/聊天机器人]
        C3[AI Agent / 智能助手]
    end

    %% 连接
    In1 --> B1
    B1 --> B2
    B2 --> C1 & C2 & C3

    %% 应用样式
    class In1 input;
    class B1,B2 core;
    class C1,C2,C3 output;
```

### 1.2 NLP发展史

```mermaid
graph LR
    %% 全局样式定义
    classDef default fill:#fff,stroke:#e0e0e0,stroke-width:1px,color:#333;
    classDef p1 fill:#e8f0fe,stroke:#4285f4,stroke-width:2px;
    classDef p2 fill:#e6f4ea,stroke:#34a853,stroke-width:2px;
    classDef p3 fill:#f6f9e8,stroke:#929022,stroke-width:2px;
    classDef p4 fill:#e8f0fe,stroke:#1296db,stroke-width:2px;
    classDef p5 fill:#f3e8ff,stroke:#7030a0,stroke-width:2px;
    classDef p6 fill:#fce8e6,stroke:#d1348a,stroke-width:2px;

    %% 节点定义
    N1["<b>1950s-1980s</b><br/>符号主义与规则系统"]
    N2["<b>1980s-2010s</b><br/>统计学习与概率模型"]
    N3["<b>2013</b><br/>Word2Vec的提出"]
    N4["<b>2017</b><br/>Transformer架构的引入"]
    N5["<b>2018</b><br/>BERT与GPT的发布"]
    N6["<b>2020-至今</b><br/>大模型与认知智能"]

    %% 分配样式
    class N1 p1; class N2 p2; class N3 p3; class N4 p4; class N5 p5; class N6 p6;

    %% 连线关系
    N1 --> N2 --> N3 --> N4 --> N5 --> N6
```

1. 1950s - 1980s：符号主义与规则系统（基于语言学）

    - **思路**：这个时期的科学家认为，人类语言是由符号和语法规则构成的。要让计算机懂语言，就要把语言学家的大脑编写成代码。
    - **瓶颈**：人类语言太复杂，充满歧义、反讽和新词，规则写不完，且规则之间频繁冲突。NLP 在这个阶段基本停留在极其受限的实验室环境里。

2. 1980s - 2010s：统计学习与概率模型（基于数学统计）

    - **思路**：不再教计算机语法，而是让计算机算概率，通过 N-Gram 语言模型、隐马尔可夫模型（HMM）、支持向量机（SVM），计算在给定前一个词的情况下，下一个词出现的概率。
    - **贡献**：NLP 第一次真正走向实用，垃圾邮件过滤、初代机器翻译在这个时期诞生。

3. 2013年：Word2Vec 的提出（语义空间的基石）

    - **贡献**：在 Word2Vec 之前，词语在计算机里是独热编码（One-Hot Encoding），“猫”和“狗”在数学上毫无关系。Word2Vec 的伟大之处在于，它通过看一个词的上下文来决定这个词的含义（从语料中获得的平均语义特征），将词语映射到一个低维稠密向量空间。

    - **延伸**：有了词向量后，**RNN**（循环神经网络）和 **LSTM**（长短期记忆网络）成为自然语言处理的标配，解决了文本长距离依赖的问题。后续，谷歌 **Seq2Seq**（序列到序列）架构的提出，彻底奠定了现代机器翻译和文本生成的框架。

4. 2017年：Transformer 架构的引入（彻底颠覆规则）

    - **贡献**：Google 发表了划时代的论文 *《Attention is All You Need》*。传统的 RNN 必须像看书一样逐字阅读，无法并行计算。Transformer 引入了**自注意力机制**（Self-Attention），让模型能够一步到位捕捉句子中任意两个词之间的关联，且天然支持超大规模的并行训练。它直接取代了 RNN，成为至今所有大模型的底层铁基。

5. 2018年：BERT 与 GPT 的发布（预训练时代的开启）

    - **贡献**：开启了两阶段范式，先在海量无标注文本上进行**预训练**（Pre-training），让模型获得语言通识；再在具体任务上进行**微调**（Fine-tuning）。
    - **方向**：**BERT**（双向编码器）擅长理解，在完形填空、阅读理解、分类任务中统治了行业多年；**GPT-1**（自回归解码器）：擅长生成，坚持“根据上文预测下一个词”的左到右单向路线。当时大家更看好 BERT，但后面的事情证明，GPT 的路线具有更恐怖的尺度定律（Scaling Law）潜力。

6. 2020年 - 2025年：大模型与认知智能（通用人工智能的曙光）

    - **转折**：从 2020 年的 GPT-3 开始，研究者发现当模型参数量突破一个临界点（通常认为在百亿参数以上）时，模型会发生**能力涌现**。NLP 已经不再是一个单纯处理“文本分类”或“翻译”的学科，它演变成了**通用认知底座**。通过 RLHF（基于人类反馈的强化学习），大模型学会了对齐人类意图。

7. 2024年 - 2026年：长文本、推理模型与 Agent 落地

    - **长上下文**（Long Context）：百万级 Token 上下文成为标配，模型可以直接“通读”几本书或整个代码库。
    - **慢思考推理**（慢思考推理）：以 OpenAI o1/o3 及其开源追随者为代表的推理模型，在内部引入了 COT 和强化学习，让大模型在回答前进行自我纠错和深度思考，攻克了复杂的数学、逻辑和编程难题。
    - **智能体**（AI Agent）：现在的 NLP 不仅停留在文本对话，而是作为大脑，结合工具使用、记忆和规划，走向能够自主执行复杂工作流的 AI 智能体阶段。

## 2. 词袋模型

词袋模型（Bag of Words）是 NLP 中最简单的文本表示方法之一，它将文本中的每个单词看作一个“词袋”，忽略了单词的顺序和语法，只考虑每个单词出现的频率。简单来说，词袋模型通过将文本转换为词频向量（TF）来表示文本，多个词频向量可以构成一个矩阵词频矩阵，因为文本是无法直接喂给机器学习算法的，算法只认识数字和矩阵。因此，所谓的词袋模型最终是把“非结构化的文本”转化为“结构化的向量”。构造词袋模型有两个非常简单的步骤：

1. **构建词汇表**：首先扫描所有文档，列出文本中所有的单词（重复的单词只保留一项），形成一个词汇表。
2. **文本向量化**：将每个文档中的单词映射到词汇表中，并统计每个单词的出现次数，形成文档的向量表示。

例如，有三个文档分别是：

1. `I love programming.`
2. `I love machine learning.`
3. `I love apple.`

那么，构造词汇表将得到：`['I', 'love', 'programming', 'machine', 'learning', 'apple']`。然后，将每个文档转换为词频向量，分别是：

1. `[1, 1, 1, 0, 0, 0]`
2. `[1, 1, 0, 1, 1, 0]`
3. `[1, 1, 0, 0, 0, 1]`

Scikit-learn 库提供了构建词词袋模型的类`CountVectorizer`，使用的方法如下所示。

```python
from sklearn.feature_extraction.text import CountVectorizer

# 文档列表
documents = [
    'I love programming.',
    'I love machine learning.',
    'I love apple.'
]

# 创建词袋模型
cv = CountVectorizer()
X = cv.fit_transform(documents)

# 输出词汇表和词频向量
print('词汇表:\n', cv.get_feature_names_out())
print('词频向量:\n', X.toarray())
```

输出：

```
词汇表:  ['apple' 'learning' 'love' 'machine' 'programming']
词频向量:
[[0 0 1 0 1]
 [0 1 1 1 0]
 [1 0 1 0 0]]
```

> **注意**：上面的词汇表中没有单词`'I'`，因为这个单词被认为是停用词而忽略不计了。所谓停用词通常是指特定语言中高频出现但对文本分析任务贡献较小的词语。

对于中文文档，需要利用三方库`jieba`进行中文分词处理，先将句子拆分为词，然后再构造词频向量，代码如下所示。

```python
import jieba
from sklearn.feature_extraction.text import CountVectorizer

# 文档列表
documents = [
    '我在四川大学读书',
    '四川大学是四川最好的大学',
    '大学校园里面有很多大学生',
]

# 创建词袋模型并指定分词函数
cv = CountVectorizer(
    tokenizer=lambda x: jieba.cut(x),
    token_pattern=None
)
X = cv.fit_transform(documents)

# 输出词汇表和词频向量
print('词汇表:\n', cv.get_feature_names_out())
print('词频向量:\n', X.toarray())
```

> **说明**：如果尚未安装中文分词库，可以通过命令`pip install jieba`进行安装。

输出：

```
词汇表:
 ['四川' '四川大学' '在' '大学' '大学校园' '大学生' '很多' '我' '是' '最好' '有' '的' '读书' '里面']
词频向量:
 [[0 1 1 0 0 0 0 1 0 0 0 0 1 0]
 [1 1 0 1 0 0 0 0 1 1 0 1 0 0]
 [0 0 0 0 1 1 1 0 0 0 1 0 0 1]]
```

如果想去掉中文中常见的停用词，可以在创建`CountVectorizer`对象时指定`stop_words`参数，我们可以从中文停用词文件中加载停用词清单，代码如下所示。

```python
import jieba
from sklearn.feature_extraction.text import CountVectorizer

with open('哈工大停用词表.txt') as file_obj:
    stop_words_list = file_obj.read().split('\n')

# 文档列表
documents = [
    '我在四川大学读书',
    '四川大学是四川最好的大学',
    '大学校园里面有很多大学生',
]

# 创建词袋模型并指定分词函数
cv = CountVectorizer(
    tokenizer=lambda x: jieba.lcut(x),
    token_pattern=None,
    stop_words=stop_words_list
)
X = cv.fit_transform(documents)

# 输出词汇表和词频向量
print('词汇表:\n', cv.get_feature_names_out())
print('词频向量:\n', X.toarray())
```

或者

```python
import jieba
from sklearn.feature_extraction.text import CountVectorizer

with open('哈工大停用词表.txt') as file_obj:
    stop_words_list = file_obj.read().split('\n')

# 文档列表
documents = [
    '我在四川大学读书',
    '四川大学是四川最好的大学',
    '大学校园里面有很多大学生',
]

cleaned_docs = []
for doc in documents:
    words = jieba.lcut(doc)
    filtered_words = [w for w in words if w not in stop_words_list and w.strip()]
    cleaned_docs.append(' '.join(filtered_words))

# 创建词袋模型并指定分词函数
cv = CountVectorizer()
X = cv.fit_transform(cleaned_docs)

# 输出词汇表和词频向量
print('词汇表:\n', cv.get_feature_names_out())
print('词频向量:\n', X.toarray())
```

输出：

```
词汇表:
 ['四川' '四川大学' '大学' '大学校园' '大学生' '很多' '最好' '读书' '里面']
词频向量:
 [[0 1 0 0 0 0 0 1 0]
 [1 1 1 0 0 0 1 0 0]
 [0 0 0 1 1 1 0 0 1]]
```

由于向量是可以计算夹角余弦值的，因此我们可以利用文本向量化来实现文本相似度的判定。当然，上面的矩阵也可以直接作为特征矩阵 $\small{X}$，喂给分类器去做垃圾邮件过滤、情感分析或新闻分类。

除了上面用到的 `CounterVectorizer`，Scikit-learn 中还有 `TfidfVectorizer`、`HashingVectorizer`。其中 `TfidfVectorizer` 的核心思想是：如果一个词在当前文章里出现频率高，它很有可能是这篇文章中的重要词汇，权重应该被拔高；但如果这个词在整个语料库的文章里都频繁出现（比如“我们”、“那些”），那它大概率是废话，权重应该被降低，计算公式如下所示。

1. $TF$ （Term Frequency，词频）
    $$
    TF(t, d) = \text{count}(t, d)
    $$
    
2. $IDF$（Inverse Document Frequency，逆文档频率）
    $$
    IDF(t) = \log \left( \frac{1 + N}{1 + DF(t)} \right) + 1
    $$
    其中，$\small{N}$语料库中的总文档数；$\small{DF(t)}$ 是包含词项 $t$ 的文档总数。最后的 +1 是为了保证即使某个词在所有文档中都出现，其 $\small{IDF}$ 值也不会变成 0。

3. $TF-IDF$
    $$
    TF\text{-}IDF(t, d) = TF(t, d) \times IDF(t)
    $$

大家可以将上面代码中的 `CounterVectorizer` 替换为 `TfidfVectorizer` 试一试，看看输出的矩阵有什么变化。

## 3. 词嵌入

在传统的词袋模型中，每一个词都被当成一个独立的离散符号（如 One-Hot 编码）。这种方式存在两个致命的缺陷：

1. **维度灾难**：词表有多大，向量就有多长。
2. **语义孤岛**：在数学上，“猫”和“狗”的特征向量正交，夹角余弦值为 0，计算机无法感知它们都是“宠物”的语义关联。

词嵌入（Word Embedding）技术的出现，彻底改写了这一格局，完成了从“离散高维符号”到“连续低维稠密向量”的范式转移。与词袋模型不同，词向量（Word Embedding）将每个单词映射到一个稠密的向量空间中，从而使计算机能够理解和处理文本数据。这些向量通过捕捉单词之间的语义和上下文关系，可以让模型更好地进行词义匹配和语义分析。例如，`'king' `和 `'queen'` 两个单词之间的关系、单词 `'cat' `和 `'dog'` 之间的关系等在向量空间中应当有所体现。词嵌入技术让每一个词在这个空间里都拥有一个固定长度的坐标（如一个 300 维的实数数组）。最厉害的是，语义相近的词，其空间坐标会被拉得很近，从而让计算机能够像人类一样，通过“空间距离”来量化词语之间的亲疏远近。

词嵌入的核心底座是语言学中的**分布式假设**（Distributional Hypothesis）：如果两个词的上下文经常相似，那么它们自身的语义也必然相似。词嵌入空间最著名的特性，就是具备**语义平移的可加减性**（Linear Compositionality）。我们可以用经典的“国王与王后”公式来表示：
$$
\vec{v}_{\text{国王}} - \vec{v}_{\text{男人}} + \vec{v}_{\text{女人}} \approx \vec{v}_{\text{王后}}
$$
常见的词向量模型有：

1. **Word2Vec**：通过浅层神经网络训练来学习词向量，分为两种架构：CBOW （Continuous Bag Of Words）和 Skip-Gram。下面我们以句子“传统的循环神经网络必须像看书一样逐字阅读”为例，来简单探讨下两种架构。
   
    - CBOW 模型的核心思想是：给定一个上下文词汇，预测中心词，即通过上下文中的词汇来预测目标词汇，上下文的顺序不重要，因为词袋是一个集合，而集合没有顺序的概念。假设你有一个句子"The cat sits on the mat."，如果目标是预测 "sits" 这个词，那么 CBOW 会使用上下文词汇"The"、"cat"、"on"、"the"、"mat"来预测"sits"。在训练过程中，CBOW 会根据上下文中的词来调整 "sits" 的词向量，使得在上下文环境下该词能够更准确地表示语义。通过这种方式，CBOW 学习到的是一个词汇的上下文相关的表示。
    
        ```mermaid
        graph LR
            classDef io fill:#f1f3f4,stroke:#dadce0,stroke-width:1px;
            classDef model fill:#e8f0fe,stroke:#4285f4,stroke-width:1.5px;
        
            In1[输入: 周围词 '的'] --> Projection((求和/平均))
            In2[输入: 周围词 '必须'] --> Projection
            
            Projection --> Hidden[隐层/语义融合]
            Hidden --> Output((预测概率))
            
            Output --> Out[目标词: '循环神经网络']
        
            class In1,In2,Out io;
            class Projection,Hidden,Output model;
        ```
    
    - 与 CBOW 相反，Skip-Gram 模型的核心思想是：给定一个目标词，预测该词的上下文词汇。即通过一个中心词来预测其周围的词汇。假设我们还是以句子"The cat sits on the mat."为例，目标词是"sits"。在 Skip-Gram 模型中，系统会用"sits"来预测它的上下文词汇，即"The"、"cat"、"on"、"the"、"mat"。Skip-Gram 模型会通过训练，使得"sits"的词向量能最大化其在训练数据中与上下文词的关联度。
    
        ```mermaid
        graph LR
            classDef io fill:#f1f3f4,stroke:#dadce0,stroke-width:1px;
            classDef model fill:#fce8e6,stroke:#d1348a,stroke-width:1.5px;
        
            In[输入中心词: '循环神经网络'] --> Hidden[隐层]
            
            Hidden --> Out1((预测周围词1))
            Hidden --> Out2((预测周围词2))
            
            Out1 --> Y1[输出: '的']
            Out2 --> Y2[输出: '必须']
        
            class In,Y1,Y2 io;
            class Hidden,Out1,Out2 model;
        ```
    
2. **GloVe**：Word2Vec 的 CBOW 和 Skip-gram 虽好，但它们有一个通病：**目光短浅**。 它们就像一只小蚂蚁，每次只盯着“滑动窗口”里的那两三个词看（局部特征），看完了就把窗口移走，根本没有站在全书的“上帝视角”去统计词与词的关系。为了解决这个问题，斯坦福大学的研究团队于 2014 年提出了 **GloVe 模型**。GloVe 的精妙之处在于它不直接看数量，而是看**共现概率的比值**（Ratio of Co-occurrence Probabilities）。GloVe 模型先生成一个巨大的**共现矩阵**（Co-occurrence Matrix），这个矩阵记录了整个语料库中，任意两个词同时出现的总次数，通过调整所有词向量的坐标，使得词向量的内积能够完美拟合共现矩阵的对数概率值。GloVe 的词向量可以用于多种自然语言处理任务，如文本分类、情感分析、机器翻译等。

    ```mermaid
    graph LR
        classDef data fill:#f1f3f4,stroke:#dadce0,stroke-width:1px;
        classDef process fill:#f3e8ff,stroke:#7030a0,stroke-width:1.5px;
        classDef target fill:#e6f4ea,stroke:#34a853,stroke-width:1.5px;
    
        Corpus[1. 海量原始语料库] --> Count[2. 全局扫描, 统计两两共现次数]
        Count --> Matrix[3. 诞生全局大账本 <br/> Co-occurrence Matrix]
        
        Matrix --> Loss[4. 约束条件: 词向量内积 ＝ 账本对数概率]
        Loss --> Train[5. 梯度下降调整坐标]
        Train --> Vectors[6. 最终完美的 GloVe 词向量]
    
        class Corpus,Matrix data;
        class Count,Loss,Train process;
        class Vectors target;
    ```

下面，我们简单讲一下词向量学习的基本思路，主要有三个核心要素：

1. **输入和目标**：假设我们使用 Word2Vec 模型（CBOW 或 Skip-Gram），目标是通过一个单词（中心词）或上下文词来学习词向量。在 Skip-Gram 中，给定一个单词，目标是预测其上下文中的单词；在 CBOW 中，给定上下文单词，目标是预测中心词。

2. **神经网络模型**：Word2Vec 通过一个简单的神经网络来学习词向量，输入层是每个单词对应的独热编码；隐藏层是一个低维的稠密向量（即词向量），它在训练过程中通过反向传播逐渐优化；输出层是目标单词的概率分布。

3. **训练过程**：通过上下文和目标单词的共现信息，模型根据每个单词的上下文调整词向量，使得语义上相似的词向量距离更近。训练过程中，神经网络通过最小化误差（即预测的词与实际词之间的差距）来调整词向量，使得能够准确预测词汇之间的联系。

词向量的维度通常是一个超参数，需要根据实际情况来选择。通常，常见的维度范围为 50 到 300 之间，但有时可以更高或更低。较低的维度可能无法捕捉到词汇的丰富语义信息，但会减少计算复杂度，适用于训练数据比较少或对精度要求不高的场景；较高的维度可以捕捉更多的语义特征，适用于大规模数据集，但计算成本也会增加。

一旦词向量被训练出来，它们就能捕捉到词汇之间的多种关系。最常见的方式是通过计算词向量之间的距离或相似度来理解它们的关系。计算两个词向量之间的余弦相似度是最常用的方式，余弦相似度的公式我们之前提到过，如下所示。

$$
\text{Cosine Similarity}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\lVert \mathbf{A} \rVert \lVert \mathbf{B} \rVert}
$$

其中， $\small{\mathbf{A}}$ 和 $\small{\mathbf{B}}$ 是两个词的词向量， $\small{\cdot}$ 是向量的点积运算， $\small{\lVert \mathbf{A} \rVert}$ 和 $\small{\lVert \mathbf{B} \rVert}$ 是它们的模长。余弦相似度的值介于 -1 到 1 之间，值越大表示两个词越相似，越小则表示越不相似。

另一方面，我们可以研究词向量的空间关系并完成一些有趣的运算。例如，如果我们想知道`'king'`（国王）和`'queen'`（王后）之间的关系，可以通过这样的方式来探索：

$$
\text{king} − \text{man} + \text{woman} \approx \text{queen}
$$

这个式子表示，`'king'`去掉`'man'`（男人）的部分，再加上`'woman'`（女人）的部分，得到的结果约等于`'queen'`。这样的运算可以捕捉到性别上的相似性。此外，利用词向量我们还可以进行聚类分析、词义消歧（通过上下文和相似度判断词在特定场景中的意思）、文本分类、情感分析等操作。

稠密词向量的引入，直接成为了深度学习（如 LSTM、Transformer）大厦的钢筋地基，常见场景包括：

1. **工业级召回与搜索重排**

    在电商或知识库搜索中，用户输入“运动鞋”，传统的词袋模型匹配不到包含“跑鞋”的商品。而通过词嵌入，直接计算 $\small{\cos(\vec{v}_{\text{运动鞋}}, \vec{v}_{\text{跑鞋}})}$，可以实现跨词意的高精准度语义检索。

2. **推荐系统中的 Embedding 化**

    借鉴 Word2Vec 的逻辑，将用户浏览的商品序列看作一句话，商品看作词。通过训练，可以将每一个商品、每一个用户都转化为稠密向量，通过计算向量内积，实现千万级商品的秒级个性化推荐。

3. **文本分类与情感分析的底层输入**

    在搭建深度学习分类器（如感知机、TextCNN）时，首层通常挂载一个 `Embedding Layer`（查表层），将输入的离散 Token 转化为连续向量，随后再送入神经网络进行时序特征提取。

尽管 Word2Vec/GloVe 足够伟大，但它们是静态（Static）的，同一个词在不同语境下的含义无法区分。在 Word2Vec 中，“苹果”永远只有一条固定向量，这就导致系统分不清“我今天买了两个苹果”和“苹果今天发布了新手机”两个句子中的“苹果”到底有什么区别。

为了攻克静态词向量的盲区，NLP 社区经历了两代演进。2018 年，以 BERT 为代表的预训练模型引入了 Transformer 的自注意力机制。它不再提供一张死板的词表，而是根据当前句子中“苹果”左右两边的词，在运行期动态计算出一个融合了当前上下文的动态特征向量。当前的 LLM（如 GPT-4、Claude 3.5）不仅将词嵌入作为底座，其内部的隐状态（Hidden States）更是在高维空间中对人类社会的复杂逻辑、代码规则和上下文意图进行了深度对齐，演变成了 AI 智能体进行多步规划与工具调用的认知底座。

下面的代码使用了 nomic-embed-text 词嵌入模型来生成词向量，大家可以运行下面的代码来印证我们上面提到的观点。

```python
import numpy as np
import ollama


def euclidean_distance(v1, v2):
    """计算欧氏距离"""
    return np.sqrt(np.sum((v1 - v2) ** 2))


def cosine_similarity(v1, v2):
    """计算余弦相似度"""
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


words = ['king', 'man', 'fox', 'woman', 'queen', 'train']
response = ollama.embed(
    model='nomic-embed-text',
    input=words
)
king_vec, man_vec, fox_vec, woman_vec, queen_vec, train_vec = map(np.array, response['embeddings'])

print(f'向量维度: {king_vec.size}')

print('king 和 man 欧式距离:', euclidean_distance(king_vec, man_vec))
print('king 和 fox 欧式距离:', euclidean_distance(king_vec, fox_vec))
print('king 和 man 余弦距离:', cosine_similarity(king_vec, man_vec))
print('king 和 fox 余弦距离:', cosine_similarity(king_vec, fox_vec))

result_vec = king_vec - man_vec + woman_vec
print('king - man + woman 和 queen 余弦距离:', cosine_similarity(result_vec, queen_vec))
print('king - man + woman 和 train 余弦距离:', cosine_similarity(result_vec, train_vec))

sentences = [
    'I bought a juicy apple to eat for breakfast.',
    'Apple released their new line of smartphones and laptops yesterday.'
]
response = ollama.embed(
    model='nomic-embed-text',
    input=sentences
)
sen1_vec, sen2_vec = map(np.array, response['embeddings'])
words = ['fruit', 'company']
response = ollama.embed(
    model='nomic-embed-text',
    input=words
)
fruit_vec, company_vec = map(np.array, response['embeddings'])
print('句子一和 fruit 余弦相似度:', cosine_similarity(sen1_vec, fruit_vec))
print('句子二和 fruit 余弦相似度:', cosine_similarity(sen2_vec, fruit_vec))
```

> **说明**：运行上面的代码需要安装 ollama 三方库，还需要提前下载词嵌入模型，可以通过 `ollama pull` 命令来下载模型，支持中文的词嵌入模型可以参考下面的表格。

| 模型名称                    | 出品机构                      | 向量长度           | **上下文窗口 ** | **开源协议** | **模型特点与适用场景**                                       |
| --------------------------- | ----------------------------- | ------------------ | --------------- | ------------ | ------------------------------------------------------------ |
| **qwen3-embedding**         | 阿里通义实验室                | 1024 / 2560 / 4096 | 32K             | Apache 2.0   | 目前中英及多语言表现最顶尖的模型之一。原生支持大语言模型的强推理与长文本能力。 |
| **bge-m3**                  | 北京智源人工智能研究院 (BAAI) | 1024               | 8192            | MIT          | 工业界 RAG 的绝对标杆。支持混合检索（同时输出稠密向量、稀疏词频向量和 ColBERT 细粒度向量）。 |
| **bge-large**               | 北京智源人工智能研究院 (BAAI) | 1024               | 512             | MIT          | 传统的魔改 BERT 架构中文长青款，对短文本、相似度匹配和传统检索非常精准且运算极快。 |
| **nomic-embed-text**        | Nomic AI                      | 768                | 8192            | Apache 2.0   | 优秀的跨语言模型，中文支持良好。采用俄罗斯套娃表征学习（MRL），允许自由裁剪向量长度以节省存储。 |
| **snowflake-arctic-embed2** | Snowflake                     | 1024               | 8192            | Apache 2.0   | 企业级多语言检索利器，专门针对生产环境的检索、问答（RAG）进行了深度指令微调。 |

## 4. RNN

讲解 RNN 之前，我们先做一个完形填空游戏，请大家看看空白处应该填上什么？

> **句子**：张三在法国巴黎留学了五年，他的法语说得非常（        ）。

这个问题难不住大家，但请大家想一想，普通的神经网络能做到这一点吗？如果我们用普通的词袋模型或者全连接网络，把这句话打碎扔给模型，模型看到的是“张三”、“法国”、“巴黎”、“留学”。当它看到最后一个词“非常”的时候，它早就把最前头的“法国”和“巴黎”忘得一干二净了，于是它可能给你填上“开心”、“难过”。为什么人类能精准的猜出是“流利”或“地道”，因为我们的语言是有**时间顺序**的，而且我们的大脑里有一个**随着时间不断更新的临时记忆小本子**，我们能记住前面的词，才能填对这个空。RNN （循环神经网络）就是我们要构造的拥有这个临时记忆小本子的神经网络模型。

Word2Vec 虽然已经帮助我们掌握了词与词之间的联系，但是由于无法捕捉长距离依赖（超出上下文窗口的词汇）和无法处理未知词（训练中没有出现的词汇）等问题，无法让 NLP 在具体的下游任务中实现突破和应用落地。正因为对 Word2Vec 的局限性有了很好的认知，研究者才提出了 RNN模型。RNN 是一种能够处理序列数据的神经网络，这里的序列数据是指前后有时间先后顺序、或者逻辑上下文关联的信息，比如一段话、一首曲子、或者股票的每日走势。RNN 的关键特性是能够将前一时刻的隐藏状态传递到下一时刻，从而在时间维度上建立联系，对应的数学公式如下所示。
$$
a^{<t>} = \tanh(W_{ax} X^{<t>} + W_{aa} a^{<t-1>} + b_{a})  \\\\
y^{<t>} = g_2(W_{ya} a^{<t>} + b_y)
$$
上面的公式换成通俗的语言：更新后的小本子（当前的隐状态 $\small{a^{<t>}}$） $=$ 当前看到的词（$\small{X^{<t>}}$） $\times$ 权重（$\small{W_{ax}}$） $+$ 上一页小本子记得内容（$\small{a^{<t-1>}}$） $\times$ 权重（$\small{W_{aa}}$）$+$ 偏置项（$\small{b_{a}}$），最后揉在一起（tanh 激活函数）。如果还不能理解，我们可以看看下面的示意图。

```mermaid
graph LR
    classDef state fill:#f1f3f4,stroke:#dadce0,stroke-width:1px;
    classDef cell fill:#e8f0fe,stroke:#4285f4,stroke-width:1.5px;
    classDef output fill:#e6f4ea,stroke:#34a853,stroke-width:1.5px;

    %% 时间步 1
    H0[小本子 a0 <br/> 初始全0] --> RNN1Node[[RNN 单元]]
    X1[输入: '我'<br> x1] --> RNN1Node
    RNN1Node --> H1[小本子 a1 <br/> 记住 '我']

    %% 时间步 2
    H1 --> RNN2Node[[RNN 单元]]
    X2[输入: '喜欢' <br> x2] --> RNN2Node
    RNN2Node --> H2[小本子 a2 <br/> 记住 '我喜欢']

    %% 时间步 3
    H2 --> RNN3Node[[RNN 单元]]
    X3[输入: '吃' <br> x3] --> RNN3Node
    RNN3Node --> H3[最终记忆 <br/> 去预测 '苹果']

    %% 样式绑定
    class H0,H1,H2 state;
    class RNN1Node,RNN2Node,RNN3Node cell;
    class H3 output;
```

注意，上面图中的三个框，并不是三个独立的神经网络。自始至终，我们这里只有一个网络单元。这个网络单元在不同的时间点，自己把上一步的本子传给自己，这就是 RNN 中循环的真正含义。

1. $\small{t_1}$时刻网络吃进第一个词“我”，同时打开一个初始全为空白的初始小本子 $\small{a^{<0>}}$。网络把“我”默写在小本子上，变成新本子 $\small{a^{<1>}}$。
2. $\small{t_2}$时刻网络吃进第二个词“喜欢”，此时网络一边看当前的“喜欢”，一边翻看刚刚的本子 $\small{a^{<1>}}$（里面写着“我”），然后它把两者的结合擦掉重写，更新成了本子 $\small{a^{<2>}}$（此时本子包含了“我喜欢”的整体语境）。
3. $\small{t_3}$时刻网络吃进第三个词“吃”，同样结合本子 $\small{a^{<2>}}$，更新出最终本子 $\small{a^{<3>}}$。

下面我们画一张更专业的图帮助大家理解 RNN 是如何做预测的。图的上半部分就是 RNN 宏观时间轴展开，绿色节点 $\small{x^{<1>}, x^{<2>}, \dots, x^{<t>}}$ 代表不同时间步的输入向量（一句话里按顺序输入的字或 Token）；蓝色方块代表 RNN 的核心控制单元，虽然画了多个但在内存中它们是同一个实体，只是在不同时间被调用；水平传递的箭头 $\small{a^{<0>}, a^{<1>}, a^{<t>}}$ 代表隐状态，也就是我们之前说的小本子；红色节点 $\small{y^{<1>}, y^{<2>}, \dots, y^{<t>}}$ 代表每一个时刻网络的输出/预测结果（例如下一个词是“苹果”的概率分布）。

<img src="assets/09_rnn_model.png">

图的下半部分相当于是一个微观细胞解剖图。我们注意以下几个地方：

1. **历史状态输入**：上一时刻的记忆 $\small{a^{<t-1>}}$ 进入细胞，立刻与权重矩阵 $\small{W_{aa}}$ 进行矩阵乘法（图中的 $\otimes$ 算子）。
2. **当前特征输入**：当前时刻的输入 $\small{x^{<t>}}$ 从底部进入细胞，立刻与权重矩阵 $\small{W_{ax}}$ 进行矩阵乘法（图中的 $\otimes$ 算子）。
3. **两路汇合**：上面两个运算的结果在中间的 $\oplus$（加法算子） 处汇合相加，并同时加上了该层的偏置项 $\small{b_a}$。
4. **激活函数**：加法算子出来的结果，送入了一个带有圆圈的 $\small{g_1}$ 节点，这里的 $\small{g_1}$ 在这里代表激活函数（通常是 tanh）。
5. **输出最新记忆**：经过 $\small{g_1}$ 激活函数的处理，正式诞生了当前时刻的最新记忆 $\small{a^{<t>}}$。接下来就是兵分两路，一路向右横向流出细胞，变成 $\small{a^{<t>}}$ 传给下一个时间步；另一路向上走参与预测。
6. **生成输出**：向上走的这一路，遇到了属于输出层的权重矩阵 $\small{W_{ya}}$，两者进行矩阵乘法（$\otimes$ 算子），乘完后的结果，在上面的 $\oplus$ 算子处，加上输出层的偏置项 $\small{b_y}$，再将运算结果交给顶部的激活函数 $\small{g_2}$。
    - 如果当前任务是预测下一个汉字（多分类），这个 $\small{g_2}$ 就是 Softmax 函数。
    - 如果当前任务是判断当前字是不是敏感词（二分类），这个 $\small{g_2}$ 就是 Sigmoid 函数。

大家看看是不是跟我们上面的公式就对应上了。

**思考1**：上图下半部分的 $\small{W_{aa}}$、$\small{W_{ax}}$、$\small{W_{ya}}$、$\small{b_a}$、$\small{b_y}$ 为什么没有加 `<t>` 时间步角标？

**思考2**：RNN 有什么工程上的致命缺陷？

下面的代码实现了一个轻量级的词语级（Word-level）循环神经网络（RNN）模型，专门用于针对特定中文单句进行自监督学习并完成“文本自动续写”的任务。

```python
import torch
import torch.nn as nn
import torch.optim as optim
import jieba


# =====================================================================
# 自定义 RNN 预测网络
# =====================================================================
class WordRNN(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim):

        super().__init__()
        # 词嵌入层（将离散的词语索引变成连续稠密向量）
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        # 循环神经网络核心层
        self.rnn = nn.RNN(input_size=embedding_dim, hidden_size=hidden_dim, batch_first=True)
        # 多分类头（把隐状态特征映射到词表大小的空间上）
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, h_0=None):
        embedded = self.embedding(x)
        output, h_n = self.rnn(embedded, h_0)
        logits = self.fc(output)
        return logits, h_n


def main():
    # =====================================================================
    # 准备数据与构建词表
    # =====================================================================
    raw_text = "今天天气很好，我们一起去公园散步，顺便看个电影。"
    word_list = jieba.lcut(raw_text, cut_all=False)
    vocab, vocab_size = list(set(word_list)), len(set(word_list))

    # 建立词语到索引的映射
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    idx_to_word = {idx: word for idx, word in enumerate(vocab)}

    # 构造训练集（x 为当前词，y 为下一个词）
    x_data = [word_to_idx[word] for word in word_list[:-1]]
    y_data = [word_to_idx[word] for word in word_list[1:]]

    # 转换成 Tensor（形状: (Batch_Size, Sequence_Length)）
    inputs = torch.LongTensor(x_data).unsqueeze(0)
    targets = torch.LongTensor(y_data).unsqueeze(0)

    # =====================================================================
    # 初始化模型、损失函数与优化器
    # =====================================================================
    model = WordRNN(vocab_size, embedding_dim=32, hidden_dim=64)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # =====================================================================
    # 核心自监督训练循环（词语完形填空）
    # =====================================================================
    print("\n--- 开始训练 ---")
    epochs = 64
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        # 前向传播
        logits, _ = model(inputs)
        # 展平维度以适配 CrossEntropyLoss
        loss = criterion(logits.view(-1, vocab_size), targets.view(-1))
        # 反向传播与梯度裁剪
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if epoch % 4 == 0:
            print(f"Epoch [{epoch:>3d}/{epochs}], Loss: {loss.item():.4f}")

    # =====================================================================
    # 推理与验证阶段（输入一个词模型续写后面的词）
    # =====================================================================
    print("\n--- 训练结束，开始验证词语预测能力 ---")
    model.eval()

    with torch.no_grad():
        result_words = ['今天天气']
        current_input = torch.LongTensor([[word_to_idx['今天天气']]])

        state, max_words = None, len(word_list) - 1
        # 连续往后预测（预测次数等于原词网去掉第一个词后的长度）
        for _ in range(max_words):
            logits, state = model(current_input, state)
            next_word_logits = logits[:, -1, :]
            # 找到概率最大的词语索引
            predicted_idx = torch.argmax(next_word_logits, dim=1).item()
            # 映射回词语并加入结果列表
            pred_word = idx_to_word[predicted_idx]
            result_words.append(pred_word)

            if pred_word == "。" or pred_word == "！" or pred_word == "？":
                break

            # 把这一步预测出来的词语索引，当做下一步的输入
            current_input = torch.LongTensor([[predicted_idx]])

        print(f'RNN 自动续写的词语列表: {result_words}')
        print(f'拼接后的最终文本: {"".join(result_words)}')


if __name__ == '__main__':
    main()
```

> **作业**：根据上面的例子，大家可以尝试着实现一个中文多句子词语预测模型。

讲到这里，我们要给 RNN 泼一盆冷水，因为原生的 RNN（Simple RNN）在工程上其实是个“深度健忘症”和“情绪易失控”患者。因为 RNN 有两个绕不开的问题，一个是梯度消失（深度健忘症），一个是梯度爆炸（情绪失控的疯子）。

1. 梯度消失（Gradient Vanishing） 

    - **本质**：如果你的隐藏层权重矩阵 $\small{W_{aa}}$ 的特征值（你可以粗暴理解为矩阵里数字的大小大趋势）略小于 1（如 0.9）。我们想一下 $\small{0.9 \times 0.9 \times 0.9 \dots}$ 连乘 50 次之后，这个数字会变成 0.005。如果连乘 100 次，它就会变成一个趋近于 0 的数字。

    - **比喻**：梯度消失就像是你把一张绝密情报放进复印机里复印。复印出来的第二张有点模糊，你拿着第二张去复印第三张，拿着第三张去复印第四张，……，当复印到第 100 张的时候，纸上已经变成了一片惨白，什么字也看不见了。

        **后果**：当最后的分类误差试图往回传时，传到最前头时梯度已经变成了 0。这意味着最前头的词向量和权重已基本停止了更新，网络彻底失去了长距离的记忆能力。

2. 梯度爆炸 (Gradient Explosion) 

    - **本质**：如果权重矩阵 $\small{W_{aa}}$ 的特征值略大于 1（如 1.1），我们想一下$\small{1.1 \times 1.1 \times 1.1 \dots}$ 连乘 50 次之后，这个数字会膨胀到 117。如果连乘 100 次，它会变成 13780。

    - **比喻**：梯度爆炸就像你在山顶踢下去一个小雪球（一个微小的误差），随着它在时间轴上不断往下滚，每经过一个时间步就变大一些，等滚到山谷（最前头的细胞）时，它已经变成了一个可能引发雪崩的巨大雪球了。

    - **后果**：在写 PyTorch 代码时，如果你看到你的 Loss 突然变成了 `NaN`，或者程序直接报错崩溃，很有可能就是梯度爆炸了。由于梯度过大，权重矩阵里的数字被一次性处理成了无穷大，整个网络直接瘫痪。

为了解决梯度爆炸的问题，工业界引入了梯度裁剪技术（Gradient Clipping），在反向传播更新权重之前，代码强行加一个检测机制：检查当前算出来的梯度总和有没有超过一个设定的阈值，如果超过了，强行用数学手段把它等比例截断。在 PyTorch 中只需要一行代码就能搞定，如下所示。

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
```

> **注意**：上面的代码要放在 `loss.backward()` 之后，`optimizer.step()` 之前执行。

梯度消失的问题其实更难处理，因为你不能把趋近于 0 的东西强行放大。针对梯度消失的问题，研究人员提出了**长短期记忆**（LSTM） 和**门控循环单元**（GRU）等改进算法，相当于重构了细胞内部结构（核心是将矩阵乘法变成线性加法），如下图所示。LSTM 和 GRU 都引入了门控机制，允许模型控制信息的流动和遗忘，从而有效防止了梯度消失问题，可以捕捉长时间序列的依赖关系。但是，LSTM 和 GRU 仍然存在计算效率低、训练速度慢的问题，且无法进行并行化训练的问题。

<img src="assets/rnn_lstm_gru2.png">

## 5. Seq2Seq

起初，研究人员尝试用一个独立的 RNN 来解决机器翻译、文本摘要、语音识别等 NLP 任务，但是发现效果并不理想。主要原因是 RNN 在同时处理输入和输出序列时，既要负责编码又要负责解码，所以很容易出现信息损失。后来，谷歌提出了 Seq2Seq 模型，核心思想是通过学习输入与输出序列之间的映射关系，从而实现序列到序列的转换。Seq2Seq 模型通常包含一个**编码器**和一个**解码器**，编码器通常由 RNN 或其变体构成（LSTM、GRU等）构成，其主要任务是读取输入序列并将其转换成上下文向量，上下文向量包含了整个输入序列的语义信息，并作为解码器生成输出的基础；解码器通常也是由 RNN 或其变体构成，其主要任务是根据上下文向量生成目标序列。Seq2Seq 模型的结构如下图所示。

<img src="assets/09_seq2seq_model.png">

简单的 Seq2Seq 模型将整个输入序列的信息压缩到一个固定大小的上下文向量中，这可能导致信息丢失，尤其是在处理长序列时。**注意力机制**是 Seq2Seq 模型的一个重要扩展，通过在每个解码步骤中动态的对编码器输出的不同部分进行加权求和，允许解码器在生成每个词时能够关注输入序列中的相关部分。这样，模型能够根据当前的解码需求自动“聚焦”在输入的某个子部分，而不是依赖于一个固定大小的上下文向量。

## 6. Transformer

为了进一步克服 LSTM、GRU 等模型在长序列建模中的局限，2017 年谷歌大脑（Google Brain）团队的 Vaswani 等人在其论文 [*Attention Is All You Need*](https://arxiv.org/pdf/1706.03762) 中提出了 **Transformer** 架构，这个架构迅速成为 NLP 领域的主流方法，彻底改变了这个领域的生态，大名鼎鼎的 GPT 和 BERT 都是基于 Transformer 架构的。Transformer 的核心是**自注意力机制**（Self-Attention），它能够为输入序列中的每个元素分配不同的权重，从而更好的捕捉序列内部的依赖关系。此外，Transformer 摒弃了 RNN 和 LSTM 中的循环结构，采用了全新的编码器-解码器架构，这种设计使得模型可以并行处理输入数据，进一步加速训练的过程。除了 NLP 领域，Transformer 在计算机视觉、语音识别等领域也取得了显著的成果。

<img src="assets/09_transformer_arch.png">

Transformer 架构如上图所示，它也是一个编码器-解码器结构，图左边部分红框中是堆叠的 N 组编码器，右边部分蓝框中是堆叠的 N 组解码器。编码器负责处理输入序列并将其转化为一个上下文相关的表示，解码器则根据编码器的输出生成目标序列（例如翻译任务中的目标语言）。下面，我们先简单说一下编码器和解码器的构成。

1. 编码器：每个编码器都包括多头注意力机制、前馈神经网络、残差连接和层归一化。
2. 解码器：解码器结构类似编码器，但在自注意力层和编码器-解码器注意力层之间引入了额外的层，以便处理编码器输出的上下文信息。

我们再来展开说说 Transformer 的核心组件，如下所示。

1. 嵌入层（输入嵌入和输出嵌入）：与传统的词向量方法（如 Word2Vec 或 GloVe）类似，Transformer 的输入首先需要通过词嵌入层将离散的单词映射为稠密的向量。

2. 位置编码：由于 Transformer 不像 RNN 或 LSTM 那样处理序列中的时序信息，因此需要通过位置编码（Positional Encoding）来注入词序信息。位置编码的形式通常是一个与词嵌入大小相同的向量，每个维度编码了该词在序列中的位置信息。常见的做法是使用正弦和余弦函数来构造这些位置编码。

3. 自注意力机制：允许模型在每个时间步根据输入序列中的所有其他词来计算每个词的表示。这样每个词都能关注到序列中其他位置的信息，而不依赖于输入的顺序。自注意力机制的原理是：对每个输入的词，通过嵌入层计算三个向量，分别是：**查询向量**（Q）、**键向量**（K）、**值向量**（V）。

    - 查询向量：用来查询其他词信息的向量，它代表我们关注的内容，每个输入词都会有一个对应的查询向量。
    
    
       - 键向量：根据输入序列中每个元素生成的一个向量，它与查询向量进行对比，计算每个词与其他词的注意力分数，这个分数决定了当前词和其他词的相关性，计算公式如下，其中， $\small{d_{k}}$ 是键向量的维度，这里除以 $\small{\sqrt{d_k}}$ 的操作是为了防止点积值过大。
    
    
       - 值向量：实际的信息载体。在计算出注意力分数后，通过加权和运算得到的就是每个词的最终表示，这个最终表示是该词的上下文相关的向量，反映了该词在上下文中的重要性。
    


$$
\text{Attention Score}(Q, K) = \frac{Q \cdot K^{T}}{\sqrt{d_{k}}}
$$

$$
\text{Output} = \sum_{i} \text{softmax} \left( \frac{Q \cdot K^{T}}{\sqrt{d_{k}}} \right) \cdot V_{i}
$$

​       这里，我们得到的某个词的最终表示，不仅仅是它自身的语义，还包含了它与其他词的关系和上下文信息。

4. 多头注意力：在标准的自注意力机制中，Q、K、V 向量都是通过同一个线性变换得到的，但这可能会限制信息的捕获。多头注意力通过使用多个并行的注意力头来解决这个问题，每个头使用不同的线性变换来捕捉不同的特征或关系。

5. 前馈神经网络：为每个词提供非线性的变换，提取更高级别的特征，增强模型的能力。

6. 残差连接和层归一化：Transformer 中广泛使用了残差连接（将输入直接加到输出上）和层归一化（对每个样本的各个特征进行标准化），这些技术有助于避免训练过程中梯度消失并加速训练。

## 7. 总结

从传统的基于规则、基于统计的方法到深度学习和 Transformer 架构，研究人员一直没有停下对 NLP 探索的脚本，即便经历了人工智能的几次寒冬。随着 GPT 和 BERT 的出现，再到今天各种大模型在不同领域得到广泛应用，计算机已经能够理解人类自然语言的精髓并在大多数场景下顺利的通过“图灵测试”。这一切不仅改变了我们与机器的互动方式，更为信息的获取、理解和交流开辟了崭新的天地，语言的力量永不止步！
