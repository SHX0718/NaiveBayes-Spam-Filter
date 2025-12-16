# 朴素贝叶斯垃圾邮件分类器

基于朴素贝叶斯算法的中文垃圾邮件分类系统，使用 Trec06 数据集进行训练和评估。

## 项目特点

- **算法**：朴素贝叶斯分类器（Naive Bayes Classifier）
- **特征工程**：停用词过滤、低频词过滤、Bigram 特征提取
- **平滑方法**：拉普拉斯平滑（Laplace Smoothing）
- **支持语言**：中文邮件处理
- **评估指标**：准确率、精确率、召回率、F1 分数

## 项目结构

```
NaiveBayes-Spam-Filter/
├── naive_bayes_spam.py          # 主程序脚本
├── naive_bayes_spam.ipynb       # Jupyter Notebook 版本
├── environment.yml              # Conda 环境配置文件
├── predictions.csv              # 预测结果输出
├── README.md                    # 项目说明文档
└── trec06c-utf8/                # 数据集目录（632MB）
    ├── data_cut/                # 已分词的邮件数据
    └── label/
        └── index                # 标签索引文件
```

## 环境配置

### 使用 Conda 创建环境

```bash
# 创建环境
conda env create -f environment.yml

# 激活环境
conda activate naive-bayes-spam-filter
```

### 环境要求

- Python 3.8+
- 所有依赖均为 Python 标准库（无需额外安装）
- 可选：Jupyter Notebook（用于交互式开发）

## 快速开始

### 方式一：运行 Python 脚本

```bash
python naive_bayes_spam.py
```

### 方式二：使用 Jupyter Notebook

```bash
jupyter notebook naive_bayes_spam.ipynb
```

然后在浏览器中逐个单元格运行代码。

## 主要功能

### 数据加载与预处理

- **加载标签索引**：从索引文件读取邮件标签
- **邮件解析**：提取邮件正文，去除邮件头部
- **分词处理**：处理已分词的邮件文本
- **特征提取**：
  - 停用词过滤（中文 + 英文）
  - 单字符/纯数字过滤
  - 低频词过滤（最小频率：2）
  - Bigram 特征添加

### 模型训练

```python
classifier = NaiveBayesClassifier(alpha=0.01)
classifier.train(train_docs, train_labels, min_freq=2)
```

**参数说明**：

- `alpha`：拉普拉斯平滑参数（默认 0.01）
- `min_freq`：最小词频阈值（过滤低频词）

### 模型预测

```python
# 单个预测
prediction = classifier.predict(document)

# 批量预测
predictions = classifier.predict_batch(documents)
```

### 性能评估

程序输出以下评估指标：

- **Accuracy**（准确率）：正确分类样本占比
- **Precision**（精确率）：预测为垃圾邮件中实际是垃圾的比例
- **Recall**（召回率）：实际垃圾邮件中被正确识别的比例
- **F1-Score**：精确率和召回率的调和平均
- **混淆矩阵**：TP、FP、TN、FN 详细统计

## 输出结果

程序执行后在项目根目录生成 `predictions.csv` 文件：

```csv
id,y_true
000_001.txt,1
000_002.txt,0
...
```

**标签说明**：

- `1` = 垃圾邮件 (spam)
- `0` = 正常邮件 (ham)

## 核心算法说明

### 朴素贝叶斯分类

基于贝叶斯定理，计算文档属于各类别的概率：

```
P(class|doc) = P(words|class) × P(class) / P(doc)
```

使用对数概率避免下溢：

```
log P(class|doc) = Σ log P(word|class) + log P(class)
```

### 拉普拉斯平滑

处理训练数据中未见过的词：

```
P(word|class) = (count(word, class) + α) / (total_words + α × vocab_size)
```

## 参数调优建议

| 参数           | 当前值 | 说明       | 调优方向                |
| -------------- | ------ | ---------- | ----------------------- |
| `alpha`      | 0.01   | 平滑参数   | 尝试 0.001 - 1.0 范围   |
| `min_freq`   | 2      | 最小词频   | 数据量大时可增大至 5-10 |
| `test_ratio` | 0.2    | 测试集比例 | 根据数据量调整          |

## 常见问题

**Q: 数据集在哪里获取？**
A: 项目使用的是 Trec06 中文垃圾邮件数据集。需要将其放在 `trec06c-utf8/` 目录中。

**Q: 如何改进分类性能？**
A: 可以尝试以下方法：

1. 调整平滑参数 `alpha`
2. 修改最小词频阈值 `min_freq`
3. 扩展停用词表
4. 添加更多特征（如三元词、词性标签等）
5. 尝试其他算法（SVM、逻辑回归等）

**Q: 能否用于英文邮件分类？**
A: 可以，但需要修改停用词表并根据英文特点调整参数。

## 技术栈

- **语言**：Python 3.8+
- **核心库**：标准库（collections、math、random、re、typing）
- **开发环境**：Jupyter Notebook、Conda

## 许可证

MIT License

## 作者

Naive Bayes Spam Filter Project
