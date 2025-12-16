#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
朴素贝叶斯垃圾邮件分类器
使用Trec06中文垃圾邮件数据集
"""

import os
import math
import random
import re
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Set

# 中文停用词表
STOP_WORDS = set([
    '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
    '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
    '自己', '这', '那', '里', '请', '他', '她', '它', '们', '这个', '那个', '什么',
    '怎么', '如何', '为什么', '可以', '可能', '应该', '需要', '能', '会', '将',
    '从', '以', '及', '等', '与', '或', '但', '而', '因为', '所以', '如果', '虽然',
    '这样', '那样', '这些', '那些', '之', '其', '为', '于', '对', '被', '把', '让',
    '给', '向', '当', '并', '且', '只', '还', '再', '又', '已', '已经', '正在',
    '即', '若', '则', '每', '各', '某', '其他', '另', '前', '后', '间', '内', '外',
    '中', '大', '小', '多', '少', '更', '最', '非常', '十分', '比较', '太', '真',
    '本', '此', '该', '以上', '以下', '之间', '之后', '之前', '然后', '接着',
    # 邮件相关停用词
    'the', 'to', 'and', 'of', 'a', 'in', 'is', 'for', 'on', 'that', 'with',
    'be', 'are', 'as', 'at', 'by', 'an', 'it', 'or', 'from', 'this', 'was',
    'com', 'www', 'http', 'https', 'html', 'htm', 'org', 'net', 'edu', 'cn',
    # 数字和单字符
])

# 邮件头部关键词（用于识别头部结束）
HEADER_KEYWORDS = ['received:', 'from:', 'to:', 'subject:', 'date:', 'mime-version:',
                   'content-type:', 'message-id:', 'x-mailer:', 'x-priority:']


class NaiveBayesClassifier:
    """朴素贝叶斯分类器"""
    
    def __init__(self, alpha: float = 1.0):
        """
        初始化分类器
        :param alpha: 拉普拉斯平滑参数
        """
        self.alpha = alpha
        # 词频统计：{类别: {词: 频次}}
        self.word_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        # 每个类别的总词数
        self.class_word_totals: Dict[str, int] = defaultdict(int)
        # 每个类别的文档数
        self.class_doc_counts: Dict[str, int] = defaultdict(int)
        # 总文档数
        self.total_docs: int = 0
        # 词汇表
        self.vocabulary: Set[str] = set()
        # 类别先验概率的对数
        self.log_priors: Dict[str, float] = {}
        
    def train(self, documents: List[List[str]], labels: List[str], min_freq: int = 2):
        """
        训练模型
        :param documents: 文档列表，每个文档是词列表
        :param labels: 标签列表
        :param min_freq: 最小词频阈值，低于此频率的词将被过滤
        """
        print("开始训练模型...")
        self.total_docs = len(documents)
        
        # 首先统计全局词频，用于过滤低频词
        global_word_freq = Counter()
        for doc in documents:
            global_word_freq.update(doc)
        
        # 过滤低频词，构建有效词汇表
        valid_words = {word for word, freq in global_word_freq.items() if freq >= min_freq}
        print(f"过滤低频词后，有效词汇: {len(valid_words)} (原始: {len(global_word_freq)})")
        
        # 统计词频和文档数
        for doc, label in zip(documents, labels):
            self.class_doc_counts[label] += 1
            for word in doc:
                if word in valid_words:
                    self.word_counts[label][word] += 1
                    self.class_word_totals[label] += 1
                    self.vocabulary.add(word)
        
        # 计算先验概率的对数
        for label in self.class_doc_counts:
            self.log_priors[label] = math.log(self.class_doc_counts[label] / self.total_docs)
        
        print(f"训练完成！最终词汇表大小: {len(self.vocabulary)}")
        print(f"类别分布: {dict(self.class_doc_counts)}")
        
    def predict(self, document: List[str]) -> str:
        """
        预测单个文档的类别
        :param document: 词列表
        :return: 预测的类别
        """
        vocab_size = len(self.vocabulary)
        best_label = None
        best_log_prob = float('-inf')
        
        for label in self.class_doc_counts:
            log_prob = self.log_priors[label]
            total_words = self.class_word_totals[label]
            
            for word in document:
                word_count = self.word_counts[label].get(word, 0)
                # 拉普拉斯平滑
                log_prob += math.log((word_count + self.alpha) / (total_words + self.alpha * vocab_size))
            
            if log_prob > best_log_prob:
                best_log_prob = log_prob
                best_label = label
                
        return best_label
    
    def predict_batch(self, documents: List[List[str]]) -> List[str]:
        """
        批量预测
        :param documents: 文档列表
        :return: 预测结果列表
        """
        return [self.predict(doc) for doc in documents]


def load_index(index_path: str) -> Dict[str, str]:
    """
    加载标签索引文件
    :param index_path: 索引文件路径
    :return: {文件路径: 标签} 字典
    """
    labels = {}
    with open(index_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split()
                if len(parts) == 2:
                    label, path = parts
                    # 提取相对路径 (例如: ../data/000/001 -> 000/001)
                    relative_path = '/'.join(path.split('/')[-2:])
                    labels[relative_path] = label
    return labels


def extract_body(content: str) -> str:
    """
    提取邮件正文，去除邮件头部
    :param content: 邮件全文
    :return: 邮件正文
    """
    lines = content.split('\n')
    body_start = 0
    
    # 寻找空行（邮件头和正文的分隔）
    for i, line in enumerate(lines):
        stripped = line.strip()
        # 空行通常分隔头部和正文
        if not stripped and i > 5:  # 确保至少有几行头部
            body_start = i + 1
            break
        # 如果遇到中文内容较多的行，可能已经是正文了
        if len(stripped) > 20 and not any(kw in stripped.lower() for kw in HEADER_KEYWORDS):
            chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', stripped))
            if chinese_chars > 5:
                body_start = i
                break
    
    return '\n'.join(lines[body_start:])


def filter_words(words: List[str]) -> List[str]:
    """
    过滤词汇：去除停用词、单字符、纯数字等
    :param words: 原始词列表
    :return: 过滤后的词列表
    """
    filtered = []
    for word in words:
        word = word.strip().lower()
        # 跳过空词、单字符、纯数字、停用词
        if len(word) <= 1:
            continue
        if word.isdigit():
            continue
        if word in STOP_WORDS:
            continue
        # 跳过过长的词（可能是乱码或URL）
        if len(word) > 20:
            continue
        # 跳过纯英文标点或特殊字符
        if re.match(r'^[\W_]+$', word):
            continue
        filtered.append(word)
    return filtered


def add_bigrams(words: List[str]) -> List[str]:
    """
    添加二元词组(bigram)特征
    :param words: 单词列表
    :return: 包含bigram的词列表
    """
    result = words.copy()
    for i in range(len(words) - 1):
        bigram = f"{words[i]}_{words[i+1]}"
        result.append(bigram)
    return result


def load_email(file_path: str, use_body_only: bool = False) -> List[str]:
    """
    加载已分词的邮件文件
    :param file_path: 文件路径
    :param use_body_only: 是否只使用正文部分
    :return: 词列表
    """
    words = []
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            
            # 提取正文部分
            if use_body_only:
                content = extract_body(content)
            
            # 分词结果用空格分隔
            raw_words = content.split()
            
            # 过滤词汇
            words = filter_words(raw_words)
            
            # 添加bigram特征
            words = add_bigrams(words)
            
    except Exception as e:
        print(f"读取文件失败 {file_path}: {e}")
    return words


def load_dataset(data_cut_dir: str, labels_dict: Dict[str, str]) -> Tuple[List[List[str]], List[str], List[str]]:
    """
    加载数据集
    :param data_cut_dir: 已分词数据目录
    :param labels_dict: 标签字典
    :return: (文档列表, 标签列表, 文件ID列表)
    """
    documents = []
    labels = []
    file_ids = []
    
    # 遍历所有文件夹
    folders = sorted([f for f in os.listdir(data_cut_dir) if os.path.isdir(os.path.join(data_cut_dir, f))])
    
    for folder in folders:
        folder_path = os.path.join(data_cut_dir, folder)
        files = sorted(os.listdir(folder_path))
        
        for file_name in files:
            file_path = os.path.join(folder_path, file_name)
            relative_key = f"{folder}/{file_name}"
            
            if relative_key in labels_dict:
                words = load_email(file_path)
                if words:  # 只添加非空文档
                    documents.append(words)
                    labels.append(labels_dict[relative_key])
                    file_ids.append(f"{folder}_{file_name}.txt")
    
    return documents, labels, file_ids


def split_dataset(documents: List[List[str]], labels: List[str], file_ids: List[str], 
                  test_ratio: float = 0.2, seed: int = 42) -> Tuple:
    """
    划分训练集和测试集
    :return: (train_docs, train_labels, test_docs, test_labels, test_ids)
    """
    random.seed(seed)
    indices = list(range(len(documents)))
    random.shuffle(indices)
    
    split_idx = int(len(indices) * (1 - test_ratio))
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    train_docs = [documents[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    test_docs = [documents[i] for i in test_indices]
    test_labels = [labels[i] for i in test_indices]
    test_ids = [file_ids[i] for i in test_indices]
    
    return train_docs, train_labels, test_docs, test_labels, test_ids


def calculate_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    """
    计算评估指标
    :return: {accuracy, precision, recall, f1}
    """
    tp = fp = tn = fn = 0
    
    for true, pred in zip(y_true, y_pred):
        if true == 'spam' and pred == 'spam':
            tp += 1
        elif true == 'ham' and pred == 'spam':
            fp += 1
        elif true == 'ham' and pred == 'ham':
            tn += 1
        elif true == 'spam' and pred == 'ham':
            fn += 1
    
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn
    }


def save_submission(file_ids: List[str], predictions: List[str], output_path: str):
    """
    保存Kaggle提交格式的CSV文件
    :param file_ids: 文件ID列表
    :param predictions: 预测结果列表
    :param output_path: 输出文件路径
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('id,y_true\n')
        for file_id, pred in zip(file_ids, predictions):
            # spam -> 1, ham -> 0
            label = 1 if pred == 'spam' else 0
            f.write(f'{file_id},{label}\n')
    print(f"预测结果已保存至: {output_path}")


def main():
    """主函数"""
    # 设置路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_cut_dir = os.path.join(base_dir, 'trec06c-utf8', 'data_cut')
    index_path = os.path.join(base_dir, 'trec06c-utf8', 'label', 'index')
    output_path = os.path.join(base_dir, 'predictions.csv')
    
    print("=" * 60)
    print("朴素贝叶斯垃圾邮件分类器")
    print("=" * 60)
    
    # 加载标签
    print("\n正在加载标签文件...")
    labels_dict = load_index(index_path)
    print(f"加载了 {len(labels_dict)} 个标签")
    
    # 加载数据集
    print("\n正在加载数据集...")
    documents, labels, file_ids = load_dataset(data_cut_dir, labels_dict)
    print(f"加载了 {len(documents)} 个文档")
    
    # 统计类别分布
    spam_count = sum(1 for l in labels if l == 'spam')
    ham_count = sum(1 for l in labels if l == 'ham')
    print(f"垃圾邮件: {spam_count}, 正常邮件: {ham_count}")
    
    # 划分训练集和测试集 (80%训练, 20%测试)
    print("\n正在划分训练集和测试集...")
    train_docs, train_labels, test_docs, test_labels, test_ids = split_dataset(
        documents, labels, file_ids, test_ratio=0.2, seed=42
    )
    print(f"训练集: {len(train_docs)} 个样本")
    print(f"测试集: {len(test_docs)} 个样本")
    
    # 创建并训练分类器
    print("\n" + "=" * 60)
    classifier = NaiveBayesClassifier(alpha=0.01)  # 调整平滑参数
    classifier.train(train_docs, train_labels, min_freq=2)  # 过滤低频词
    
    # 在测试集上预测
    print("\n正在进行预测...")
    predictions = classifier.predict_batch(test_docs)
    
    # 计算评估指标
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    metrics = calculate_metrics(test_labels, predictions)
    print(f"准确率 (Accuracy):  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"精确率 (Precision): {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"召回率 (Recall):    {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"F1分数 (F1-Score):  {metrics['f1']:.4f} ({metrics['f1']*100:.2f}%)")
    print("\n混淆矩阵:")
    print(f"  TP (真正例): {metrics['tp']}")
    print(f"  FP (假正例): {metrics['fp']}")
    print(f"  TN (真负例): {metrics['tn']}")
    print(f"  FN (假负例): {metrics['fn']}")
    
    # 保存测试集预测结果
    save_submission(test_ids, predictions, output_path)
    
    print("\n" + "=" * 60)
    print("程序运行完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
