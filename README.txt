
# 图片分类项目：花卉数据集  
# Image Classification Project: Flower Dataset

这是一个用于学习图像分类的项目，使用 Python 和 PyTorch 构建。  
This is a project for learning image classification, built with Python and PyTorch.

项目演示了如何在一个花卉数据集上训练通用的图像分类框架。  
The project demonstrates how to train a generic image classification framework on a flower dataset.

---

## 项目概览  
## Project Overview

- **目标 / Goal:** 学习图像分类基础，熟悉训练流程  
  Learn basic image classification and training process  
- **数据集 / Dataset:** 17 类花卉  
  17 types of flowers  
- **框架 / Framework:** Python 3.x, PyTorch, TorchVision  
  Python 3.x, PyTorch, TorchVision  
- **可视化 / Visualization:** TensorBoard  

---

## 项目特性  
## Features

- 模块化设计：数据、网络、损失函数、优化器可以替换  
  Modular design: data, network, loss function, optimizer can be replaced  
- 通用训练流程：框架可应用于不同数据集  
  Generic training process: the framework can handle different datasets  
- TensorBoard 实时监控训练过程  
  Real-time monitoring with TensorBoard  

---

## 项目结构  
## Project Structure

````

polymath-classifier/
├── data/          # 训练和验证图片 / Training and validation images
├── notebooks/     # Jupyter 笔记本 / Jupyter notebooks for exploration
├── src/           # 核心训练脚本 / Core training scripts
├── models/        # 已保存模型 / Saved trained models
├── requirements.txt
├── runner.py      # 训练入口 / Training entry point
├── README.md
├── .gitignore

````

---

## 快速开始  
## Quick Start

```bash
# 1. 克隆仓库 / Clone the repository
git clone <repo_url>

# 2. 安装依赖 / Install dependencies
pip install -r requirements.txt

# 3. 准备数据集 / Prepare dataset
# 将训练和验证图片放在 data/train 和 data/val 文件夹下
# Put training and validation images in data/train and data/val

# 4. 开始训练 / Start training
python runner.py

# 5. 训练监控 / Monitor training
tensorboard --logdir=logs
# 浏览器打开 http://localhost:6006
````

---

## 使用方法

## Usage

1. 在 `runner.py` 中设置训练参数
   Adjust training parameters in `runner.py`
2. 运行脚本训练模型并评估性能
   Run the script to train the model and evaluate performance
3. 使用 `notebooks/` 中的 Jupyter 笔记本进行可视化分析
   Use Jupyter notebooks in `notebooks/` for visualization and analysis

---

## 拓展

## Extension

* 尝试其他数据集：继承 Trainer 类创建新的训练类
  Try other datasets: create a new Trainer class
* 替换网络架构，例如 ResNet 或 EfficientNet
  Replace network architectures, e.g., ResNet or EfficientNet
* 修改优化器和学习率策略
  Change optimizer and learning rate settings in `optim_utils.py`
