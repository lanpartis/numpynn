# NumPy Neural Network (numpynn)

这是一个使用纯 NumPy 实现的全连接神经网络项目。网络支持前向传播和反向传播算法，并在 MNIST 手写数字数据集上进行了训练和测试。

## 项目特点

- 使用纯 NumPy 实现，不依赖深度学习框架
- 支持任意层数的全连接网络配置
- 使用 ReLU 作为隐藏层激活函数
- 输出层使用 Softmax 激活函数
- 损失函数采用交叉熵损失
- 实现了完整的反向传播算法，包含详细的数学原理注释
- 在 MNIST 数据集上进行训练和测试


## 文件说明

- `network.py`: 神经网络的完整实现，包含 Network 类和训练示例
- `loss.png`: 训练过程中的损失变化图
- `训练输出.png`: 训练结果示例图

## 环境依赖

- Python 3.x
- numpy
- tqdm
- torchvision
- torch
- matplotlib

## 使用方法

直接运行 `network.py` 文件即可开始训练和测试神经网络：

```bash
python network.py
```

代码中已经包含了完整的训练和测试流程：
1. 自动下载 MNIST 数据集
2. 初始化神经网络
3. 进行多轮训练
4. 在测试集上评估准确率


## 训练效果

输出:![output](./训练输出.png)
loss:![loss](./loss.png)
