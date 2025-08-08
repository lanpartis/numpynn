import numpy as np
from tqdm import tqdm
from torchvision import datasets, transforms
import torch
import matplotlib.pyplot as plt

class Network(object):
    """
    全连接神经网络，支持前向传播和反向传播
    """
    
    def __init__(self, sizes):
        """
        初始化网络
        :param sizes: list, 每层神经元数量，例如 [784, 30, 10] 表示输入层784个神经元，隐藏层30个，输出层10个
        """ 
        self.num_layers = len(sizes)
        self.sizes = sizes
        # 初始化权重和偏置
        # 权重矩阵 W.shape = (输入神经元数, 输出神经元数)
        self.weights = [np.random.randn(x, y) * 0.01 for x, y in zip(sizes[:-1], sizes[1:])]
        # 偏置向量 b.shape = (1, 输出神经元数)
        self.biases = [np.zeros((1, y)) for y in sizes[1:]]
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入数据, shape = (batch_size, input_size)
        :return: 输出结果
        """
        self.activations = [x]  # 存储每层的激活值，用于反向传播
        activation = x
        
        # 对于每层（除了输出层）
        for i in range(self.num_layers - 2):
            # 线性变换: z = a * W + b
            z = np.dot(activation, self.weights[i]) + self.biases[i]
            # ReLU 激活
            activation = self.relu(z)
            self.activations.append(activation)
        
        # 输出层使用 softmax
        z = np.dot(activation, self.weights[-1]) + self.biases[-1]
        activation = self.softmax(z)
        self.activations.append(activation)
        
        return activation
    
    def relu(self, z):
        """
        ReLU 激活函数
        :param z: 线性变换结果
        :return: 激活后的结果
        """
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        """
        ReLU 激活函数的导数
        :param z: 线性变换结果
        :return: 导数
        """
        return (z > 0).astype(float)
    
    def softmax(self, z):
        """
        Softmax 激活函数
        :param z: 线性变换结果
        :return: 概率分布
        """
        # 为了数值稳定性，减去每行的最大值
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def cross_entropy_loss(self, y_pred, y_true):
        """
        交叉熵损失函数
        :param y_pred: 预测值 (batch_size, num_classes)
        :param y_true: 真实标签 (batch_size,)
        :return: 平均损失值
        """
        batch_size = y_pred.shape[0]
        # 将真实标签转换为 one-hot 编码
        y_true_one_hot = np.eye(self.sizes[-1])[y_true]
        # 计算交叉熵损失
        loss = -np.sum(y_true_one_hot * np.log(y_pred + 1e-8)) / batch_size
        return loss
    
    def backward(self, x, y):
        """
        反向传播
        :param x: 输入数据 (batch_size, input_size)
        :param y: 真实标签 (batch_size,)
        """
        batch_size = x.shape[0]
        # 前向传播获取激活值
        y_pred = self.forward(x)
        
        # 存储梯度
        self.dW = [np.zeros_like(w) for w in self.weights]
        self.db = [np.zeros_like(b) for b in self.biases]
        
        # 计算输出层误差
        # 对于 softmax + cross-entropy，误差简化为 (y_pred - y_true)
        # 数学原理：
        # 1. 交叉熵损失函数: L = -Σ(y_true * log(y_pred))
        # 2. Softmax 函数: y_pred_i = exp(z_i) / Σ(exp(z_j))
        # 3. 对损失函数关于输出层输入 z 的偏导数为: ∂L/∂z = y_pred - y_true
        y_true_one_hot = np.eye(self.sizes[-1])[y]
        delta = (y_pred - y_true_one_hot) / batch_size
        
        # 计算输出层梯度
        # 权重梯度: ∂L/∂W = a^T * δ
        # 偏置梯度: ∂L/∂b = Σ(δ, axis=0)
        # 其中 a 是前一层的激活值，δ 是当前层的误差
        self.dW[-1] = np.dot(self.activations[-2].T, delta)
        self.db[-1] = np.sum(delta, axis=0, keepdims=True)
        
        # 反向传播到隐藏层
        # 对于每个隐藏层，从输出层向前计算梯度
        for l in range(2, self.num_layers):
            # 计算当前层的误差
            # δ^l = (W^(l+1))^T * δ^(l+1) ⊙ σ'(z^l)
            # 其中 ⊙ 表示逐元素相乘，σ' 是激活函数的导数
            # 这里使用 ReLU 激活函数，其导数为:
            # relu'(z) = 1 if z > 0 else 0
            delta = np.dot(delta, self.weights[-l+1].T) * self.relu_derivative(self.activations[-l])
            
            # 计算梯度
            # 权重梯度: ∂L/∂W = a^T * δ
            # 偏置梯度: ∂L/∂b = Σ(δ, axis=0)
            self.dW[-l] = np.dot(self.activations[-l-1].T, delta)
            self.db[-l] = np.sum(delta, axis=0, keepdims=True)
    
    def update_parameters(self, learning_rate):
        """
        更新网络参数
        :param learning_rate: 学习率
        """
        for i in range(self.num_layers - 1):
            self.weights[i] -= learning_rate * self.dW[i]
            self.biases[i] -= learning_rate * self.db[i]

# 使用示例
if __name__ == "__main__":
    # 加载MNIST数据集
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

    # 创建一个简单的神经网络，输入层784个神经元，隐藏层64个，输出层10个
    net = Network([784, 64, 10])
    
    # 训练网络
    epochs = 5
    learning_rate = 0.01
    losses = []

    #训练前的准确率
    print("训练前的准确率:")
    acc = 0
    for data, label in test_loader:
        data_np = data.numpy().reshape(data.shape[0], -1)
        label_np = label.numpy()
        
        # 前向传播
        output = net.forward(data_np)
        
        # 计算准确率
        predictions = np.argmax(output, axis=1)
        accuracy = np.sum(predictions == label_np)
        acc += accuracy
    print(f"准确率: {acc/len(test_dataset)*100:.2f}%")
        
    
    with tqdm(total=epochs) as pbar:
        for epoch in range(epochs):
            for data, label in train_loader:
                    
                # 将数据从 PyTorch 张量转换为 NumPy 数组，并展平
                # 原始数据形状: (batch_size, 1, 28, 28)
                # 展平后形状: (batch_size, 784)
                data_np = data.numpy().reshape(data.shape[0], -1)
                label_np = label.numpy()
                
                # 前向传播
                output = net.forward(data_np)
                
                # 计算损失
                loss = net.cross_entropy_loss(output, label_np)
                pbar.set_description(f"损失: {loss:.4f}")
                losses.append(loss)
                
                # 反向传播
                net.backward(data_np, label_np)
                
                # 更新参数
                net.update_parameters(learning_rate)
            pbar.update(1)

    #loss曲线
    plt.plot(losses)
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig('loss.png')
    
    # 在一个小批次上评估最终性能
    acc = 0
    for data, label in test_loader:
        data_np = data.numpy().reshape(data.shape[0], -1)
        label_np = label.numpy()
        
        # 前向传播
        output = net.forward(data_np)
        
        # 计算损失
        loss = net.cross_entropy_loss(output, label_np)
        
        # 计算准确率
        predictions = np.argmax(output, axis=1)
        accuracy = np.sum(predictions == label_np)
        acc += accuracy
    
    print(f"最终损失: {loss:.4f}")
    print(f"最终准确率: {acc/len(test_dataset)*100:.2f}%")
        
