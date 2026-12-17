# 实验七：ResNet残差网络与迁移学习

**202410315058-姚钧耀**

## 一、实验目的

本次实验基于 ResNet-18 官方网络架构及其预训练权重，以 MNIST/FashionMNIST 数据集为分类任务构建分类模型。实验通过加载预训练的 ResNet-18 模型，旨在加深对残差网络结构特点及迁移学习基本原理的理解，掌握模型结构分析、训练评估、混淆矩阵可视化以及预训练权重对收敛性能影响的分析方法。

## 二、实验内容

### 1. 导入必要库

- `torch`：PyTorch 深度学习框架核心库，提供张量操作与 GPU 加速
- `torch.nn`：PyTorch 的神经网络模块，包含各种层、损失函数和模型定义类
- `torch.optim`：优化算法模块，提供 SGD、Adam 等优化器
- `torch.nn.functional`：包含神经网络相关的函数式接口，如激活函数、损失函数等
- `torch.utils.data`：从原始数据集中按照索引抽取子集，用于减少数据规模
- `torchvision`：PyTorch 的计算机视觉库，提供 datasets、transforms、models
- `matplotlib.pyplot`：数据可视化库
- `torchsummary`：用于打印模型结构与每层参数量
- `sklearn.metrics`：用于计算分类任务的混淆矩阵
- `seaborn`：用于以热力图形式展示混淆矩阵
- `numpy`：常用数学库

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Subset
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from torchsummary import summary
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np
2. 设置超参数和设备
batch_size = 16：每次训练同时处理 16 个样本

epochs = 10：模型训练 10 轮

device：有 GPU 则使用 GPU 加速，否则使用 CPU

python
batch_size = 16
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
3. 加载数据
ResNet-18 预训练权重的标准输入为 224×224 三通道图像，因此需对原始 28×28 单通道 MNIST 图像进行 Resize 和 Grayscale 转换。

python
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST(
    root='data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST(
    root='data', train=False, download=True, transform=transform)

n = 5  # 使用 1/n 数据
rng = np.random.default_rng(42)

train_idx = rng.choice(len(train_full), len(train_full)//n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full)//n, replace=False)

train_dataset = Subset(train_full, train_idx)
test_dataset = Subset(test_full, test_idx)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True)

test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False)
4. 导入官方模型
python
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-5)
summary(model, input_size=(3, 224, 224))
模型结构摘要：

输入：3×224×224

第一层特征提取：Conv2d + BatchNorm2d + ReLU + MaxPool2d

8 个 BasicBlock 残差模块

每两个残差块后通道数翻倍（64 → 128 → 256 → 512），特征图尺寸减半（56×56 → 28×28 → 14×14 → 7×7）

最后线性分类层输出 10 类

5. 训练及测试
python
accs, losses = [], []
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
测试阶段：

python
model.eval()
correct = 0
total_loss = 0.0
all_preds = []
all_labels = []
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += F.cross_entropy(out, y).item()
        preds = out.argmax(1)
        correct += (preds == y).sum().item()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

acc = correct / len(test_dataset)
avg_loss = total_loss / len(test_loader)
accs.append(acc)
losses.append(avg_loss)
print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f} Acc: {acc:.4f}")
输出结果：

text
Epoch [1/10] Loss: 0.3548 Acc: 0.8820
Epoch [2/10] Loss: 0.2839 Acc: 0.9075
Epoch [3/10] Loss: 0.2578 Acc: 0.9120
Epoch [4/10] Loss: 0.2396 Acc: 0.9165
Epoch [5/10] Loss: 0.2322 Acc: 0.9235
Epoch [6/10] Loss: 0.2252 Acc: 0.9275
Epoch [7/10] Loss: 0.2258 Acc: 0.9280
Epoch [8/10] Loss: 0.2327 Acc: 0.9240
Epoch [9/10] Loss: 0.2393 Acc: 0.9285
Epoch [10/10] Loss: 0.2451 Acc: 0.9270
6. 可视化训练结果
python
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(losses, marker='o')
plt.title("Test Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(accs, marker='o')
plt.title("Test Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.savefig("res/resnet18_loss_acc.png")
plt.show()
7. 混淆矩阵
python
class_names = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("res/resnet18_confusion_matrix.png")
plt.show()
8. 迁移学习对比
有预训练权重模型使用学习率 1e-4，无预训练权重模型使用学习率 1e-3。

python
def train_model(use_pretrained=True):
    if use_pretrained:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        lr = 1e-4
    else:
        model = models.resnet18(weights=None)
        lr = 1e-3
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # ... 训练与测试循环
对比结果：

text
              无预训练权重                          有预训练权重
Epoch [1/10]  Loss: 0.5782  Acc: 0.7970    | Epoch [1/10]  Loss: 0.5062  Acc: 0.8410
Epoch [2/10]  Loss: 0.5282  Acc: 0.8120    | Epoch [2/10]  Loss: 0.3746  Acc: 0.8780
Epoch [3/10]  Loss: 0.4549  Acc: 0.8430    | Epoch [3/10]  Loss: 0.3229  Acc: 0.8930
Epoch [4/10]  Loss: 0.4038  Acc: 0.8530    | Epoch [4/10]  Loss: 0.3200  Acc: 0.9030
Epoch [5/10]  Loss: 0.4153  Acc: 0.8560    | Epoch [5/10]  Loss: 0.2858  Acc: 0.9040
Epoch [6/10]  Loss: 0.4488  Acc: 0.8560    | Epoch [6/10]  Loss: 0.2880  Acc: 0.9070
Epoch [7/10]  Loss: 0.4476  Acc: 0.8630    | Epoch [7/10]  Loss: 0.2875  Acc: 0.8990
Epoch [8/10]  Loss: 0.4234  Acc: 0.8760    | Epoch [8/10]  Loss: 0.2926  Acc: 0.9000
Epoch [9/10]  Loss: 0.5127  Acc: 0.8530    | Epoch [9/10]  Loss: 0.2872  Acc: 0.9040
Epoch [10/10] Loss: 0.5847  Acc: 0.8610    | Epoch [10/10] Loss: 0.3030  Acc: 0.9090
```
## 三、实验结果与分析

### 1. 模型结构分析

ResNet-18 保留了原始的特征提取层：`Conv2d + BatchNorm2d + ReLU + MaxPool2d`，随后是 8 个 `BasicBlock` 残差模块。每个残差块内包含两层卷积 + 归一 + 激活，并通过恒等映射或 1×1 卷积进行快捷连接。正是由于残差连接缓解了梯度消失和性能退化，网络才能逐阶段降低特征图分辨率、增加通道数并稳定训练。

### 2. 预训练模型训练结果

- 收敛速度快，前 5 个 Epoch 完成主要性能提升
- 后期轻微波动属正常现象，因随机选择 20% 数据训练和测试
- 测试损失前期快速下降，准确率后期稳定，说明泛化能力较好

### 3. 混淆矩阵分析

- 对角线数值普遍较高，多数类别分类精度较高
- 0 和 6 常被误分，存在少量跨类别误分，但数量有限
- 整体分类效果达标

### 4. 迁移学习对比分析

- 迁移学习模型收敛速度明显更快，初始准确率较高，损失保持在较低范围
- 无预训练模型从零开始训练，精度低、损失波动大，收敛缓慢且不稳定
- 说明迁移学习能利用大规模数据学到的通用特征，在小数据场景下具有明显优势

## 四、实验总结与心得

### 1. 技术收获

- **残差网络结构**：通过 `summary` 打印网络结构，理解了 ResNet-18 由多层卷积和多个残差块组成，跳跃连接封装在 `BasicBlock` 内部，使网络加深的同时保持训练稳定。
- **迁移学习**：预训练权重模型在训练初期就有较好性能，无预训练模型收敛较慢、准确率较低，说明迁移学习在小数据集任务中优势明显。
- **模型评估**：通过混淆矩阵定位易错类别，掌握了分类模型评估方法。

### 2. 实践体会

- **数据预处理**：预训练模型输入要求 224×224 三通道，必须对 MNIST 图像进行 Resize 和 Grayscale 转换。
- **学习率选择**：有预训练权重用较小学习率 `1e-4`，无预训练权重用较大学习率 `1e-3`，避免破坏已有权重。
- **小数据抽样**：随机抽取部分数据导致后期准确率轻微波动，体现了迁移学习在小数据场景下的价值。

总体来看，本次实验让我对 ResNet 网络结构和迁移学习方法有了更清楚的理解，也提升了训练深度学习模型的实际能力，为后续实验和课程学习打下了基础。
