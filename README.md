# pytorch 框架  利用reset18-50，vgg11-19，densenet等总共21个模型   如何训练花卉分类数据集 24类的花卉  建立基于深度学习的花卉图像分类系 统并使用pyqt界面

以下文字及代码仅供参考学习使用。

基于深度学习的花卉图像分类
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/811391262fe346a1aa1256f22564c2ee.png)

建立预实现目标
数据集：24个类别的花卉图像，如桔梗，油菜花，狗尾草等，每个类别为2000左右图像数量
模型：reset18-50，vgg11-19，densenet等总共21个模型
结果：每个模型训练50个周期，均输出了训练loss，验证loss，训练准确度等指标，每个模型的测试集评估结果均保存在csv文件中
界面：使用pyqt设计了可视化的界面
框架：pytorch
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4b3197eec7ea4bddb883d809c3cc31a2.png)

**花卉数据集
一共包含了47770张图片，分为24类，每一类包含了2500张图片，图片的尺寸为224x224。
具体分类为鬼针草、桔梗、石龙芮、全叶马兰、婆婆纳、三叶草、旋覆花、绣球小冠花、狗尾草、一年蓬、剑叶金鸡菊、滨菊、射干、三角梅、马鞭草、油菜花、蒲公英、两色金鸡菊、全缘金光菊、蓝蓟、曼陀罗、诸葛菜、千屈菜、狼尾草。**

如何实现完整的 **基于深度学习的花卉图像分类系统**，包括：预先实现目标所需要环境

- 数据集：24类花卉，每类约2000张图像（总计约47770张），尺寸为 224x224；
- 模型：ResNet18、ResNet50、VGG11~19、DenseNet 等共21个经典模型；
- 训练：每个模型训练50个epoch，记录训练loss、验证loss、准确率等指标；
- 结果保存：将每个模型的测试结果保存为CSV文件；
- 界面：使用 PyQt 设计可视化界面，用于图像上传与预测显示。

---

## ✅ 整体流程概览

```
数据准备
│
├── 图像预处理（归一化、增强）
├── 划分训练/验证/测试集
│
模型定义
│
├── 加载多个经典CNN模型（如 ResNet、VGG、DenseNet）
├── 修改输出层以适配24类
│
训练循环
│
├── 多epoch训练，记录 loss 和 accuracy
├── 使用 scheduler 调整学习率
├── 保存最佳模型权重
│
评估与记录
│
├── 在测试集上评估模型性能
├── 将结果写入 CSV 文件
│
PyQt 可视化界面
│
└── 图像上传、结果显示、模型选择等功能
```

---

# 📦 1. 环境准备

```bash
pip install torch torchvision pandas matplotlib tqdm PyQt5 scikit-learn
```

---

# 📁 2. 数据集结构要求

你的数据集应组织如下：

```
flowers_dataset/
├── class1_name/
│   ├── img1.jpg
│   └── ...
├── class2_name/
│   ├── img1.jpg
│   └── ...
...
└── class24_name/
    ├── img1.jpg
    └── ...
```

---

# 🧹 3. 数据加载与划分

```python
import os
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split

# 数据增强和标准化
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 数据集路径
data_dir = 'flowers_dataset'
dataset = datasets.ImageFolder(data_dir, transform=transform)

# 划分训练、验证、测试集 (70%, 15%, 15%)
train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

# DataLoader
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

print("Number of classes:", len(dataset.classes))
print("Class names:", dataset.classes)
```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/49731ad594e640d9b3f23b99e2cbf226.png)

# 🤖 4. 定义多种模型（ResNet、VGG、DenseNet）

创建函数来根据名字返回对应的模型：

```python
from torchvision import models
import torch.nn as nn

def get_model(model_name, num_classes=24):
    model_dict = {
        'resnet18': models.resnet18(pretrained=True),
        'resnet34': models.resnet34(pretrained=True),
        'resnet50': models.resnet50(pretrained=True),
        'vgg11': models.vgg11_bn(pretrained=True),
        'vgg13': models.vgg13_bn(pretrained=True),
        'vgg16': models.vgg16_bn(pretrained=True),
        'vgg19': models.vgg19_bn(pretrained=True),
        'densenet121': models.densenet121(pretrained=True),
        'densenet161': models.densenet161(pretrained=True),
        'densenet169': models.densenet169(pretrained=True),
        'densenet201': models.densenet201(pretrained=True),
        'mobilenet_v2': models.mobilenet_v2(pretrained=True),
        'mobilenet_v3_small': models.mobilenet_v3_small(pretrained=True),
        'mobilenet_v3_large': models.mobilenet_v3_large(pretrained=True),
        'shufflenet_v2_x1_0': models.shufflenet_v2_x1_0(pretrained=True),
        'squeezenet1_0': models.squeezenet1_0(pretrained=True),
        'googlenet': models.googlenet(pretrained=True),
        'inception_v3': models.inception_v3(pretrained=True),
        'alexnet': models.alexnet(pretrained=True),
        'wide_resnet50_2': models.wide_resnet50_2(pretrained=True),
        'resnext50_32x4d': models.resnext50_32x4d(pretrained=True),
    }

    if model_name in model_dict:
        model = model_dict[model_name]
    else:
        raise ValueError(f"Model {model_name} not supported.")

    # 修改最后一层全连接层
    if 'fc' in dir(model):  # ResNet
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif 'classifier' in dir(model):  # VGG / DenseNet
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif 'heads' in dir(model):  # Inception
        model.heads[0] = nn.Linear(model.heads[0].in_features, num_classes)

    return model
```

---

# ⚙️ 5. 模型训练函数

```python
import torch
import torch.optim as optim
from torch.optim import lr_scheduler
from tqdm import tqdm
import pandas as pd
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_model(model_name, model, train_loader, val_loader, epochs=50, save_path='results'):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    results = []

    best_acc = 0.0
    for epoch in range(epochs):
        print(f'Training {model_name} | Epoch {epoch+1}/{epochs}')

        # Training phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        with tqdm(train_loader, desc=f'{model_name} Train') as pbar:
            for inputs, labels in pbar:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                _, preds = torch.max(outputs, 1)
                correct_train += (preds == labels).sum().item()
                total_train += labels.size(0)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)

        train_acc = correct_train / total_train
        train_loss = running_loss / total_train

        # Validation phase
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)
                val_loss += loss.item() * inputs.size(0)

        val_acc = correct_val / total_val
        val_loss /= total_val

        scheduler.step()

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(save_path, f'{model_name}_best.pth'))

        results.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_acc': train_acc,
            'val_acc': val_acc
        })

    # Save results to CSV
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(save_path, f'{model_name}.csv'), index=False)

    return best_acc
```

---

# 📊 6. 测试集评估

```python
def evaluate_model(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total
```

---

# 📝 7. 所有模型训练主程序

```python
model_names = [
    'resnet18', 'resnet34', 'resnet50',
    'vgg11', 'vgg13', 'vgg16', 'vgg19',
    'densenet121', 'densenet161', 'densenet169', 'densenet201',
    'mobilenet_v2', 'mobilenet_v3_small', 'mobilenet_v3_large',
    'shufflenet_v2_x1_0', 'squeezenet1_0', 'googlenet',
    'inception_v3', 'alexnet', 'wide_resnet50_2', 'resnext50_32x4d'
]

all_results = []

for model_name in model_names:
    print(f"\n{'-'*50}\nTraining model: {model_name}")
    model = get_model(model_name)
    best_acc = train_model(model_name, model, train_loader, val_loader, epochs=50)
    test_acc = evaluate_model(model, test_loader, device)
    all_results.append({
        'model': model_name,
        'best_val_acc': best_acc,
        'test_acc': test_acc
    })
    print(f"Test Accuracy of {model_name}: {test_acc:.4f}")

# 保存所有模型结果到总表
df_all = pd.DataFrame(all_results)
df_all.to_csv('results/all_models_results.csv', index=False)
```

---

# 🖥️ 8. PyQt 可视化界面（简版）

```python
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QPushButton, QFileDialog, QVBoxLayout
from PyQt5.QtGui import QPixmap
import sys
import torch
from torchvision import transforms
from PIL import Image

class FlowerClassifierApp(QWidget):
    def __init__(self, model, dataset):
        super().__init__()
        self.model = model
        self.dataset = dataset
        self.initUI()

    def initUI(self):
        self.setWindowTitle('花卉图像分类器')
        self.resize(400, 400)

        self.image_label = QLabel(self)
        self.result_label = QLabel("请上传图片", self)
        self.upload_button = QPushButton('上传图片', self)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(self.result_label)
        layout.addWidget(self.upload_button)
        self.setLayout(layout)

        self.upload_button.clicked.connect(self.load_image)

    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, '选择图片', '', 'Image Files (*.png *.jpg *.jpeg)')
        if file_name:
            image = Image.open(file_name).convert('RGB')
            pixmap = QPixmap(file_name).scaled(224, 224)
            self.image_label.setPixmap(pixmap)

            # 预处理
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            input_tensor = transform(image).unsqueeze(0).to(device)

            # 推理
            self.model.eval()
            with torch.no_grad():
                output = self.model(input_tensor)
                _, pred = torch.max(output, 1)
                class_name = self.dataset.classes[pred.item()]
                self.result_label.setText(f'预测结果：{class_name}')
```

---

# 🧪 启动应用示例

```python
if __name__ == '__main__':
    # 加载任意一个训练好的模型
    model_name = 'resnet18'
    model = get_model(model_name)
    model.load_state_dict(torch.load(f'results/{model_name}_best.pth'))
    model = model.to(device)

    app = QApplication(sys.argv)
    ex = FlowerClassifierApp(model, dataset)
    ex.show()
    sys.exit(app.exec_())
```

---


根据你提供的项目结构和代码片段，我将为你构建一个完整的基于卷积神经网络的花卉识别图像分类项目的结构代码。这个项目包括数据加载、模型训练、评估、可视化界面等模块。

### 项目结构

```
基于卷积神经网络的花卉识别图像分类
├── code
│   ├── data_loader.py
│   ├── evaluator.py
│   ├── main.py
│   ├── model_builder.py
│   ├── plot.py
│   ├── trainer.py
│   ├── utils.py
│   └── QT.py
├── dataset
│   └── flowers_dataset
├── paper
├── results
├── trainlog
└── weights
```

### 1. `data_loader.py` - 数据加载与预处理

```python
import os
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split

def get_data_loaders(data_dir='dataset/flowers_dataset', batch_size=64):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = datasets.ImageFolder(data_dir, transform=transform)
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, test_loader, dataset.classes
```

### 2. `model_builder.py` - 模型定义

```python
from torchvision import models
import torch.nn as nn

def get_model(model_name, num_classes=24):
    model_dict = {
        'resnet18': models.resnet18(pretrained=True),
        'resnet34': models.resnet34(pretrained=True),
        'resnet50': models.resnet50(pretrained=True),
        'vgg11': models.vgg11_bn(pretrained=True),
        'vgg13': models.vgg13_bn(pretrained=True),
        'vgg16': models.vgg16_bn(pretrained=True),
        'vgg19': models.vgg19_bn(pretrained=True),
        'densenet121': models.densenet121(pretrained=True),
        'densenet161': models.densenet161(pretrained=True),
        'densenet169': models.densenet169(pretrained=True),
        'densenet201': models.densenet201(pretrained=True),
        'mobilenet_v2': models.mobilenet_v2(pretrained=True),
        'mobilenet_v3_small': models.mobilenet_v3_small(pretrained=True),
        'mobilenet_v3_large': models.mobilenet_v3_large(pretrained=True),
        'shufflenet_v2_x1_0': models.shufflenet_v2_x1_0(pretrained=True),
        'squeezenet1_0': models.squeezenet1_0(pretrained=True),
        'googlenet': models.googlenet(pretrained=True),
        'inception_v3': models.inception_v3(pretrained=True),
        'alexnet': models.alexnet(pretrained=True),
        'wide_resnet50_2': models.wide_resnet50_2(pretrained=True),
        'resnext50_32x4d': models.resnext50_32x4d(pretrained=True),
    }

    if model_name in model_dict:
        model = model_dict[model_name]
    else:
        raise ValueError(f"Model {model_name} not supported.")

    if 'fc' in dir(model):  # ResNet
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif 'classifier' in dir(model):  # VGG / DenseNet
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif 'heads' in dir(model):  # Inception
        model.heads[0] = nn.Linear(model.heads[0].in_features, num_classes)

    return model
```

### 3. `trainer.py` - 模型训练

```python
import torch
import torch.optim as optim
from torch.optim import lr_scheduler
from tqdm import tqdm
import pandas as pd
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_model(model_name, model, train_loader, val_loader, epochs=50, save_path='results'):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    results = []

    best_acc = 0.0
    for epoch in range(epochs):
        print(f'Training {model_name} | Epoch {epoch+1}/{epochs}')

        # Training phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        with tqdm(train_loader, desc=f'{model_name} Train') as pbar:
            for inputs, labels in pbar:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                _, preds = torch.max(outputs, 1)
                correct_train += (preds == labels).sum().item()
                total_train += labels.size(0)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)

        train_acc = correct_train / total_train
        train_loss = running_loss / total_train

        # Validation phase
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)
                val_loss += loss.item() * inputs.size(0)

        val_acc = correct_val / total_val
        val_loss /= total_val

        scheduler.step()

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(save_path, f'{model_name}_best.pth'))

        results.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_acc': train_acc,
            'val_acc': val_acc
        })

    # Save results to CSV
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(save_path, f'{model_name}.csv'), index=False)

    return best_acc
```

### 4. `evaluator.py` - 模型评估

```python
def evaluate_model(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total
```

### 5. `main.py` - 主程序

```python
import os
from code.data_loader import get_data_loaders
from code.model_builder import get_model
from code.trainer import train_model
from code.evaluator import evaluate_model

model_names = [
    'resnet18', 'resnet34', 'resnet50',
    'vgg11', 'vgg13', 'vgg16', 'vgg19',
    'densenet121', 'densenet161', 'densenet169', 'densenet201',
    'mobilenet_v2', 'mobilenet_v3_small', 'mobilenet_v3_large',
    'shufflenet_v2_x1_0', 'squeezenet1_0', 'googlenet',
    'inception_v3', 'alexnet', 'wide_resnet50_2', 'resnext50_32x4d'
]

all_results = []

train_loader, val_loader, test_loader, classes = get_data_loaders()

for model_name in model_names:
    print(f"\n{'-'*50}\nTraining model: {model_name}")
    model = get_model(model_name)
    best_acc = train_model(model_name, model, train_loader, val_loader, epochs=50)
    test_acc = evaluate_model(model, test_loader, device)
    all_results.append({
        'model': model_name,
        'best_val_acc': best_acc,
        'test_acc': test_acc
    })
    print(f"Test Accuracy of {model_name}: {test_acc:.4f}")

# 保存所有模型结果到总表
df_all = pd.DataFrame(all_results)
df_all.to_csv('results/all_models_results.csv', index=False)
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/953b4ab90fa24c0abf25c4399474e652.png)

### 6. `QT.py` - PyQt 可视化界面

```python
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QPushButton, QFileDialog, QVBoxLayout
from PyQt5.QtGui import QPixmap
import sys
import torch
from torchvision import transforms
from PIL import Image

class FlowerClassifierApp(QWidget):
    def __init__(self, model, dataset):
        super().__init__()
        self.model = model
        self.dataset = dataset
        self.initUI()

    def initUI(self):
        self.setWindowTitle('花卉图像分类器')
        self.resize(400, 400)

        self.image_label = QLabel(self)
        self.result_label = QLabel("请上传图片", self)
        self.upload_button = QPushButton('上传图片', self)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(self.result_label)
        layout.addWidget(self.upload_button)
        self.setLayout(layout)

        self.upload_button.clicked.connect(self.load_image)

    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, '选择图片', '', 'Image Files (*.png *.jpg *.jpeg)')
        if file_name:
            image = Image.open(file_name).convert('RGB')
            pixmap = QPixmap(file_name).scaled(224, 224)
            self.image_label.setPixmap(pixmap)

            # 预处理
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            input_tensor = transform(image).unsqueeze(0).to(device)

            # 推理
            self.model.eval()
            with torch.no_grad():
                output = self.model(input_tensor)
                _, pred = torch.max(output, 1)
                class_name = self.dataset.classes[pred.item()]
                self.result_label.setText(f'预测结果：{class_name}')

if __name__ == '__main__':
    # 加载任意一个训练好的模型
    model_name = 'resnet18'
    model = get_model(model_name)
    model.load_state_dict(torch.load(f'results/{model_name}_best.pth'))
    model = model.to(device)

    app = QApplication(sys.argv)
    ex = FlowerClassifierApp(model, dataset)
    ex.show()
    sys.exit(app.exec_())
```


