#设计思路：数据加载-->创建网络训练结构-->训练-->计算损失-->利用优化器优化参数-->测试-->推理发布

import torch
import torch.nn as nn
import torchvision.transforms as transforms_1
import torchvision.datasets as datasets_1
import torch.utils.data as data_utils_1
from CNN import CNN

# 1.数据加载
transform = transforms_1.Compose([
    transforms_1.ToTensor(),
    transforms_1.Normalize((0.1307,), (0.3081,))
])

train_data_1 = datasets_1.MNIST(
  root = "mnist",
  train = True,
  transform = transform,
  download = True
)

test_data_1 = datasets_1.MNIST(
  root = "mnist",
  train = False,
  transform = transform,
  download = True
)

BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 5 

# 2.分批加载
train_loader_1 = data_utils_1.DataLoader(dataset = train_data_1,
                                          batch_size = BATCH_SIZE,
                                          shuffle = True)

test_loader_1 = data_utils_1.DataLoader(dataset = test_data_1,
                                          batch_size = BATCH_SIZE,
                                          shuffle = False) # 测试时通常不打乱

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"正在使用 {device} 进行计算...")

model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 4. 训练模型 ---
print("="*20)
print("开始训练...")

model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

#训练过程部分 
for epoch in range(10):
    model.train()
    for i,(images,labels) in enumerate(train_loader_1):
      images = images.to(device)
      labels = labels.to(device)

      #前向传播
      outputs = model(images)
      #传入输出层节点和真实标签来计算损失函数
      loss = criterion(outputs, labels)
      #清空梯度
      optimizer.zero_grad()
      #反向传播过程部分
      loss.backward()
      optimizer.step()
      
      if (i+1) % 200 == 0:
          print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Step [{i+1}/{len(train_loader_1)}], Loss: {loss.item():.4f}')
print("训练完成!")
print("="*20)

# --- 5. 测试模型 ---
print("开始测试...")
model.eval() # 切换到评估模式，这会关闭 Dropout 等层
with torch.no_grad(): # 在该代码块下，所有计算都不会记录梯度，节省内存和计算资源
    correct = 0
    total = 0
    for images, labels in test_loader_1:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        # torch.max 返回 (最大值, 最大值对应的索引)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print(f'模型在 {total} 张测试图片上的准确率为: {100 * correct / total:.2f} %')
print("="*20)

# 6. 保存模型与推理 
# 保存模型的状态字典
model_path = "mnist_cnn.pth"
torch.save(model.state_dict(), model_path)
print(f"模型已保存到 {model_path}")

# 推理示例：从测试集中取一张图片进行预测
print("开始单张图片推理示例...")
# 加载模型 (模拟一个新程序)
inference_model = CNN()
inference_model.load_state_dict(torch.load(model_path))
inference_model.to(device)
inference_model.eval()

# 从测试集中获取一张图片和它的真实标签
image, label = test_data_1[0] 
# PyTorch 模型需要一个批次的输入, 为图片增加一个维度
image_batch = image.unsqueeze(0).to(device)

with torch.no_grad():
    output = inference_model(image_batch)
    _, prediction = torch.max(output, 1)

print(f"真实标签: {label}")
print(f"模型预测: {prediction.item()}")
print("="*20)


      
