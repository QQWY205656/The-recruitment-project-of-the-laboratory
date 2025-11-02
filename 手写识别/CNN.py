
import torch

class CNN(torch.nn.Module):  #使用module模块中任意函数和属性
  def __init__(self):    #构造函数
    super(CNN,self).__init__()    #继承父类的构造函数
    self.conv = torch.nn.Sequential(
      #1.卷积操作 卷积层，32次卷积操作，提取特征，通过滑动窗口扫描，在图像中寻找特定的局部特征（如边缘、角点），
      # 并生成标示这些特征位置的“特征地图”。
      torch .nn.Conv2d(in_channels = 1,out_channels = 32,kernel_size = 5
      ,padding = 2),   #h2 = (28-5=2*2)/1+1=28  w2 = 28 
      #2.归一化  BN层， 去掉量纲影响，回归本质
      torch.nn.BatchNorm2d(32),
      #3.激活层，Relu函数
      torch.nn.ReLU(),
      #4.最大池化  提取重点，精简和降维，减小数据尺寸并增强模型的稳定性                  
      torch.nn.MaxPool2d(2)   
    )
    #fc层
    self.fc = torch.nn.Linear(in_features=14*14*32,out_features=10)

  def forward(self,x):
        out = self.conv(x)  #通过卷积层和池化层
        out = out.view(out.size(0),-1)  #输出展平  图像数据展开成一维，每一条数据都要展开   输入的张量(n,c,h,w)      
        out = self.fc(out)  #通过全连接层
        return out
