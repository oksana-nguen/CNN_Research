import torch.nn as nn

class SmallCNN(nn.Module):
  def __init__(self):
    super().__init__()

    self.block1=nn.Sequential(
      nn.Conv2d(3,32,kernel_size=3, padding=1),
      nn.BatchNorm2d(32),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size=2,stride=2)
    )
    self.block2=nn.Sequential(
      nn.Conv2d(32,64, kernel_size=3,padding=1),
      nn.BatchNorm2d(64),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size=2, stride=2)
    )
    self.block3=nn.Sequential(
      nn.Conv2d(64,128, kernel_size=3, padding=1),
      nn.BatchNorm2d(128),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size=2,stride=2)
    )
    self.classifier = nn.Sequential(
      nn.Flatten(),
      nn.Linear(2048,128),
      nn.ReLU(),
      nn.Dropout(p=0.3),
      nn.Linear(128,10)
    )
  def forward(self,x):
    x=self.block1(x)
    x=self.block2(x)
    x=self.block3(x)
    x=self.classifier(x)
    return x
