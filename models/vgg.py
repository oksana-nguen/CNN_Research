import torch.nn as nn

from torchvision.models import vgg11_bn

def create_vgg11():
  model = vgg11_bn(weights=None)

  model.avgpool=nn.AdaptiveAvgPool2d((1,1))

  model.classifier = nn.Sequential(
      nn.Linear(512,256),
      nn.ReLU(),
      nn.Dropout(p=0.3),
      nn.Linear(256,128),
      nn.ReLU(),
      nn.Dropout(p=0.3),
      nn.Linear(128,10)
  )

  return model
