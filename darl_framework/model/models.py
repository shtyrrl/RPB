import torch
from base import BaseModel
from .fb_resnets import ResNet
from .fb_resnets import Expert_ResNet
from .LDAM_DRW_resnets import expert_resnet_cifar
from .LDAM_DRW_resnets import resnet_cifar
from .LDAM_DRW_resnets import expert_resnet_cifar_GLMC


class Model(BaseModel):
    requires_target = False

    def __init__(self, num_classes, backbone_class=None):
        super().__init__()
        if backbone_class is not None: # Do not init backbone here if None
            self.backbone = backbone_class(num_classes)

    def _hook_before_iter(self):
        self.backbone._hook_before_iter()

    def forward(self, x, mode=None):
        x = self.backbone(x)

        assert mode is None
        return x

class EAModel(BaseModel):
    requires_target = True

    def __init__(self, num_classes, backbone_class=None):
        super().__init__()
        if backbone_class is not None: # Do not init backbone here if None
            self.backbone = backbone_class(num_classes)

    def _hook_before_iter(self):
        self.backbone._hook_before_iter()

    def forward(self, x, target=None, mode=None):
        x = self.backbone(x, target)

        assert mode is None
        
        return x

class ResNet10(Model):
    def __init__(self, num_classes, reduce_dimension=False, layer3_output_dim=None, 
                 layer4_output_dim=None, use_norm=False, num_experts=1, **kwargs):
        super().__init__(num_classes, None)
        if num_experts == 1:
            self.backbone = ResNet.ResNet(ResNet.BasicBlock, [1, 1, 1, 1], dropout=None, 
                                          num_classes=num_classes, 
                                          use_norm=use_norm, 
                                          reduce_dimension=reduce_dimension, 
                                          layer3_output_dim=layer3_output_dim, 
                                          layer4_output_dim=layer4_output_dim, 
                                          **kwargs)
        else: 
            self.backbone = Expert_ResNet.ResNet(ResNet.BasicBlock, [1, 1, 1, 1], 
                                                 dropout=None, 
                                                 num_classes=num_classes, 
                                                 use_norm=use_norm, 
                                                 reduce_dimension=reduce_dimension, 
                                                 layer3_output_dim=layer3_output_dim, 
                                                 layer4_output_dim=layer4_output_dim, 
                                                 num_experts=num_experts, 
                                                 **kwargs)

class ResNet18(Model):
    """CIFAR-adapted ResNet-18 with the same multi-expert API as ResNet32."""

    def __init__(self, num_classes, reduce_dimension=False, layer3_output_dim=None,
                 layer4_output_dim=None, use_norm=False, num_experts=1, **kwargs):
        super().__init__(num_classes, None)
        common_args = {
            "dropout": None,
            "num_classes": num_classes,
            "use_norm": use_norm,
            "reduce_dimension": reduce_dimension,
            "layer3_output_dim": layer3_output_dim,
            "layer4_output_dim": layer4_output_dim,
            "cifar_stem": True,
            **kwargs,
        }
        if num_experts == 1:
            self.backbone = ResNet.ResNet(
                ResNet.BasicBlock, [2, 2, 2, 2], **common_args
            )
        else:
            self.backbone = Expert_ResNet.ResNet(
                Expert_ResNet.BasicBlock,
                [2, 2, 2, 2],
                num_experts=num_experts,
                **common_args,
            )

class ResNet32(Model): # From LDAM_DRW
    def __init__(self, num_classes, reduce_dimension=False, 
                 layer2_output_dim=None, layer3_output_dim=None, 
                 use_norm=False, num_experts=1, **kwargs):
        super().__init__(num_classes, None)
        if num_experts == 1:
            self.backbone = resnet_cifar.ResNet_s(resnet_cifar.BasicBlock, 
                                                  [5, 5, 5], 
                                                  num_classes=num_classes, 
                                                  reduce_dimension=reduce_dimension, 
                                                  layer2_output_dim=layer2_output_dim, 
                                                  layer3_output_dim=layer3_output_dim, 
                                                  use_norm=use_norm, 
                                                  **kwargs)
        else:
            self.backbone = expert_resnet_cifar.ResNet_s(expert_resnet_cifar.BasicBlock, 
                                                         [5, 5, 5], 
                                                         num_classes=num_classes, 
                                                         reduce_dimension=reduce_dimension, 
                                                         layer2_output_dim=layer2_output_dim, 
                                                         layer3_output_dim=layer3_output_dim, 
                                                         use_norm=use_norm, 
                                                         num_experts=num_experts, 
                                                         **kwargs)

class ResNet32_GLMC(Model): # From LDAM_DRW
    def __init__(self, num_classes, reduce_dimension=False, ood=False,
                 layer2_output_dim=None, layer3_output_dim=None, 
                 use_norm=False, num_experts=1, **kwargs):
        if ood: 
            num_classes += 1
        super().__init__(num_classes, None)
        if num_experts == 1:
            self.backbone = resnet_cifar_GLMC.ResNet_s(resnet_cifar_GLMC.BasicBlock, 
                                                  [5, 5, 5], 
                                                  num_classes=num_classes, 
                                                  reduce_dimension=reduce_dimension, 
                                                  layer2_output_dim=layer2_output_dim, 
                                                  layer3_output_dim=layer3_output_dim, 
                                                  use_norm=use_norm, 
                                                  **kwargs)
        else:
            self.backbone = expert_resnet_cifar_GLMC.ResNet_s(expert_resnet_cifar_GLMC.BasicBlock, 
                                                              [5, 5, 5], 
                                                              num_classes=num_classes, 
                                                              reduce_dimension=reduce_dimension, 
                                                              layer2_output_dim=layer2_output_dim, 
                                                              layer3_output_dim=layer3_output_dim, 
                                                              use_norm=use_norm, 
                                                              num_experts=num_experts, 
                                                              **kwargs)



class ResNet50(Model):
    def __init__(self, num_classes, reduce_dimension=False, layer3_output_dim=None, 
                 layer4_output_dim=None, use_norm=False, num_experts=1, **kwargs):
        super().__init__(num_classes, None)
        if num_experts == 1:
            self.backbone = ResNet.ResNet(ResNet.Bottleneck, [3, 4, 6, 3], dropout=None, 
                                          num_classes=num_classes, 
                                          reduce_dimension=reduce_dimension, 
                                          layer3_output_dim=layer3_output_dim, 
                                          layer4_output_dim=layer4_output_dim, 
                                          use_norm=use_norm, 
                                          **kwargs)
        else:
            self.backbone = Expert_ResNet.ResNet(Expert_ResNet.Bottleneck, [3, 4, 6, 3], 
                                                 dropout=None, 
                                                 num_classes=num_classes, 
                                                 reduce_dimension=reduce_dimension, 
                                                 layer3_output_dim=layer3_output_dim, 
                                                 layer4_output_dim=layer4_output_dim, 
                                                 use_norm=use_norm, 
                                                 num_experts=num_experts, 
                                                 **kwargs)
