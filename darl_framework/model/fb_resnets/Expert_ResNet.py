"""Copyright (c) Facebook, Inc. and its affiliates.
All rights reserved.
This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
Portions of the source code are from the OLTR project which
notice below and in LICENSE in the root directory of
this source tree.
Copyright (c) 2019, Zhongqi Miao
All rights reserved.
"""

"""
加入了对专家的处理
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import autocast
from model.LDAM_DRW_resnets.shot_aware_expert_fusion import ShotAwareExpertFusion

def conv3x3(in_planes, out_planes, stride=1, groups=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False, groups=groups)

class NormedLinear(nn.Module):

    def __init__(self, in_features, out_features):
        super(NormedLinear, self).__init__()
        self.weight = nn.Parameter(torch.Tensor(in_features, out_features))
        self.weight.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)

    def forward(self, x):
        out = F.normalize(x, dim=1).mm(F.normalize(self.weight, dim=0))
        return out

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class BasicBlock_(nn.Module):
    """Grouped basic block used by the packed expert branches."""

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1):
        super(BasicBlock_, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride, groups=groups)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes, groups=groups)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out
    
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class Bottleneck_(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1):
        super(Bottleneck_, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False, groups=groups)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False, groups=groups)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False, groups=groups)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class ResNet(nn.Module):

    def __init__(
        self,
        block,
        layers,
        num_experts,
        dropout=None,
        num_classes=1000,
        use_norm=False,
        reduce_dimension=False,
        layer3_output_dim=None,
        layer4_output_dim=None,
        share_layer3=False,
        returns_feat=False,
        s=30,
        cls_num_list=None,
        tail_fusion_enabled=False,
        tail_fusion_use_bias=False,
        tail_fusion_use_temperature=False,
        fusion_bias_max=2.0,
        fusion_temperature_min=0.7,
        fusion_temperature_max=1.5,
        cifar_stem=False,
        **kwargs,
    ):
        self.inplanes = 64
        self.num_experts = num_experts
        print("ResNet num_experts: ", self.num_experts)
        super(ResNet, self).__init__()
        if cifar_stem:
            self.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
        else:
            self.conv1 = nn.Conv2d(
                3, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = (
            nn.Identity()
            if cifar_stem
            else nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.inplanes = self.next_inplanes
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.inplanes = self.next_inplanes

        self.share_layer3 = share_layer3

        if layer3_output_dim is None:
            if reduce_dimension:
                layer3_output_dim = 192 * self.num_experts
            else:
                layer3_output_dim = 256 * self.num_experts

        if layer4_output_dim is None:
            if reduce_dimension:
                layer4_output_dim = 384 * self.num_experts
            else:
                layer4_output_dim = 512 * self.num_experts

        block_ = BasicBlock_ if block.expansion == 1 else Bottleneck_
        self.inplanes = self.inplanes * self.num_experts
        if self.share_layer3:
            self.layer3 = self._make_layer_1(block_, layer3_output_dim, layers[2], stride=2)
        else:
            print("not share_layer3")
            self.layer3s = self._make_layer_1(block_, layer3_output_dim, layers[2], stride=2)
        self.inplanes = self.next_inplanes

        self.layer4s = self._make_layer_1(block_, layer4_output_dim, layers[3], stride=2)
        self.inplanes = self.next_inplanes
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.use_dropout = True if dropout else False

        if self.use_dropout:
            print('Using dropout.')
            self.dropout = nn.Dropout(p=dropout)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        if use_norm:
            self.linears = nn.ModuleList([NormedLinear(layer4_output_dim // self.num_experts* block.expansion, num_classes) for _ in range(num_experts)])
        else:
            self.linears = nn.ModuleList([nn.Linear(layer4_output_dim // self.num_experts * block.expansion, num_classes) for _ in range(num_experts)])
            s = 1
        
        self.s = s
        self.returns_feat = returns_feat
        self.tail_fusion_enabled = bool(tail_fusion_enabled)
        if self.tail_fusion_enabled:
            self.shot_fusion = ShotAwareExpertFusion(
                cls_num_list=cls_num_list,
                num_experts=num_experts,
                use_bias=tail_fusion_use_bias,
                use_temperature=tail_fusion_use_temperature,
                bias_max=fusion_bias_max,
                temperature_min=fusion_temperature_min,
                temperature_max=fusion_temperature_max,
            )
        else:
            self.shot_fusion = None

    def _hook_before_iter(self):
        assert self.training, "_hook_before_iter should be called at training time only, after train() is called"
        count = 0
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                if module.weight.requires_grad == False:
                    module.eval()
                    count += 1

        if count > 0:
            print("Warning: detected at least one frozen BN, set them to eval state. Count:", count)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.next_inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.next_inplanes, planes))

        return nn.Sequential(*layers)

    def _make_layer_1(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False, groups=self.num_experts),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, groups=self.num_experts))
        self.next_inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.next_inplanes, planes, groups=self.num_experts))

        return nn.Sequential(*layers)

    def _separate_part(self, x, ind):
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)

        if self.use_dropout:
            x = self.dropout(x)

        self.expert_feats.append(x)
        x = (self.linears[ind])(x)
        x = x * self.s
        return x

    def forward(self, x):
        with autocast():
            # ----共同部分----
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)

            x = self.layer1(x)
            x = self.layer2(x)
            if self.share_layer3:
                x = self.layer3(x)

            # ----为分支做准备----
            tmp = []
            for _ in range(self.num_experts):
                tmp.append(x)
            x = torch.cat(tmp, dim=1)

            if not self.share_layer3:
                x = self.layer3s(x)
                # NOTE: only one of these "layer3(s)(x)" could be implemeted

            x = self.layer4s(x)

            # ----分支部分----
            x_ind = torch.split(x, int(x.shape[1]/self.num_experts), dim=1)
            outs = []
            self.expert_feats = []
            for ind in range(self.num_experts):
                outs.append(self._separate_part(x_ind[ind], ind))

            self.expert_feats = torch.concat(self.expert_feats, dim=1)


            final_out = torch.stack(outs, dim=1).mean(dim=1)

        if self.returns_feat:
            result = {
                "output": final_out, 
                "feat":  self.expert_feats,
                "logits": torch.stack(outs, dim=1),
            }
            if self.shot_fusion is not None:
                diagnostics = self.shot_fusion.diagnostics()
                result.update(
                    {
                        "output_energy": final_out,
                        "output_comp": self.shot_fusion(result["logits"]),
                        **diagnostics,
                    }
                )
            return result
        else:
            return final_out
