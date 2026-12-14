import torch
import torch.nn as nn
import torch.nn.functional as F

    # alpha=.25, gamma=2 SOTA , modify the alpha
class WeightedFocalLoss(nn.Module):
    "Non weighted version of Focal Loss"    
    def __init__(self, alpha=.25, gamma=2):
            super(WeightedFocalLoss, self).__init__()
            self.register_buffer('alpha', torch.tensor([alpha, 1-alpha]))
            self.gamma = gamma

    def forward(self, inputs, targets):
            BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
            targets = targets.type(torch.long)
            at = self.alpha.to(targets.device).gather(0, targets.data.view(-1))
            pt = torch.exp(-BCE_loss)
            F_loss = at*(1-pt)**self.gamma * BCE_loss
            return F_loss.mean()

