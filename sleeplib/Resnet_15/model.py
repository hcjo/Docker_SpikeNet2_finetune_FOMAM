from torch.nn import BCELoss, CrossEntropyLoss
from pytorch_lightning import LightningModule
import torch
import torch.nn as nn
import numpy as np
# "." allows to import from the same directory
from .net1d import Net1D
from .heads import RegressionHead
from .losses import WeightedFocalLoss
import torch.nn.functional as F

class ResNet(LightningModule):
    def __init__(self,lr,n_channels=37,Focal_loss = False,online_hard_mine = None, **kwargs):
        super().__init__()
        self.lr = lr
        self.Focal_loss = Focal_loss
        self.online_hard_mine = online_hard_mine
        self.model = Net1D(
                    in_channels=n_channels, 
                    base_filters=64,
                    ratio=1, 
                    filter_list=[64,160,160,400,400,1024,1024], 
                    m_blocks_list=[2,2,2,3,3,4,4], 
                    kernel_size=16, 
                    stride=2, 
                    groups_width=16,
                    verbose=False, 
                    use_bn=True,
                    return_softmax=False, #False
                    n_classes=1
        )

    def forward(self, x):
        x = self.model(x)
        return x
                
    def training_step(self,batch,batch_idx):
        x, y = batch
        # flatten label
        y = y.view(-1, 1).float()
        logits = self.forward(x)
        loss_function = BCELoss()
        if self.Focal_loss == True:
          loss_function = WeightedFocalLoss()

        loss = loss_function(logits, y)
        self.log('train_loss', loss,prog_bar=True,on_step=True,on_epoch=True)
        return loss
    
    def validation_step(self,batch,batch_idx):
        x, y = batch
        # flatten label
        y = y.view(-1, 1).float()
        logits = self.forward(x)
        loss_function = BCELoss()
        if self.Focal_loss == True:
          loss_function = WeightedFocalLoss()
        loss = loss_function(logits, y)
        self.log('val_loss', loss,prog_bar=True,on_step=False,on_epoch=True)
        return loss
    
    def predict_step(self,batch,batch_idx,dataloader_idx=0):
        signals, labels = batch
        # flatten label
        labels = labels.view(-1, 1).float()
        # generate predictions
        out = self.forward(signals)
        #pred = self.forward(signals)

        # compute and log loss
        return out

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        #optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)
        return optimizer


# Note: FineTuning function did not exist in the original code, but it is added here for completeness. 
# It is a subclass of LightningModule that allows for fine-tuning a pre-trained model with optional freezing of the backbone and loading from a checkpoint.
class FineTuning(LightningModule):
    def __init__(self, lr, n_channels=37, Focal_loss=False,
                 head_dropout=0.3, pretrained_ckpt=None, freeze_backbone=False,
                 n_fft=None, hop_length=None, **kwargs):
        # head_dropout, n_fft, and hop_length are included for compatibility with the original code, but they are not used in this implementation.
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.Focal_loss = Focal_loss

        self.model = Net1D(
            in_channels=n_channels,
            base_filters=64,
            ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            use_bn=True,
            return_softmax=False,
            n_classes=1,
        )

        if pretrained_ckpt is not None:
            ckpt = torch.load(pretrained_ckpt, map_location='cpu')
            # strip the "model." prefix that ResNet/FineTuning adds
            state_dict = {k[len('model.'):]: v
                          for k, v in ckpt['state_dict'].items()
                          if k.startswith('model.')}
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            if missing:
                print(f'FineTuning: missing keys when loading checkpoint: {missing}')
            if unexpected:
                print(f'FineTuning: unexpected keys in checkpoint: {unexpected}')

        if freeze_backbone:
            # freeze everything except the final linear layer
            for name, param in self.model.named_parameters():
                if name not in ('dense.weight', 'dense.bias'):
                    param.requires_grad = False

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y = y.view(-1, 1).float()
        logits = self.forward(x)
        loss_fn = WeightedFocalLoss() if self.Focal_loss else BCELoss()
        loss = loss_fn(logits, y)
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y = y.view(-1, 1).float()
        logits = self.forward(x)
        loss_fn = WeightedFocalLoss() if self.Focal_loss else BCELoss()
        loss = loss_fn(logits, y)
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        signals, labels = batch
        return self.forward(signals)

    def configure_optimizers(self):
        # only pass parameters that require gradients (respects freeze_backbone)
        trainable = filter(lambda p: p.requires_grad, self.parameters())
        return torch.optim.Adam(trainable, lr=self.lr)


class SpikeNet2Temporal(LightningModule):
    """Two-stage spike detector that operates on a 9-window (9 s) context.

    Stage 1 — backbone: the pretrained SpikeNet2 (Net1D) processes each
              1-s window independently and produces one scalar per window,
              giving a sequence of 9 values.
    Stage 2 — temporal head: a single Conv1d with kernel_size=9 aggregates
              the 9 per-window scalars into a single spike probability.

    Input shape  : (B, 9, n_channels, n_timepoints) - B: batch size. 9 windows of 1-s each, with n_channels and n_timepoints per window
    Output shape : (B, 1)  — probability that a spike is present in the 9-s window

    Fine-tuning options:
      freeze_backbone=True   → only the Conv1d head is trained  (fast, few params)
      freeze_backbone=False  → backbone + head trained together (full fine-tune)
    """

    N_WINDOWS = 9   # positions -4 … +4

    def __init__(self, lr=1e-4, n_channels=37, Focal_loss=False, focal_alpha=0.25,
                 pretrained_ckpt=None, temporal_ckpt=None, freeze_backbone=True,
                 backbone_lr_factor=0.1, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.lr          = lr
        self.Focal_loss  = Focal_loss
        self.focal_alpha = focal_alpha

        # ── Stage 1: SpikeNet2 backbone ────────────────────────────────────
        self.backbone = Net1D(
            in_channels=n_channels,
            base_filters=64,
            ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            use_bn=True,
            return_softmax=False,
            n_classes=1,
        )

        # ── Stage 2: temporal head ─────────────────────────────────────────
        self.temporal_head = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=1, kernel_size=3, padding=0),
            nn.AdaptiveMaxPool1d(1),
        )

        # ── Load weights ───────────────────────────────────────────────────
        # pretrained_ckpt: provides backbone weights (backbone.* or model.* keys)
        #                  and optionally temporal head weights (temporal_head.* keys).
        # temporal_ckpt:   provides temporal head weights only (temporal_head.* keys),
        #                  takes priority over any temporal_head.* in pretrained_ckpt.
        def _load_sd(path):
            import io, sys
            if sys.platform == 'darwin':
                # On macOS ARM64 + PyTorch 2.2.x, torch.load uses mmap-backed
                # storage that crashes in param.copy_() via Accelerate BLAS.
                # Loading via BytesIO forces all tensors into plain heap memory.
                with open(path, 'rb') as f:
                    buf = io.BytesIO(f.read())
                return torch.load(buf, map_location='cpu')['state_dict']
            return torch.load(path, map_location='cpu')['state_dict']

        if pretrained_ckpt is not None:
            full_sd = _load_sd(pretrained_ckpt)

            # Backbone: try 'backbone.*' (SpikeNet2Temporal ckpt), fall back to 'model.*' (SpikeNet2 ckpt).
            backbone_sd = {k[len('backbone.'):]: v for k, v in full_sd.items() if k.startswith('backbone.')}
            if not backbone_sd:
                backbone_sd = {k[len('model.'):]: v for k, v in full_sd.items() if k.startswith('model.')}
            if backbone_sd:
                # assign=True uses setattr instead of param.copy_(), avoiding a
                # segfault in PyTorch 2.2.x on Apple Silicon (Accelerate BLAS).
                missing, unexpected = self.backbone.load_state_dict(backbone_sd, strict=False, assign=True)
                if missing:
                    print(f'SpikeNet2Temporal: missing backbone keys: {missing}')
                if unexpected:
                    print(f'SpikeNet2Temporal: unexpected backbone keys: {unexpected}')
                print(f'SpikeNet2Temporal: loaded backbone from {pretrained_ckpt}')
            else:
                print(f'SpikeNet2Temporal: no backbone weights found in {pretrained_ckpt} (random init)')

            # Temporal head from pretrained_ckpt (only if no separate temporal_ckpt provided).
            if temporal_ckpt is None:
                temporal_sd = {k[len('temporal_head.'):]: v for k, v in full_sd.items() if k.startswith('temporal_head.')}
                if temporal_sd:
                    self.temporal_head.load_state_dict(temporal_sd, strict=True, assign=True)
                    print(f'SpikeNet2Temporal: loaded temporal_head from {pretrained_ckpt}')
                else:
                    print(f'SpikeNet2Temporal: no temporal_head weights in {pretrained_ckpt} (random init)')

        if temporal_ckpt is not None:
            temporal_sd = {k[len('temporal_head.'):]: v for k, v in _load_sd(temporal_ckpt).items()
                           if k.startswith('temporal_head.')}
            if temporal_sd:
                self.temporal_head.load_state_dict(temporal_sd, strict=True, assign=True)
                print(f'SpikeNet2Temporal: loaded temporal_head from {temporal_ckpt}')
            else:
                print(f'SpikeNet2Temporal: no temporal_head weights found in {temporal_ckpt} (random init)')

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()    # freeze batchnorm stats too

    def train(self, mode=True):          # Added to allow freezing the backbone during training
        super().train(mode)
        if self.hparams.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x):
        # x: (B, 9, C, L)
        B, T, C, L = x.shape

        # Run backbone on all windows in a single batched call
        per_window = self.backbone(x.view(B * T, C, L))  # (B*9, 1)
        per_window = per_window.view(B, 1, T)            # (B, 1, 9) — channel dim for Conv1d

        out = self.temporal_head(per_window)  # (B, 1, 1)
        return out.squeeze(-1)               # (B, 1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y    = y.view(-1, 1).float()
        out  = self.forward(x)
        loss_fn = WeightedFocalLoss(alpha=self.focal_alpha) if self.Focal_loss else nn.BCEWithLogitsLoss()
        loss = loss_fn(out, y)
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y    = y.view(-1, 1).float()
        out  = self.forward(x)
        loss_fn = WeightedFocalLoss(alpha=self.focal_alpha) if self.Focal_loss else nn.BCEWithLogitsLoss()
        loss = loss_fn(out, y)
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        return torch.sigmoid(self.forward(batch[0]))

    def configure_optimizers(self):
        head_params     = list(self.temporal_head.parameters())
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        param_groups = [{'params': head_params, 'lr': self.lr}]
        if backbone_params:
            param_groups.append({'params': backbone_params,
                                 'lr': self.lr * self.hparams.backbone_lr_factor})
        return torch.optim.Adam(param_groups)
