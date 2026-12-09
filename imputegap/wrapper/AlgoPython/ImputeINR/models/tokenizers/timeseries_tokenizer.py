import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import register

@register('timeseries_tokenizer')
class TimeseriesTokenizer(nn.Module):

    def __init__(self, input_size, patch_size, dim, padding=0, img_channels=2):
        super().__init__()

        self.patch_size = patch_size
        self.padding = padding
        self.prefc = nn.Linear(patch_size * img_channels, dim)
        n_patches = (input_size + padding * 2) // patch_size  
        self.posemb = nn.Parameter(torch.randn(n_patches, dim)) 

    def _unfold(self, x):
        p = self.patch_size
        if self.padding > 0:
            x = F.pad(x, (self.padding, self.padding))
        B, C, _ = x.shape
        x = x.unfold(2, p, p)                       # (B, C, L', p)
        return x.permute(0, 1, 3, 2).reshape(B, C * p, -1)

    def forward(self, data):
        x = data['inp']
        x = self._unfold(x)   
        x = x.permute(0, 2, 1).contiguous()
        x = self.prefc(x) + self.posemb.unsqueeze(0)
        return x
