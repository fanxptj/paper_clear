import torch
import torch.nn as nn

class GatedConv(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p)
        self.mask = nn.Conv2d(in_ch, out_ch, k, s, p)
        self.sig = nn.Sigmoid()
    def forward(self, x):
        return self.conv(x) * self.sig(self.mask(x))

class ASPP(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=2, dilation=2)
        self.c3 = nn.Conv2d(ch, ch, 3, padding=4, dilation=4)
        self.out = nn.Conv2d(ch*3, ch, 1)
    def forward(self, x):
        return self.out(torch.cat([self.c1(x), self.c2(x), self.c3(x)], dim=1))

class EraserNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = GatedConv(6, 64, 7, 1, 3)
        self.enc2 = nn.Sequential(GatedConv(64, 128, 4, 2, 1), nn.InstanceNorm2d(128), nn.LeakyReLU(0.2))
        self.enc3 = nn.Sequential(GatedConv(128, 256, 4, 2, 1), nn.InstanceNorm2d(256), nn.LeakyReLU(0.2))
        self.bottleneck = ASPP(256)
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.InstanceNorm2d(128), nn.ReLU())
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(256, 64, 4, 2, 1), nn.InstanceNorm2d(64), nn.ReLU())
        #self.final = nn.Sequential(nn.Conv2d(128, 3, 3, 1, 1), nn.Tanh())
        self.final = nn.Conv2d(128, 3, 3, 1, 1)

    def forward(self, rgb, hsv):
        raw_input = rgb
        x = torch.cat([rgb, hsv], dim=1)
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2)
        b = self.bottleneck(e3)
        d2 = self.dec2(b)
        d1 = self.dec1(torch.cat([d2, e2], dim=1))
        #return self.final(torch.cat([d1, e1], dim=1))
        delta = self.final(torch.cat([d1, e1], dim=1))
        out = raw_input + delta
        return torch.clamp(out, -1, 1)
