"""Spectrogram back-ends trained from scratch: LCNN, ResNet(18/34)+ASP, ECAPA-TDNN.

All take (B, F, T) features and return (embedding, logits[B, 2]); logit index 1 = genuine.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- pooling
class AttentiveStatsPool(nn.Module):
    """Attentive statistics pooling over time. x: (B, C, T) -> (B, 2C)."""

    def __init__(self, c, hidden=128, global_context=True):
        super().__init__()
        self.gc = global_context
        cin = c * 3 if global_context else c
        self.att = nn.Sequential(nn.Conv1d(cin, hidden, 1), nn.ReLU(), nn.BatchNorm1d(hidden),
                                 nn.Tanh(), nn.Conv1d(hidden, c, 1))

    def forward(self, x):
        if self.gc:
            t = x.size(-1)
            m = x.mean(-1, keepdim=True).expand(-1, -1, t)
            s = x.std(-1, keepdim=True).clamp(min=1e-4).expand(-1, -1, t)
            h = torch.cat([x, m, s], 1)
        else:
            h = x
        w = torch.softmax(self.att(h), dim=-1)
        mu = (x * w).sum(-1)
        sg = ((x ** 2) * w).sum(-1).sub(mu ** 2).clamp(min=1e-4).sqrt()
        return torch.cat([mu, sg], 1)


# ---------------------------------------------------------------- LCNN (Wang & Yamagishi 2021 style)
class MFM(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, 1)
        return torch.max(a, b)


def _mfm_conv(cin, cout, k, s=1, p=0):
    return nn.Sequential(nn.Conv2d(cin, 2 * cout, k, s, p), MFM())


class LCNN(nn.Module):
    def __init__(self, in_dim, emb_dim=160, dropout=0.7, **_):
        super().__init__()
        self.body = nn.Sequential(
            _mfm_conv(1, 32, 5, 1, 2), nn.MaxPool2d(2, 2),
            _mfm_conv(32, 32, 1), nn.BatchNorm2d(32, affine=False), _mfm_conv(32, 48, 3, 1, 1),
            nn.MaxPool2d(2, 2), nn.BatchNorm2d(48, affine=False),
            _mfm_conv(48, 48, 1), nn.BatchNorm2d(48, affine=False), _mfm_conv(48, 64, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            _mfm_conv(64, 64, 1), nn.BatchNorm2d(64, affine=False), _mfm_conv(64, 32, 3, 1, 1),
            nn.BatchNorm2d(32, affine=False),
            _mfm_conv(32, 32, 1), nn.BatchNorm2d(32, affine=False), _mfm_conv(32, 32, 3, 1, 1),
            nn.MaxPool2d(2, 2), nn.Dropout(dropout))
        f_out = in_dim // 16
        self.lstm = nn.LSTM(32 * f_out, emb_dim // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(emb_dim, 2)

    def forward(self, x):  # (B, F, T)
        h = self.body(x.unsqueeze(1))  # (B, C, F', T')
        b, c, f, t = h.shape
        h = h.permute(0, 3, 1, 2).reshape(b, t, c * f)
        o, _ = self.lstm(h)
        emb = o.mean(1)
        return emb, self.fc(emb)


# ---------------------------------------------------------------- ResNet + ASP (speaker-recipe)
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = nn.Sequential()
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(out)) + self.sc(x))


class ResNetASP(nn.Module):
    LAYERS = {"resnet18": [2, 2, 2, 2], "resnet34": [3, 4, 6, 3]}

    def __init__(self, in_dim, depth="resnet34", base=32, emb_dim=256, dropout=0.0, in_chans=1, **_):
        super().__init__()
        layers = self.LAYERS[depth]
        self.stem = nn.Sequential(nn.Conv2d(in_chans, base, 3, 1, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU())
        chans, blocks, cin = [base, base * 2, base * 4, base * 8], [], base
        for i, (c, n) in enumerate(zip(chans, layers)):
            for j in range(n):
                blocks.append(BasicBlock(cin, c, stride=(2 if (i > 0 and j == 0) else 1)))
                cin = c
        self.blocks = nn.Sequential(*blocks)
        f_out = (in_dim + 7) // 8
        self.pool = AttentiveStatsPool(cin * f_out)
        self.emb = nn.Sequential(nn.Linear(2 * cin * f_out, emb_dim), nn.BatchNorm1d(emb_dim))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, 2)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.blocks(self.stem(x))  # (B, C, F', T')
        h = h.flatten(1, 2)
        e = self.emb(self.pool(h))
        return e, self.fc(self.drop(F.relu(e)))


# ---------------------------------------------------------------- ECAPA-TDNN (Desplanques 2020)
class SEBlock(nn.Module):
    def __init__(self, c, r=128):
        super().__init__()
        self.se = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(c, r, 1), nn.ReLU(), nn.Conv1d(r, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.se(x)


class Res2Conv(nn.Module):
    def __init__(self, c, k, d, scale=8):
        super().__init__()
        self.scale, w = scale, c // scale
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv1d(w, w, k, dilation=d, padding=d * (k // 2)),
                                                  nn.ReLU(), nn.BatchNorm1d(w)) for _ in range(scale - 1)])

    def forward(self, x):
        xs, out, y = x.chunk(self.scale, 1), [], None
        for i, xi in enumerate(xs):
            if i == 0:
                y = xi
            else:
                y = self.convs[i - 1](xi + (y if i > 1 else 0))
            out.append(y)
        return torch.cat(out, 1)


class SERes2Block(nn.Module):
    def __init__(self, c, k, d):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c, c, 1), nn.ReLU(), nn.BatchNorm1d(c), Res2Conv(c, k, d),
                                 nn.Conv1d(c, c, 1), nn.ReLU(), nn.BatchNorm1d(c), SEBlock(c))

    def forward(self, x):
        return x + self.net(x)


class ECAPA(nn.Module):
    def __init__(self, in_dim, channels=512, emb_dim=192, dropout=0.0, **_):
        super().__init__()
        c = channels
        self.l1 = nn.Sequential(nn.Conv1d(in_dim, c, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(c))
        self.l2, self.l3, self.l4 = SERes2Block(c, 3, 2), SERes2Block(c, 3, 3), SERes2Block(c, 3, 4)
        self.mfa = nn.Sequential(nn.Conv1d(3 * c, 3 * c, 1), nn.ReLU())
        self.pool = AttentiveStatsPool(3 * c)
        self.emb = nn.Sequential(nn.BatchNorm1d(6 * c), nn.Linear(6 * c, emb_dim), nn.BatchNorm1d(emb_dim))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, 2)
        self.frame_dim = 3 * c

    def forward(self, x):
        h1 = self.l1(x)
        h2 = self.l2(h1)
        h3 = self.l3(h2)
        h4 = self.l4(h3)
        m = self.mfa(torch.cat([h2, h3, h4], 1))
        self.frames = m  # (B, 3C, T) frame-level features, read by the optional frame-level aux head (train.py)
        e = self.emb(self.pool(m))
        return e, self.fc(self.drop(F.relu(e)))


BACKBONES = {"lcnn": LCNN, "resnet": ResNetASP, "ecapa": ECAPA}
