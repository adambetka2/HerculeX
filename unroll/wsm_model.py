import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from wsm_weights import extract_winding_state, load_safetensors, resolve_weights


class _LayerNormNd(nn.Module):
    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(
            x.movedim(1, -1), (self.weight.shape[0],), self.weight, self.bias, self.eps
        ).movedim(-1, 1)


class _ConvNorm(nn.Module):
    def __init__(self, ci, co, stride=1, bias=False, act=True):
        super().__init__()
        self.conv = nn.Conv3d(ci, co, 3 if stride > 1 or bias or act else 1, stride=stride,
                              padding=1 if (stride > 1 or bias or act) else 0, bias=bias)
        self.norm = _LayerNormNd(co)
        self.act = act

    def forward(self, x):
        y = self.norm(self.conv(x))
        return F.relu(y, inplace=True) if self.act else y


class _Conv3Norm(nn.Module):
    def __init__(self, ci, co, stride=1, bias=False, act=True):
        super().__init__()
        self.conv = nn.Conv3d(ci, co, 3, stride=stride, padding=1, bias=bias)
        self.norm = _LayerNormNd(co)
        self.act = act

    def forward(self, x):
        y = self.norm(self.conv(x))
        return F.relu(y, inplace=True) if self.act else y


class _BasicBlock(nn.Module):
    def __init__(self, ci, co, stride=1):
        super().__init__()
        self.conv1 = _Conv3Norm(ci, co, stride=stride, bias=False, act=True)
        self.conv2 = _Conv3Norm(co, co, stride=1, bias=False, act=False)
        if stride != 1 or ci != co:
            self.skip = nn.Sequential(nn.AvgPool3d(stride, stride), _ConvNorm(ci, co, 1, False, False))
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        return F.relu(self.conv2(self.conv1(x)) + self.skip(x), inplace=True)


class _Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([_Conv3Norm(1, 32, stride=1, bias=True, act=True)])

    def forward(self, x):
        return self.convs[0](x)


class _Stage(nn.Module):
    def __init__(self, ci, co, depth, stride):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_BasicBlock(ci if i == 0 else co, co, stride if i == 0 else 1) for i in range(depth)]
        )

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


class _DownProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = _Stem()
        self.stages = nn.ModuleList(
            [
                _Stage(32, 32, 1, 1),
                _Stage(32, 64, 2, 2),
                _Stage(64, 128, 2, 2),
                _Stage(128, 256, 1, 2),
            ]
        )
        self.final_proj = nn.Conv3d(256, 480, 1, bias=True)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for s in self.stages:
            x = s(x)
            skips.append(x)
        return self.final_proj(x), skips[:-1]


class _CompassRoPE(nn.Module):
    def __init__(self, head_dim=48, num_heads=10):
        super().__init__()
        pairs = head_dim // 2
        self.register_buffer("periods", torch.empty(pairs, dtype=torch.float32))
        self.radii = nn.Parameter(torch.empty(num_heads, pairs, dtype=torch.float32))
        self.angles = nn.Parameter(torch.empty(num_heads, pairs, 2, dtype=torch.float32))
        idx = torch.arange(pairs, dtype=torch.float32)
        ph = (2.0 * math.pi / pairs) * idx[:, None] * idx[None, :]
        self.register_buffer("_hartley", (ph.cos() + ph.sin()) / math.sqrt(pairs), persistent=False)
        self._cache = {}

    def forward(self, shape):
        key = (shape, self.radii.device)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        dev = self.radii.device
        with torch.autocast(device_type=dev.type, enabled=False):
            axes = [torch.arange(0.5, s, device=dev, dtype=torch.float32) / s for s in shape]
            coords = 2.0 * torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) - 1.0
            az = self.angles[..., 0].float()
            pol = self.angles[..., 1].float()
            sp = pol.sin()
            dirs = torch.stack((sp * az.cos(), sp * az.sin(), pol.cos()), dim=-1)
            freq = self._hartley.float() @ (self.radii.float()[..., None] * dirs)
            phases = (2.0 * math.pi * torch.einsum("td,hpd->htp", coords, freq)).tile(2)
            out = (phases.sin(), phases.cos())
        self._cache[key] = out
        return out


def _apply_rope(x, sin, cos, prefix=5):
    body = x[:, :, prefix:].float()
    a, b = body.chunk(2, dim=-1)
    rot = torch.cat((-b, a), dim=-1)
    spun = (body * cos + rot * sin).to(x.dtype)
    return torch.cat((x[:, :, :prefix], spun), dim=2)


class _Attention(nn.Module):
    def __init__(self, dim=480, heads=10):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x, sin, cos):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q = _apply_rope(self.q_norm(q).type_as(v), sin, cos)
        k = _apply_rope(self.k_norm(k).type_as(v), sin, cos)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, c))


class _SwiGLU(nn.Module):
    def __init__(self, dim=480, hidden=3456):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden * 2, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x):
        g, h = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(g) * h)


class _ViTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(480)
        self.attn = _Attention(480, 10)
        self.rope_embed = _CompassRoPE(48, 10)
        self.gamma_1 = nn.Parameter(torch.ones(480))
        self.norm2 = nn.LayerNorm(480)
        self.mlp = _SwiGLU(480, 3456)
        self.gamma_2 = nn.Parameter(torch.ones(480))

    def forward(self, x, shape):
        sin, cos = self.rope_embed(shape)
        x = x + self.gamma_1 * self.attn(self.norm1(x), sin, cos)
        return x + self.gamma_2 * self.mlp(self.norm2(x))


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 480))
        self.reg_token = nn.Parameter(torch.zeros(1, 4, 480))
        self.down_projection = _DownProjection()
        self.blocks = nn.ModuleList([_ViTBlock() for _ in range(10)])
        self.norm = nn.LayerNorm(480)

    def forward(self, x):
        tok, skips = self.down_projection(x)
        b, c, d, h, w = tok.shape
        seq = tok.flatten(2).transpose(1, 2)
        prefix = torch.cat((self.cls_token, self.reg_token), dim=1).expand(b, -1, -1).to(seq.dtype)
        seq = torch.cat((prefix, seq), dim=1)
        shape = (d, h, w)
        for blk in self.blocks:
            seq = blk(seq, shape)
        patches = self.norm(seq[:, 5:]).transpose(1, 2).reshape(b, c, d, h, w)
        return patches, skips


class _Block(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.first = nn.Conv3d(ci, co, 3, padding=1, bias=False)
        self.norm_first = nn.GroupNorm(8, co)
        self.second = nn.Conv3d(co, co, 3, padding=1, bias=False)
        self.norm_second = nn.GroupNorm(8, co)
        self.skip = nn.Conv3d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x):
        y = F.silu(self.norm_first(self.first(x)))
        return F.silu(self.norm_second(self.second(y)) + self.skip(x))


def _reduce(ci, co):
    return nn.Sequential(nn.Conv3d(ci, co, 1, bias=False), nn.GroupNorm(8, co), nn.SiLU())


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        c3, c2, c1, c0 = 120, 88, 56, 32
        self.tokens = _reduce(480, c3)
        self.bottom = _Block(c3, c3)
        self.skip2 = _reduce(128, c2)
        self.up2 = nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.block2 = _Block(2 * c2, c2)
        self.skip1 = _reduce(64, c1)
        self.up1 = nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.block1 = _Block(2 * c1, c1)
        self.skip0 = _reduce(32, c0)
        self.up0 = nn.ConvTranspose3d(c1, c0, 2, stride=2)
        self.block0 = _Block(2 * c0 + 1, c0)
        self.refine = _Block(c0, c0)
        self.band = nn.Conv3d(c0, 1, 1)
        self.normal = nn.Sequential(
            nn.Conv3d(c0, c0, 3, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.SiLU(),
            nn.Conv3d(c0, 3, 1),
        )


class _Atlas(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _Backbone()
        self.decoder = _Decoder()


class _ZeroRes(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv3d(c, c, 3, padding=d, dilation=d, bias=False),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv3d(c, c, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.net(x)


class AtlasWindingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.atlas = _Atlas()
        self.token_refine = nn.Sequential(_ZeroRes(480, 1), _ZeroRes(480, 2))
        self.token_ctx = _reduce(480, 32)
        self.embed_head = nn.Sequential(_Block(64, 48), nn.Conv3d(48, 32, 1))
        self.phase_head = nn.Sequential(_Block(64, 48), _Block(48, 32), nn.Conv3d(32, 1, 1))

    def forward(self, ct):
        x = ct.float()
        if x.ndim == 4:
            x = x[:, None]
        x = (x - x.mean((2, 3, 4), keepdim=True)) / x.std((2, 3, 4), keepdim=True).clamp(min=1.0)
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        tokens, skips = self.atlas.backbone(x)
        if x.is_cuda:
            tokens = tokens.contiguous(memory_format=torch.channels_last_3d)
            skips = [s.contiguous(memory_format=torch.channels_last_3d) for s in skips]
        tokens = self.token_refine(tokens)
        d = self.atlas.decoder
        y = d.bottom(d.tokens(tokens))
        y = d.block2(torch.cat((d.up2(y), d.skip2(skips[2])), 1))
        y = d.block1(torch.cat((d.up1(y), d.skip1(skips[1])), 1))
        y = d.block0(torch.cat((d.up0(y), d.skip0(skips[0]), x.to(y.dtype)), 1))
        feat = d.refine(y)
        band = d.band(feat).float().sigmoid()[:, 0]
        normal = F.normalize(d.normal(feat).float(), dim=1, eps=1e-6)
        ctx = F.interpolate(
            self.token_ctx(tokens), size=x.shape[2:], mode="trilinear", align_corners=False
        )
        fused = torch.cat((feat, ctx.to(feat.dtype)), dim=1)
        embedding = F.normalize(self.embed_head(fused).float(), dim=1, eps=1e-6)
        phase = self.phase_head(fused).float()[:, 0]
        return band, normal, embedding, phase


def load_wsm(weights=None, device="cuda", fetch=True):
    path = Path(resolve_weights(weights, fetch=fetch))
    state = load_safetensors(path) if path.suffix == ".safetensors" else extract_winding_state(path)
    model = AtlasWindingModel()
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    if str(device).startswith("cuda"):
        for mod in (model.atlas.decoder, model.token_refine, model.token_ctx, model.embed_head, model.phase_head):
            mod.to(memory_format=torch.channels_last_3d)
    return model
