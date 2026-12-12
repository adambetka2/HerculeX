import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from wsm_weights import extract_wsm_state, load_safetensors, resolve_weights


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

    def forward_with_features(self, ct):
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
        band = d.band(feat).float()
        normal = F.normalize(d.normal(feat).float(), dim=1, eps=1e-6)
        ctx = F.interpolate(
            self.token_ctx(tokens), size=x.shape[2:], mode="trilinear", align_corners=False
        )
        fused = torch.cat((feat, ctx.to(feat.dtype)), dim=1)
        embedding = F.normalize(self.embed_head(fused).float(), dim=1, eps=1e-6)
        phase = self.phase_head(fused).float()
        return {
            "tokens": tokens,
            "feat": feat,
            "band": band,
            "normal": normal,
            "embedding": embedding,
            "phase": phase,
        }

    def forward(self, ct):
        out = self.forward_with_features(ct)
        return out["band"].sigmoid()[:, 0], out["normal"], out["embedding"], out["phase"][:, 0]


def canonical_frame_torch(n_zyx):
    n = F.normalize(n_zyx.float(), dim=-1, eps=1e-6)
    max_idx = n.abs().argmax(dim=-1, keepdim=True)
    sign = torch.where(n.gather(-1, max_idx) < 0.0, -1.0, 1.0)
    n = n * sign
    ref_z = torch.zeros_like(n)
    ref_z[..., 0] = 1.0
    ref_y = torch.zeros_like(n)
    ref_y[..., 1] = 1.0
    ref = torch.where(n[..., :1].abs() < 0.85, ref_z, ref_y)
    tv = F.normalize(ref - (ref * n).sum(dim=-1, keepdim=True) * n, dim=-1, eps=1e-6)
    tu = F.normalize(torch.cross(tv, n, dim=-1), dim=-1, eps=1e-6)
    return torch.stack((tu, tv, n), dim=-2)


def make_plane_grid_torch(anchor_zyx, frame_zyx, grid_size, spacing):
    half = 0.5 * (grid_size - 1) * spacing
    coords = torch.linspace(-half, half, grid_size, device=anchor_zyx.device, dtype=torch.float32)
    uu, vv = torch.meshgrid(coords, coords, indexing="ij")
    tu = frame_zyx[:, 0, :][:, None, None, :]
    tv = frame_zyx[:, 1, :][:, None, None, :]
    return anchor_zyx[:, None, None, :] + uu[None, :, :, None] * tu + vv[None, :, :, None] * tv


def grid_normals_torch(pts_zyx, fallback_n, valid=None):
    if valid is None:
        du = torch.zeros_like(pts_zyx)
        du[:, 1:-1] = 0.5 * (pts_zyx[:, 2:] - pts_zyx[:, :-2])
        du[:, 0] = pts_zyx[:, 1] - pts_zyx[:, 0]
        du[:, -1] = pts_zyx[:, -1] - pts_zyx[:, -2]
        dv = torch.zeros_like(pts_zyx)
        dv[:, :, 1:-1] = 0.5 * (pts_zyx[:, :, 2:] - pts_zyx[:, :, :-2])
        dv[:, :, 0] = pts_zyx[:, :, 1] - pts_zyx[:, :, 0]
        dv[:, :, -1] = pts_zyx[:, :, -1] - pts_zyx[:, :, -2]
        n = torch.cross(du, dv, dim=-1)
        n_len = n.norm(dim=-1, keepdim=True)
        fb = F.normalize(fallback_n[:, None, None, :].expand_as(pts_zyx), dim=-1, eps=1e-6)
        ok = n_len > 1e-4
        n_unit = torch.where(ok, n / n_len.clamp_min(1e-6), fb)
        dots = (n_unit * fb).sum(dim=-1)
        cg, ch = pts_zyx.shape[1] // 2, pts_zyx.shape[2] // 2
        ref_dot = torch.where(
            ok[:, cg, ch, 0], dots[:, cg, ch], (dots * ok[..., 0].float()).sum(dim=(1, 2))
        )
        sheet_sign = torch.where(ref_dot >= 0.0, 1.0, -1.0)[:, None, None, None]
        return torch.where(ok, n_unit * sheet_sign, fb)

    v = valid.bool()
    du = torch.zeros_like(pts_zyx)
    has_du = torch.zeros_like(v)
    if pts_zyx.shape[1] >= 3:
        c_u = v[:, 2:] & v[:, :-2]
        du[:, 1:-1] = torch.where(c_u[..., None], 0.5 * (pts_zyx[:, 2:] - pts_zyx[:, :-2]), du[:, 1:-1])
        has_du[:, 1:-1] |= c_u
    if pts_zyx.shape[1] >= 2:
        f_u = (~has_du[:, :-1]) & v[:, :-1] & v[:, 1:]
        du[:, :-1] = torch.where(f_u[..., None], pts_zyx[:, 1:] - pts_zyx[:, :-1], du[:, :-1])
        has_du[:, :-1] |= f_u
        b_u = (~has_du[:, 1:]) & v[:, 1:] & v[:, :-1]
        du[:, 1:] = torch.where(b_u[..., None], pts_zyx[:, 1:] - pts_zyx[:, :-1], du[:, 1:])
        has_du[:, 1:] |= b_u
    dv = torch.zeros_like(pts_zyx)
    has_dv = torch.zeros_like(v)
    if pts_zyx.shape[2] >= 3:
        c_v = v[:, :, 2:] & v[:, :, :-2]
        dv[:, :, 1:-1] = torch.where(
            c_v[..., None], 0.5 * (pts_zyx[:, :, 2:] - pts_zyx[:, :, :-2]), dv[:, :, 1:-1]
        )
        has_dv[:, :, 1:-1] |= c_v
    if pts_zyx.shape[2] >= 2:
        f_v = (~has_dv[:, :, :-1]) & v[:, :, :-1] & v[:, :, 1:]
        dv[:, :, :-1] = torch.where(f_v[..., None], pts_zyx[:, :, 1:] - pts_zyx[:, :, :-1], dv[:, :, :-1])
        has_dv[:, :, :-1] |= f_v
        b_v = (~has_dv[:, :, 1:]) & v[:, :, 1:] & v[:, :, :-1]
        dv[:, :, 1:] = torch.where(b_v[..., None], pts_zyx[:, :, 1:] - pts_zyx[:, :, :-1], dv[:, :, 1:])
        has_dv[:, :, 1:] |= b_v
    n = torch.cross(du, dv, dim=-1)
    n_len = n.norm(dim=-1, keepdim=True)
    fb = F.normalize(fallback_n[:, None, None, :].expand_as(pts_zyx), dim=-1, eps=1e-6)
    ok = (has_du & has_dv)[..., None] & (n_len > 1e-4)
    n_unit = torch.where(ok, n / n_len.clamp_min(1e-6), fb)
    dots = (n_unit * fb).sum(dim=-1)
    cg, ch = pts_zyx.shape[1] // 2, pts_zyx.shape[2] // 2
    w_ok = ok[..., 0] & v
    ref_dot = torch.where(w_ok[:, cg, ch], dots[:, cg, ch], (dots * w_ok.float()).sum(dim=(1, 2)))
    sheet_sign = torch.where(ref_dot >= 0.0, 1.0, -1.0)[:, None, None, None]
    return torch.where(ok, n_unit * sheet_sign, fb)


def local_grid_frame_torch(pts_zyx, anchor_frame_zyx):
    n_loc = grid_normals_torch(pts_zyx, anchor_frame_zyx[:, 2, :])
    du = torch.zeros_like(pts_zyx)
    du[:, 1:-1] = 0.5 * (pts_zyx[:, 2:] - pts_zyx[:, :-2])
    du[:, 0] = pts_zyx[:, 1] - pts_zyx[:, 0]
    du[:, -1] = pts_zyx[:, -1] - pts_zyx[:, -2]
    tu_raw = du - (du * n_loc).sum(dim=-1, keepdim=True) * n_loc
    tu_len = tu_raw.norm(dim=-1, keepdim=True)
    tu_anc = anchor_frame_zyx[:, 0, :][:, None, None, :].expand_as(pts_zyx)
    tu_fb = tu_anc - (tu_anc * n_loc).sum(dim=-1, keepdim=True) * n_loc
    tu_fb_len = tu_fb.norm(dim=-1, keepdim=True)
    tv_anc = anchor_frame_zyx[:, 1, :][:, None, None, :].expand_as(pts_zyx)
    tu_fb2 = tv_anc - (tv_anc * n_loc).sum(dim=-1, keepdim=True) * n_loc
    tu_use = torch.where(tu_len > 1e-4, tu_raw, torch.where(tu_fb_len > 1e-4, tu_fb, tu_fb2))
    tu_loc = F.normalize(tu_use, dim=-1, eps=1e-6)
    tv_loc = F.normalize(torch.cross(n_loc, tu_loc, dim=-1), dim=-1, eps=1e-6)
    return tu_loc, tv_loc, n_loc


@torch.no_grad()
def rasterize_surfaces_occupancy(pts_g, val_g, shape_dhw, upsample_factor=4, dilate_radius=1.5):
    d, h, w = (int(v) for v in shape_dhw)
    device = pts_g.device
    if pts_g.numel() == 0 or not bool(val_g.any()):
        return torch.zeros((d, h, w), dtype=torch.bool, device=device)
    pts_f = pts_g.float()
    val_b = val_g.bool()
    m, g = pts_f.shape[0], pts_f.shape[1]
    dense_list = []
    if upsample_factor > 1 and g > 1:
        g_hi = (g - 1) * upsample_factor + 1
        pts_hi = F.interpolate(
            pts_f.permute(0, 3, 1, 2), size=(g_hi, g_hi), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        val_hi = (
            F.interpolate(val_b[:, None].float(), size=(g_hi, g_hi), mode="bilinear", align_corners=True)[
                :, 0
            ]
            > 0.95
        )
        for wi in range(m):
            if val_hi[wi].any():
                dense_list.append(pts_hi[wi, val_hi[wi]])
    else:
        for wi in range(m):
            if val_b[wi].any():
                dense_list.append(pts_f[wi, val_b[wi]])
    if not dense_list:
        return torch.zeros((d, h, w), dtype=torch.bool, device=device)
    all_pts = torch.cat(dense_list, dim=0)
    iz = all_pts[:, 0].round().long()
    iy = all_pts[:, 1].round().long()
    ix = all_pts[:, 2].round().long()
    in_b = (iz >= 0) & (iz < d) & (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
    if not bool(in_b.any()):
        return torch.zeros((d, h, w), dtype=torch.bool, device=device)
    occ = torch.zeros((1, 1, d, h, w), dtype=torch.float32, device=device)
    occ[0, 0, iz[in_b], iy[in_b], ix[in_b]] = 1.0
    if dilate_radius <= 0.0:
        return occ[0, 0] > 0.5
    rad_i = int(math.ceil(dilate_radius))
    g1 = torch.arange(-rad_i, rad_i + 1, device=device, dtype=torch.float32)
    gz, gy, gx = torch.meshgrid(g1, g1, g1, indexing="ij")
    ker = ((gz * gz + gy * gy + gx * gx) <= (dilate_radius * dilate_radius + 1e-6)).float()[
        None, None
    ]
    return F.conv3d(occ, ker, padding=rad_i)[0, 0] > 0.5


@torch.no_grad()
def discover_windings_in_cube(
    band_p,
    normal_zyx,
    embedding,
    phase,
    band_thresh=None,
    border=None,
    phase_tol=0.42,
    emb_cos_thresh=0.50,
    min_vox=None,
    max_windings=None,
    max_candidates=None,
    exclude_mask=None,
    valid_bounds=None,
):
    d, h, w = band_p.shape
    device = band_p.device
    large_cube = min(d, h, w) >= 160
    b_thr = 0.50 if band_thresh is None else float(band_thresh)
    brd = 0 if border is None else int(border)
    m_vox = (80 if large_cube else 100) if min_vox is None else int(min_vox)
    m_wind = (40 if large_cube else 24) if max_windings is None else int(max_windings)
    m_cand = (48000 if large_cube else 16000) if max_candidates is None else int(max_candidates)
    vd, vh, vw = (d, h, w) if valid_bounds is None else (int(valid_bounds[0]), int(valid_bounds[1]), int(valid_bounds[2]))

    inner = torch.zeros_like(band_p, dtype=torch.bool)
    if brd > 0 and brd * 2 < min(vd, vh, vw):
        inner[brd : vd - brd, brd : vh - brd, brd : vw - brd] = True
    else:
        inner[:vd, :vh, :vw] = True
    cand_mask = inner & (band_p > b_thr)
    if exclude_mask is not None:
        cand_mask = cand_mask & (~exclude_mask.to(device=device, dtype=torch.bool))
    cand_zyx = torch.nonzero(cand_mask, as_tuple=False)
    if cand_zyx.shape[0] < m_vox:
        return []

    scale_factor = 1.0
    if cand_zyx.shape[0] > m_cand:
        stride = max(1, cand_zyx.shape[0] // m_cand)
        cand_zyx = cand_zyx[::stride]
        scale_factor = float(stride)

    cz, cy, cx = cand_zyx[:, 0], cand_zyx[:, 1], cand_zyx[:, 2]
    c_phi = phase[cz, cy, cx].float()
    c_emb = F.normalize(embedding[:, cz, cy, cx].float().t(), dim=-1, eps=1e-6)
    c_norm = F.normalize(normal_zyx[:, cz, cy, cx].float().t(), dim=-1, eps=1e-6)
    c_band = band_p[cz, cy, cx].float()
    c_pts = cand_zyx.float()

    alive = torch.ones(c_pts.shape[0], dtype=torch.bool, device=device)
    min_sub = max(6, int(round(m_vox / scale_factor)))
    windings = []

    for _ in range(m_wind):
        rem = torch.nonzero(alive, as_tuple=False)[:, 0]
        if rem.numel() < min_sub:
            break
        r_phi = c_phi[rem]
        p_min = float(r_phi.min().item())
        p_max = float(r_phi.max().item())
        n_bins = max(4, int(round((p_max - p_min) / 0.15)) + 1)
        hist = torch.histc(r_phi, bins=n_bins, min=p_min, max=p_max + 1e-4)
        best_bin = int(hist.argmax().item())
        bin_center = p_min + (best_bin + 0.5) * (p_max - p_min + 1e-4) / n_bins
        in_bin = rem[(r_phi - bin_center).abs() <= 0.25]
        if in_bin.numel() == 0:
            in_bin = rem
        seed_idx = in_bin[c_band[in_bin].argmax()]
        e0 = c_emb[seed_idx]
        p0 = c_phi[seed_idx]

        sim = c_emb[rem] @ e0
        dphi = (c_phi[rem] - p0).abs()
        members = rem[(sim > emb_cos_thresh) & (dphi < phase_tol)]
        if members.numel() < min_sub:
            alive[members] = False
            alive[seed_idx] = False
            continue

        e_mean = F.normalize(c_emb[members].mean(dim=0), dim=0, eps=1e-6)
        p_med = c_phi[members].median()
        sim2 = c_emb[rem] @ e_mean
        dphi2 = (c_phi[rem] - p_med).abs()
        members = rem[(sim2 > emb_cos_thresh) & (dphi2 < phase_tol)]
        absorb = rem[
            ((sim2 > max(emb_cos_thresh + 0.05, 0.55)) & (dphi2 < 0.72))
            | ((sim2 > 0.35) & (dphi2 < 0.58))
        ]
        alive[absorb] = False
        alive[members] = False
        alive[seed_idx] = False
        if members.numel() < min_sub:
            continue

        pts_m = c_pts[members]
        centroid = pts_m.mean(dim=0, keepdim=True)
        dist_c = (pts_m - centroid).norm(dim=-1)
        anchor_idx = members[int(dist_c.argmin().item())]
        anchor_zyx = c_pts[anchor_idx]

        near = dist_c <= 14.0
        n_near = c_norm[members[near]] if near.any() else c_norm[anchor_idx : anchor_idx + 1]
        n0 = c_norm[anchor_idx]
        n_signs = torch.where((n_near @ n0) >= 0.0, 1.0, -1.0)[:, None]
        n_avg = F.normalize((n_near * n_signs).mean(dim=0), dim=0, eps=1e-6)
        frame_zyx = canonical_frame_torch(n_avg)

        windings.append(
            {
                "anchor_zyx": anchor_zyx,
                "frame_zyx": frame_zyx,
                "phi_m": c_phi[members].median(),
                "emb_m": F.normalize(c_emb[members].mean(dim=0), dim=0, eps=1e-6),
                "n_vox": int(round(members.numel() * scale_factor)),
            }
        )

    windings.sort(key=lambda item: int(item["n_vox"]), reverse=True)
    kept = []
    for cand in windings:
        dup = False
        for prev in kept:
            ec = float((cand["emb_m"] @ prev["emb_m"]).item())
            dp = abs(float(cand["phi_m"].item()) - float(prev["phi_m"].item()))
            if (dp < 0.72 and ec > 0.55) or (dp < 0.58 and ec > 0.30):
                dup = True
                break
        if not dup:
            kept.append(cand)
    kept.sort(key=lambda item: float(item["phi_m"].item()))
    return kept


def _sample_grouped_3d(vol_b, cube_idx, pts_zyx, padding_mode="border"):
    b, c, d, h, w = vol_b.shape
    m, n, _ = pts_zyx.shape
    z = pts_zyx[..., 0] / max(d - 1, 1) * 2.0 - 1.0
    y = pts_zyx[..., 1] / max(h - 1, 1) * 2.0 - 1.0
    x = pts_zyx[..., 2] / max(w - 1, 1) * 2.0 - 1.0
    grid_all = torch.stack((x, y, z), dim=-1)
    if b == 1:
        g = grid_all.reshape(1, m * n, 1, 1, 3)
        samp = F.grid_sample(vol_b.float(), g, mode="bilinear", padding_mode=padding_mode, align_corners=True)
        return samp[0, :, :, 0, 0].transpose(0, 1).reshape(m, n, c)
    out = vol_b.new_empty((m, n, c), dtype=torch.float32)
    for bi in range(b):
        sel = torch.nonzero(cube_idx == bi, as_tuple=False)[:, 0]
        if sel.numel() == 0:
            continue
        k = sel.numel()
        g = grid_all[sel].reshape(1, k * n, 1, 1, 3)
        samp = F.grid_sample(
            vol_b[bi : bi + 1].float(), g, mode="bilinear", padding_mode=padding_mode, align_corners=True
        )
        out[sel] = samp[0, :, :, 0, 0].transpose(0, 1).reshape(k, n, c)
    return out


class _CrossAttnBlock(nn.Module):
    def __init__(self, dim=384, heads=12, mlp_ratio=4.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.self_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.self_out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_q = nn.Linear(dim, dim, bias=False)
        self.cross_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.cross_out = nn.Linear(dim, dim)
        self.norm3 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x, kv):
        b, n, c = x.shape
        h, hd = self.heads, self.head_dim
        qkv = self.self_qkv(self.norm1(x)).reshape(b, n, 3, h, hd).permute(2, 0, 3, 1, 4)
        sa = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.self_out(sa.transpose(1, 2).reshape(b, n, c))
        m = kv.shape[1]
        q = self.cross_q(self.norm2(x)).reshape(b, n, h, hd).transpose(1, 2)
        k_v = self.cross_kv(self.norm_kv(kv)).reshape(b, m, 2, h, hd).permute(2, 0, 3, 1, 4)
        ca = F.scaled_dot_product_attention(q, k_v[0], k_v[1])
        x = x + self.cross_out(ca.transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(self.norm3(x))


class _Deformable3dSampleBlock(nn.Module):
    def __init__(self, dim=384, offsets_vx=(-8.0, 0.0, 8.0)):
        super().__init__()
        self.offsets_vx = tuple(float(v) for v in offsets_vx)
        in_dim = dim * len(self.offsets_vx)
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, dim)

    def forward(self, q, scene, pts_c, n_c, coord_shape):
        m, gc, _, _ = pts_c.shape
        n_q = gc * gc
        p_flat = pts_c.detach().reshape(m, n_q, 3)
        n_flat = n_c.detach().reshape(m, n_q, 3)
        all_pts = torch.cat([p_flat + off * n_flat for off in self.offsets_vx], dim=1)
        cd, ch, cw = float(coord_shape[0]), float(coord_shape[1]), float(coord_shape[2])
        gz = (all_pts[..., 0] + 0.5) / max(cd, 1.0) * 2.0 - 1.0
        gy = (all_pts[..., 1] + 0.5) / max(ch, 1.0) * 2.0 - 1.0
        gx = (all_pts[..., 2] + 0.5) / max(cw, 1.0) * 2.0 - 1.0
        grid = torch.stack((gx, gy, gz), dim=-1).view(m, len(self.offsets_vx) * n_q, 1, 1, 3)
        samp = F.grid_sample(scene.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        feat = (
            samp[:, :, :, 0, 0]
            .reshape(m, scene.shape[1], len(self.offsets_vx), n_q)
            .permute(0, 3, 2, 1)
            .reshape(m, n_q, len(self.offsets_vx) * scene.shape[1])
            .to(dtype=q.dtype)
        )
        return q + self.proj(self.norm(feat))


class _CrossSheetAttnBlock(nn.Module):
    def __init__(self, dim=384, heads=12, pool_grid=5):
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.pool_grid = int(pool_grid)
        self.pos_enc = nn.Sequential(nn.Linear(4, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.null_kv = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, q, pts_c, phi_m, cube_idx, coord_shape):
        m, n_q, c = q.shape
        gc = pts_c.shape[1]
        p = min(self.pool_grid, gc)
        k_per = p * p
        h, hd = self.heads, self.head_dim
        device = q.device
        scale = torch.tensor(
            [max(float(coord_shape[0]), 1.0), max(float(coord_shape[1]), 1.0), max(float(coord_shape[2]), 1.0)],
            device=device,
            dtype=torch.float32,
        )
        pts_norm = (pts_c.detach().float() / scale[None, None, None, :]) * 2.0 - 1.0
        q_2d = q.transpose(1, 2).reshape(m, c, gc, gc)
        s_feat = F.adaptive_avg_pool2d(q_2d, (p, p)).flatten(2).transpose(1, 2)
        s_pts = F.adaptive_avg_pool2d(pts_norm.permute(0, 3, 1, 2), (p, p)).flatten(2).transpose(1, 2)
        q_pts = pts_norm.reshape(m, n_q, 3)
        phi_d = phi_m.detach().float()
        out = q.clone()
        for bi in torch.unique(cube_idx).tolist():
            sel = torch.nonzero(cube_idx == bi, as_tuple=False)[:, 0]
            mc = int(sel.shape[0])
            if mc == 0:
                continue
            phi_c = phi_d[sel]
            phi_rel = ((phi_c - phi_c.mean()) / 4.0).clamp(-3.0, 3.0)
            coord_q = torch.cat((q_pts[sel], phi_rel[:, None, None].expand(mc, n_q, 1)), dim=-1).to(dtype=q.dtype)
            coord_k = torch.cat((s_pts[sel], phi_rel[:, None, None].expand(mc, k_per, 1)), dim=-1).to(dtype=q.dtype)
            pe_q = self.pos_enc(coord_q)
            pe_k = self.pos_enc(coord_k)
            q_in = self.norm_q(q[sel]) + pe_q
            q_h = self.q_proj(q_in).reshape(mc, n_q, h, hd).transpose(1, 2)
            s_tok = (self.norm_kv(s_feat[sel]) + pe_k).reshape(1, mc * k_per, c)
            kv_pool = torch.cat((s_tok, self.null_kv.to(dtype=s_tok.dtype)), dim=1)
            kv_len = kv_pool.shape[1]
            k_v = self.kv_proj(kv_pool).reshape(1, kv_len, 2, h, hd).permute(2, 0, 3, 1, 4)
            k_h = k_v[0].expand(mc, -1, -1, -1)
            v_h = k_v[1].expand(mc, -1, -1, -1)
            sheet_ids = torch.arange(mc, device=device)
            tok_owner = sheet_ids.repeat_interleave(k_per)
            allow_other = tok_owner[None, :] != sheet_ids[:, None]
            allow_null = torch.ones((mc, 1), dtype=torch.bool, device=device)
            attn_mask = torch.cat((allow_other, allow_null), dim=1)[:, None, None, :]
            ca = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=attn_mask)
            delta = self.out_proj(ca.transpose(1, 2).reshape(mc, n_q, c)).to(dtype=out.dtype)
            out[sel] = q[sel] + delta
        return out


class _Res2dBlock(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.net(x)


def _sincos_2d(grid_size, dim, device):
    half = dim // 4
    freqs = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(half - 1, 1))
    )
    c = torch.linspace(-1.0, 1.0, grid_size, device=device, dtype=torch.float32)
    uu, vv = torch.meshgrid(c, c, indexing="ij")
    au = uu.reshape(-1, 1) * freqs[None, :] * math.pi
    av = vv.reshape(-1, 1) * freqs[None, :] * math.pi
    return torch.cat((au.sin(), au.cos(), av.sin(), av.cos()), dim=-1)[None]


class AtlasSurfaceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dim = 384
        self.coarse_grid = 25
        self.fine_grid = 49
        self.spacing = 5.0
        self.coarse_spacing = self.spacing * (self.fine_grid - 1) / (self.coarse_grid - 1)
        self.span_half = 0.5 * (self.fine_grid - 1) * self.spacing
        self.coarse_span_scale = 2.0
        self.tap_layers = (2, 5, 8)
        self.refine_radii = (
            (-16.0, -10.0, -5.0, 0.0, 5.0, 10.0, 16.0),
            (-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0),
            (-3.0, -1.5, -0.75, 0.0, 0.75, 1.5, 3.0),
        )
        self.refine_caps = (24.0, 8.0, 3.0)
        self.num_refine = len(self.refine_radii)

        self.winding = AtlasWindingModel()
        self.tok_proj = _reduce(480, self.dim - 64)
        self.aff_proj = _reduce(12, 64)
        self.scene_fuse = _reduce(self.dim, self.dim)
        self.uv_query = nn.Parameter(torch.zeros(1, self.coarse_grid * self.coarse_grid, self.dim))
        self.blocks = nn.ModuleList([_CrossAttnBlock(self.dim, 12) for _ in range(10)])
        self.deform_blocks = nn.ModuleDict(
            {str(i): _Deformable3dSampleBlock(self.dim) for i in self.tap_layers}
        )
        self.cross_sheet_blocks = nn.ModuleDict(
            {str(i): _CrossSheetAttnBlock(self.dim, 12, 5) for i in self.tap_layers}
        )
        self.coarse_norm = nn.LayerNorm(self.dim)
        self.coarse_delta = nn.Linear(self.dim, 3)
        self.coarse_valid = nn.Linear(self.dim, 1)
        self.q_to_fine = nn.Conv2d(self.dim, 64, 1)
        rc = 160
        dils = (1, 2, 4, 1)
        self.refiners = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(104 + 4 * len(self.refine_radii[r_idx]), rc, 3, padding=1, bias=False),
                    *[_Res2dBlock(rc, dilation=d) for d in dils],
                    nn.GroupNorm(8, rc),
                    nn.SiLU(),
                )
                for r_idx in range(self.num_refine)
            ]
        )
        self.refine_delta = nn.ModuleList([nn.Conv2d(rc, 3, 1) for _ in range(self.num_refine)])
        self.refine_valid = nn.ModuleList([nn.Conv2d(rc, 1, 1) for _ in range(self.num_refine)])
        uv_lin = torch.linspace(-1.0, 1.0, self.fine_grid, dtype=torch.float32)
        uu, vv = torch.meshgrid(uv_lin, uv_lin, indexing="ij")
        self.register_buffer("uv_fine", torch.stack((uu, vv), dim=0)[None], persistent=False)
        self.register_buffer("pos_2d_buf", _sincos_2d(self.coarse_grid, self.dim, torch.device("cpu")), persistent=False)

    def encode_cube(self, ct):
        w_out = self.winding.forward_with_features(ct)
        band_p = w_out["band"].sigmoid()
        normal_zyx = w_out["normal"][:, [2, 1, 0]]
        band_half = F.avg_pool3d(band_p, 2)
        normal_half = F.normalize(F.avg_pool3d(normal_zyx, 2), dim=1, eps=1e-6)
        emb_half = F.normalize(F.avg_pool3d(w_out["embedding"], 2), dim=1, eps=1e-6)
        phase_half = F.avg_pool3d(w_out["phase"], 2)
        return {
            "tok_proj": self.tok_proj(w_out["tokens"]),
            "feat": w_out["feat"],
            "band_p": band_p,
            "normal_zyx": normal_zyx,
            "embedding": w_out["embedding"],
            "phase": w_out["phase"],
            "band_64": band_half,
            "normal_64": normal_half,
            "emb_64": emb_half,
            "phase_64": phase_half,
        }

    def _build_winding_affinity_tok(self, enc, cube_idx, anchor_zyx, frame_zyx, phi_m, emb_m):
        m = cube_idx.shape[0]
        device = cube_idx.device
        band_h = enc["band_64"]
        normal_h = enc["normal_64"]
        emb_h = enc["emb_64"]
        phase_h = enc["phase_64"]
        gd, gh, gw = band_h.shape[2] // 4, band_h.shape[3] // 4, band_h.shape[4] // 4
        side_half = max(0.5 * float(enc["band_p"].shape[2]), 1.0)
        cz = torch.arange(gd, device=device, dtype=torch.float32) * 8.0 + 4.0
        cy = torch.arange(gh, device=device, dtype=torch.float32) * 8.0 + 4.0
        cx = torch.arange(gw, device=device, dtype=torch.float32) * 8.0 + 4.0
        zz, yy, xx = torch.meshgrid(cz, cy, cx, indexing="ij")
        c_tok = torch.stack((zz, yy, xx), dim=-1)
        work_dtype = (
            torch.get_autocast_dtype(device.type)
            if (device.type == "cuda" and torch.is_autocast_enabled())
            else torch.float32
        )
        chunks = []
        for s0 in range(0, m, 16):
            s1 = min(m, s0 + 16)
            ci = cube_idx[s0:s1]
            em = emb_m[s0:s1].to(dtype=work_dtype)
            anc = anchor_zyx[s0:s1]
            fr = frame_zyx[s0:s1]
            bh = band_h[ci].to(dtype=work_dtype)
            eh = emb_h[ci].to(dtype=work_dtype)
            nh = normal_h[ci].to(dtype=work_dtype)
            cos_h = torch.einsum("kczyx,kc->kzyx", eh, em).unsqueeze(1)
            dphi_h = (
                phase_h[ci].float() - phi_m[s0:s1].float()[:, None, None, None, None]
            ).clamp(-4.0, 4.0).to(dtype=work_dtype)
            w_self = bh * torch.sigmoid((cos_h - 0.5) * 8.0) * torch.exp(-0.5 * (dphi_h / 0.35).square())
            w_adj = bh * torch.exp(-0.5 * ((dphi_h.abs() - 1.0) / 0.35).square())
            f_self_max = F.max_pool3d(w_self, 4)
            f_self_avg = F.avg_pool3d(w_self, 4)
            f_adj_max = F.max_pool3d(w_adj, 4)
            f_cos_max = F.max_pool3d(cos_h, 4)
            f_dphi_avg = F.avg_pool3d(dphi_h, 4) / 4.0
            f_band_max = F.max_pool3d(bh, 4)
            n_t = F.avg_pool3d(nh, 4).float()
            n_loc = torch.einsum("kij,kjzyx->kizyx", fr, n_t).to(dtype=work_dtype)
            rel = (c_tok[None] - anc[:, None, None, None, :]) / side_half
            rel_loc = torch.einsum("kij,kzyxj->kizyx", fr, rel).to(dtype=work_dtype)
            chunks.append(
                torch.cat(
                    (f_self_max, f_self_avg, f_adj_max, f_cos_max, f_dphi_avg, f_band_max, n_loc, rel_loc),
                    dim=1,
                )
            )
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _sample_normal_profile(self, enc, cube_idx, pts_fine, n_loc, phi_m, emb_m, offs):
        m, g, _, _ = pts_fine.shape
        n_pts = g * g
        pts_flat = pts_fine.reshape(m, n_pts, 3)
        n_flat = n_loc.reshape(m, n_pts, 3)
        all_pts = torch.cat([pts_flat + o * n_flat for o in offs], dim=1)
        d_vol, h_vol, w_vol = enc["band_p"].shape[2:]
        in_all = (
            (all_pts[..., 0] >= 0.0)
            & (all_pts[..., 0] <= d_vol - 1.0)
            & (all_pts[..., 1] >= 0.0)
            & (all_pts[..., 1] <= h_vol - 1.0)
            & (all_pts[..., 2] >= 0.0)
            & (all_pts[..., 2] <= w_vol - 1.0)
        ).unsqueeze(-1)
        b_s = _sample_grouped_3d(enc["band_p"], cube_idx, all_pts, padding_mode="zeros")
        p_s = _sample_grouped_3d(enc["phase"], cube_idx, all_pts, padding_mode="border")
        e_s = _sample_grouped_3d(enc["embedding"], cube_idx, all_pts, padding_mode="zeros")
        n_s = _sample_grouped_3d(enc["normal_zyx"], cube_idx, all_pts, padding_mode="zeros")
        cos_raw = (F.normalize(e_s, dim=-1, eps=1e-6) * emb_m[:, None, :]).sum(dim=-1, keepdim=True)
        cos_s = torch.where(in_all, cos_raw, torch.zeros_like(cos_raw))
        dphi_raw = (p_s - phi_m[:, None, None]).clamp(-3.0, 3.0) / 3.0
        dphi_s = torch.where(in_all, dphi_raw, torch.ones_like(dphi_raw))
        n_rep = n_flat.repeat(1, len(offs), 1)
        ncos_raw = (F.normalize(n_s, dim=-1, eps=1e-6) * n_rep).sum(dim=-1, keepdim=True).abs()
        ncos_s = torch.where(in_all, ncos_raw, torch.zeros_like(ncos_raw))
        prof = torch.cat((b_s, cos_s, dphi_s, ncos_s), dim=-1)
        prof = prof.reshape(m, len(offs), g, g, 4).permute(0, 1, 4, 2, 3).reshape(m, len(offs) * 4, g, g)
        f0 = _sample_grouped_3d(enc["feat"], cube_idx, pts_flat, padding_mode="zeros")
        f0 = f0.reshape(m, g, g, 32).permute(0, 3, 1, 2)
        return torch.cat((prof, f0), dim=1)

    def decode_windings(self, enc, cube_idx, anchor_zyx, frame_zyx, phi_m=None, emb_m=None):
        m = cube_idx.shape[0]
        c_shape = tuple(int(v) for v in enc["band_p"].shape[2:])
        if phi_m is None:
            phi_m = _sample_grouped_3d(enc["phase"], cube_idx, anchor_zyx[:, None, :])[:, 0, 0]
        if emb_m is None:
            emb_m = F.normalize(
                _sample_grouped_3d(enc["embedding"], cube_idx, anchor_zyx[:, None, :])[:, 0, :],
                dim=-1,
                eps=1e-6,
            )
        aff_tok = self._build_winding_affinity_tok(enc, cube_idx, anchor_zyx, frame_zyx, phi_m, emb_m)
        aff_f = self.aff_proj(aff_tok)
        fuse_w = self.scene_fuse[0].weight
        c_tok_ch = enc["tok_proj"].shape[1]
        tok_fused = F.conv3d(enc["tok_proj"], fuse_w[:, :c_tok_ch], None)
        aff_fused = F.conv3d(aff_f, fuse_w[:, c_tok_ch:], self.scene_fuse[0].bias)
        scene = self.scene_fuse[2](self.scene_fuse[1](tok_fused[cube_idx] + aff_fused))
        kv = (
            F.avg_pool3d(scene, 2).flatten(2).transpose(1, 2)
            if min(scene.shape[2:]) >= 4
            else scene.flatten(2).transpose(1, 2)
        )
        gc, gf = self.coarse_grid, self.fine_grid
        p_init_c = make_plane_grid_torch(anchor_zyx, frame_zyx, gc, self.coarse_spacing)
        tu, tv, nn_m = frame_zyx[:, 0], frame_zyx[:, 1], frame_zyx[:, 2]

        def _coarse_pts(q_n):
            raw_in = self.coarse_delta(q_n).float()
            cs = self.coarse_span_scale
            raw_d = (self.span_half * cs) * torch.tanh(raw_in / cs).reshape(m, gc, gc, 3)
            return (
                p_init_c
                + raw_d[..., 0:1] * tu[:, None, None, :]
                + raw_d[..., 1:2] * tv[:, None, None, :]
                + raw_d[..., 2:3] * nn_m[:, None, None, :]
            )

        q = (self.uv_query + self.pos_2d_buf.to(dtype=self.uv_query.dtype)).expand(m, -1, -1)
        for b_idx, blk in enumerate(self.blocks):
            q = blk(q, kv)
            key = str(b_idx)
            if key in self.deform_blocks or key in self.cross_sheet_blocks:
                pts_mid = _coarse_pts(self.coarse_norm(q)).detach()
                if key in self.deform_blocks:
                    n_mid = grid_normals_torch(pts_mid, nn_m)
                    q = self.deform_blocks[key](q, scene, pts_mid, n_mid, c_shape)
                if key in self.cross_sheet_blocks:
                    q = self.cross_sheet_blocks[key](q, pts_mid, phi_m, cube_idx, c_shape)
        q_out = self.coarse_norm(q)
        pts_c = _coarse_pts(q_out)
        pts_f = F.interpolate(
            pts_c.permute(0, 3, 1, 2), size=(gf, gf), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        q_2d = q_out.transpose(1, 2).reshape(m, self.dim, gc, gc)
        q_fine = F.interpolate(self.q_to_fine(q_2d), size=(gf, gf), mode="bilinear", align_corners=True).float()
        p_init_f = make_plane_grid_torch(anchor_zyx, frame_zyx, gf, self.spacing)
        uv_f = self.uv_fine.expand(m, -1, -1, -1)
        valid_f = None
        for r_idx in range(self.num_refine):
            tu_loc, tv_loc, n_loc = local_grid_frame_torch(pts_f.detach(), frame_zyx)
            prof = self._sample_normal_profile(
                enc, cube_idx, pts_f.detach(), n_loc, phi_m, emb_m, self.refine_radii[r_idx]
            )
            disp_loc = torch.einsum("mij,muvj->miuv", frame_zyx, (pts_f.detach() - p_init_f) / self.span_half)
            n_loc_frame = torch.einsum("mij,muvj->miuv", frame_zyx, n_loc)
            inp = torch.cat((q_fine, prof, uv_f, disp_loc, n_loc_frame), dim=1)
            h_f = self.refiners[r_idx](inp)
            dd = self.refine_caps[r_idx] * torch.tanh(self.refine_delta[r_idx](h_f).float()).permute(0, 2, 3, 1)
            pts_f = pts_f + dd[..., 0:1] * tu_loc + dd[..., 1:2] * tv_loc + dd[..., 2:3] * n_loc
            valid_f = self.refine_valid[r_idx](h_f).float()[:, 0]
        return {"pts_33": pts_f, "valid_33": valid_f, "phi_m": phi_m, "emb_m": emb_m}

    def _decode_winding_list(self, enc, windings, device):
        m = len(windings)
        cube_idx = torch.zeros(m, dtype=torch.long, device=device)
        anchor_zyx = torch.stack([w["anchor_zyx"] for w in windings], dim=0)
        frame_zyx = torch.stack([w["frame_zyx"] for w in windings], dim=0)
        phi_m = torch.stack([w["phi_m"] for w in windings], dim=0)
        emb_m = torch.stack([w["emb_m"] for w in windings], dim=0)
        return self.decode_windings(enc, cube_idx, anchor_zyx, frame_zyx, phi_m, emb_m)

    @torch.no_grad()
    def infer_encoded_cube(
        self,
        enc,
        valid_bounds=None,
        band_thresh=None,
        min_vox=None,
        max_windings=None,
        max_candidates=None,
        residual_pass=True,
        max_residual=16,
        residual_dilate_vx=2.2,
        residual_trim_vx=1.6,
        residual_min_vox=60,
        residual_min_new_verts=24,
    ):
        band_3d = enc["band_p"][0, 0]
        norm_3d = enc["normal_zyx"][0]
        emb_3d = enc["embedding"][0]
        phase_3d = enc["phase"][0, 0]
        d, h, w = band_3d.shape
        device = band_3d.device

        windings = discover_windings_in_cube(
            band_3d,
            norm_3d,
            emb_3d,
            phase_3d,
            band_thresh=band_thresh,
            min_vox=min_vox,
            max_windings=max_windings,
            max_candidates=max_candidates,
            valid_bounds=valid_bounds,
        )
        if not windings:
            return {"windings": [], "pred": None}
        pred = self._decode_winding_list(enc, windings, device)

        if residual_pass and max_residual > 0:
            val_p1 = pred["valid_33"].float().sigmoid() > 0.5
            cov_seed = rasterize_surfaces_occupancy(
                pred["pts_33"], val_p1, (d, h, w), upsample_factor=4, dilate_radius=residual_dilate_vx
            )
            res_windings = discover_windings_in_cube(
                band_3d,
                norm_3d,
                emb_3d,
                phase_3d,
                band_thresh=band_thresh,
                min_vox=residual_min_vox,
                max_windings=max_residual,
                max_candidates=max_candidates,
                exclude_mask=cov_seed,
                valid_bounds=valid_bounds,
            )
            if res_windings:
                pred_r = self._decode_winding_list(enc, res_windings, device)
                cov_trim = rasterize_surfaces_occupancy(
                    pred["pts_33"], val_p1, (d, h, w), upsample_factor=4, dilate_radius=residual_trim_vx
                )
                pts_r = pred_r["pts_33"].float()
                val_r_logits = pred_r["valid_33"].clone()
                val_r_bool = val_r_logits.float().sigmoid() > 0.5
                keep_idx = []
                order = sorted(range(len(res_windings)), key=lambda i: int(val_r_bool[i].sum().item()), reverse=True)
                for ri in order:
                    vr = val_r_bool[ri]
                    if int(vr.sum().item()) < residual_min_new_verts:
                        continue
                    pr = pts_r[ri]
                    iz = pr[..., 0].round().long()
                    iy = pr[..., 1].round().long()
                    ix = pr[..., 2].round().long()
                    in_b = (iz >= 0) & (iz < d) & (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
                    hit = torch.zeros_like(vr)
                    if bool(in_b.any()):
                        hit[in_b] = cov_trim[iz[in_b], iy[in_b], ix[in_b]]
                    new_mask = vr & (~hit)
                    if int(new_mask.sum().item()) < residual_min_new_verts:
                        continue
                    val_r_logits[ri] = torch.where(
                        hit, torch.full_like(val_r_logits[ri], -10.0), val_r_logits[ri]
                    )
                    cov_trim = cov_trim | rasterize_surfaces_occupancy(
                        pts_r[ri : ri + 1], new_mask[None], (d, h, w), upsample_factor=4, dilate_radius=residual_trim_vx
                    )
                    keep_idx.append(ri)
                if keep_idx:
                    pred_r["valid_33"] = val_r_logits
                    sel_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                    for ri in keep_idx:
                        windings.append(res_windings[ri])
                    pred = {k: torch.cat((v, pred_r[k][sel_t]), dim=0) for k, v in pred.items()}

        return {"windings": windings, "pred": pred}

    @torch.no_grad()
    def infer_cube_all_windings(self, ct_single, **kwargs):
        ct_b = ct_single[None] if ct_single.ndim == 3 else ct_single
        enc = self.encode_cube(ct_b)
        out = self.infer_encoded_cube(enc, **kwargs)
        out["enc"] = enc
        return out


def load_wsm(weights=None, device="cuda", fetch=True):
    path = Path(resolve_weights(weights, fetch=fetch))
    state = load_safetensors(path) if path.suffix == ".safetensors" else extract_wsm_state(path)
    model = AtlasSurfaceModel()
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    if str(device).startswith("cuda"):
        w = model.winding
        for mod in (w.atlas.decoder, w.token_refine, w.token_ctx, w.embed_head, w.phase_head, model.tok_proj):
            mod.to(memory_format=torch.channels_last_3d)
    return model
