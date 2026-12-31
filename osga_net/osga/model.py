"""OSGA-Net: Ossification-Structure Graph Attention Network (pure-PyTorch, no PyG needed)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    efficientnet_v2_s, EfficientNet_V2_S_Weights,
    efficientnet_v2_m, EfficientNet_V2_M_Weights,
    convnext_small, ConvNeXt_Small_Weights,
    convnext_base, ConvNeXt_Base_Weights,
)
from torchvision.ops import roi_align

from .landmarks import NUM_NODES, build_adjacency, get_landmark_scheme

NUM_BINS = 228                     # 1..228 months
SOFTARGMAX_BETA = 30.0

BACKBONE_SPECS: dict[str, dict] = {
    "effnetv2_s": {"c3": 64, "c4": 160, "c5": 1280, "idx3": 3, "idx4": 5},
    "effnetv2_m": {"c3": 80, "c4": 176, "c5": 1280, "idx3": 3, "idx4": 5},
    "convnext_small": {"c3": 192, "c4": 384, "c5": 768, "idx3": 3, "idx4": 5},
    "convnext_base": {"c3": 256, "c4": 512, "c5": 1024, "idx3": 3, "idx4": 5},
}


def build_backbone_features(backbone_name: str, pretrained: bool) -> nn.Module:
    nm = str(backbone_name or "effnetv2_s").lower()
    if nm == "effnetv2_s":
        return efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None).features
    if nm == "effnetv2_m":
        return efficientnet_v2_m(weights=EfficientNet_V2_M_Weights.IMAGENET1K_V1 if pretrained else None).features
    if nm == "convnext_small":
        return convnext_small(weights=ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None).features
    if nm == "convnext_base":
        return convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None).features
    raise ValueError(f"Unsupported backbone_name '{backbone_name}'; choose {'|'.join(BACKBONE_SPECS)}")


def _uniform_grid_coords() -> torch.Tensor:
    """Fixed uniform 13-region normalized centers covering [0.2, 0.8]^2 (row counts 4-3-3-3)."""
    rows = [
        (0.20, [0.20, 0.40, 0.60, 0.80]),
        (0.40, [0.25, 0.50, 0.75]),
        (0.60, [0.25, 0.50, 0.75]),
        (0.80, [0.25, 0.50, 0.75]),
    ]
    return torch.tensor([[x, y] for y, xs in rows for x in xs], dtype=torch.float32)


def effnet_features(pretrained: bool) -> nn.Module:
    w = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
    return efficientnet_v2_s(weights=w).features          # 1280 x H/32 x W/32


class GATLayer(nn.Module):
    """Dense multi-head graph attention over a fixed adjacency (13 nodes -> dense is cheapest)."""

    def __init__(self, din, dout, heads=4, dropout=0.1):
        super().__init__()
        self.H, self.F = heads, dout
        self.W = nn.Linear(din, heads * dout, bias=False)
        self.a_src = nn.Parameter(torch.empty(1, heads, 1, dout))
        self.a_dst = nn.Parameter(torch.empty(1, heads, 1, dout))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
        self.res = nn.Identity() if din == heads * dout else nn.Linear(din, heads * dout, bias=False)
        self.norm = nn.LayerNorm(heads * dout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj, adj_bias=None):                              # x (B,N,din), adj (N,N)
        B, N, _ = x.shape
        h = self.W(x).view(B, N, self.H, self.F).transpose(1, 2)          # B,H,N,F
        e = (h * self.a_src).sum(-1).unsqueeze(-1) + (h * self.a_dst).sum(-1).unsqueeze(-2)
        e = F.leaky_relu(e, 0.2)
        if adj_bias is not None:
            e = e + adj_bias.unsqueeze(0).unsqueeze(0)
        else:
            e = e.masked_fill(adj.unsqueeze(0).unsqueeze(0) == 0, float("-inf"))
        a = self.drop(torch.softmax(e, -1))
        out = (a @ h).transpose(1, 2).reshape(B, N, self.H * self.F)
        return self.norm(F.elu(out + self.res(x))), a


class GeMPool2d(nn.Module):
    """Generalized Mean Pooling (p=3 init) for global hand context branch."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(1.0, 6.0)
        return F.avg_pool2d(x.float().clamp(min=self.eps).pow(p), (x.shape[-2], x.shape[-1])).pow(1.0 / p).flatten(1)


def _make_coord_grid(B: int, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
    ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
    return grid


class MultiScaleLandmarkHead(nn.Module):
    """Top-down FPN + CoordConv anatomical heatmap detector tapping EfficientNetV2-S strides 8, 16, and 32."""

    def __init__(self, c3_ch: int = 64, c4_ch: int = 160, c5_ch: int = 1280, fp_dim: int = 192, num_nodes: int = NUM_NODES):
        super().__init__()
        self.lat5 = nn.Conv2d(c5_ch, fp_dim, 1)
        self.lat4 = nn.Conv2d(c4_ch, fp_dim, 1)
        self.lat3 = nn.Conv2d(c3_ch, fp_dim, 1)
        self.smooth5 = nn.Sequential(nn.Conv2d(fp_dim, fp_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fp_dim), nn.ReLU(True))
        self.smooth4 = nn.Sequential(nn.Conv2d(fp_dim, fp_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fp_dim), nn.ReLU(True))
        self.smooth3 = nn.Sequential(nn.Conv2d(fp_dim, fp_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fp_dim), nn.ReLU(True))
        self.decoder = nn.Sequential(
            nn.Conv2d(fp_dim + 2, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, num_nodes, 1),
        )

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor) -> torch.Tensor:
        p5 = self.smooth5(self.lat5(c5))
        p4 = self.smooth4(self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        grid = _make_coord_grid(p3.shape[0], p3.shape[2], p3.shape[3], p3.device, p3.dtype)
        return self.decoder(torch.cat([p3, grid], dim=1))


class OSGANet(nn.Module):
    def __init__(self, pretrained=True, use_landmark=True, use_film=True, use_gat=True,
                 ordinal=True, use_chron=False, feat_dim=1280, gat_dim=256, heads=4,
                 num_bins=NUM_BINS, roi_frac=0.17, dropout=0.2, detach_roi_coords=True,
                 heat_mode: str = "standard", landmark_scheme: str = "legacy13",
                 use_global_branch: bool = False, global_pool: str = "gem",
                 pool_source: str = "c5", pool_mode: str = "roi_align",
                 late_sex_embed: bool = False, learnable_adj_alpha: float = 0.0,
                 drop_path_rate: float = 0.0, detach_soft_heatmap: bool | None = None,
                 backbone_name: str = "effnetv2_s", use_sex_residual_head: bool = False):
        super().__init__()
        if heat_mode not in ("standard", "multiscale"):
            raise ValueError(f"Unsupported heat_mode '{heat_mode}'; expected 'standard' or 'multiscale'")
        if pool_source not in ("c5", "c4"):
            raise ValueError(f"Unsupported pool_source '{pool_source}'; expected 'c5' or 'c4'")
        if pool_mode not in ("roi_align", "soft_heatmap"):
            raise ValueError(f"Unsupported pool_mode '{pool_mode}'; expected 'roi_align' or 'soft_heatmap'")
        if global_pool not in ("gem", "gap"):
            raise ValueError(f"Unsupported global_pool '{global_pool}'; expected 'gem' or 'gap'")
        bb_name = str(backbone_name or "effnetv2_s").lower()
        if bb_name not in BACKBONE_SPECS:
            raise ValueError(f"Unsupported backbone_name '{backbone_name}'; choose {'|'.join(BACKBONE_SPECS)}")
        bb_spec = BACKBONE_SPECS[bb_name]
        c3_ch, c4_ch, D = int(bb_spec["c3"]), int(bb_spec["c4"]), int(bb_spec["c5"]) if bb_name != "effnetv2_s" else int(feat_dim)
        get_landmark_scheme(landmark_scheme)
        resolved_detach_soft = bool(detach_roi_coords) if detach_soft_heatmap is None else bool(detach_soft_heatmap)
        self.cfg = dict(
            pretrained=pretrained, use_landmark=use_landmark, use_film=use_film, use_gat=use_gat,
            ordinal=ordinal, use_chron=use_chron, detach_roi_coords=detach_roi_coords,
            detach_soft_heatmap=resolved_detach_soft,
            heat_mode=heat_mode, landmark_scheme=landmark_scheme,
            roi_frac=roi_frac, dropout=dropout,
            use_global_branch=use_global_branch, global_pool=global_pool,
            pool_source=pool_source, pool_mode=pool_mode,
            late_sex_embed=late_sex_embed, learnable_adj_alpha=learnable_adj_alpha,
            drop_path_rate=drop_path_rate,
            backbone_name=bb_name,
            use_sex_residual_head=bool(use_sex_residual_head),
        )
        self.use_landmark, self.use_film, self.use_gat = use_landmark, use_film, use_gat
        self.ordinal, self.use_chron, self.roi_frac = ordinal, use_chron, roi_frac
        self.detach_roi_coords = detach_roi_coords
        self.detach_soft_heatmap = resolved_detach_soft
        self.heat_mode = heat_mode
        self.landmark_scheme = landmark_scheme
        self.backbone_name = bb_name
        self._bb_idx3, self._bb_idx4 = int(bb_spec["idx3"]), int(bb_spec["idx4"])
        self.use_global_branch = bool(use_global_branch)
        self.pool_source = pool_source
        self.pool_mode = pool_mode
        self.late_sex_embed = bool(late_sex_embed)
        self.learnable_adj_alpha = float(learnable_adj_alpha)
        self.use_sex_residual_head = bool(use_sex_residual_head)
        self.backbone = build_backbone_features(bb_name, pretrained)
        if drop_path_rate > 0.0:
            sd_mods = [m for m in self.backbone.modules() if m.__class__.__name__ == "StochasticDepth"]
            for i, m in enumerate(sd_mods):
                m.p = float(drop_path_rate) * (i / max(1, len(sd_mods) - 1))
        if self.pool_source == "c4":
            self.c4_proj = nn.Sequential(
                nn.Conv2d(c4_ch, D, 1, bias=False), nn.BatchNorm2d(D), nn.SiLU(True)
            )
        if use_landmark:
            if heat_mode == "multiscale":
                self.heat_head = MultiScaleLandmarkHead(c3_ch=c3_ch, c4_ch=c4_ch, c5_ch=D, num_nodes=NUM_NODES)
            else:
                self.heat_head = nn.Sequential(
                    nn.Conv2d(D, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.Upsample(scale_factor=2),
                    nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.Upsample(scale_factor=2),
                    nn.Conv2d(128, NUM_NODES, 1))                       # heat size = input/8
        else:                                                       # ablation: fixed uniform 13-region grid
            self.register_buffer("grid_coords", _uniform_grid_coords())
        self.coord_embed = nn.Linear(2, D)
        # metadata encoder is shared by FiLM (full model) and by the "-FiLM" ablation, which injects the
        # SAME metadata by concatenation so the ablation isolates the fusion operator (paper Table V).
        self.meta_mlp = nn.Sequential(nn.Linear(3, 64), nn.ReLU(True), nn.Linear(64, 128), nn.ReLU(True))
        if not use_film:
            self.concat_proj = nn.Sequential(nn.Linear(D + 128, D), nn.ReLU(True), nn.LayerNorm(D))
        if use_film:
            self.node_emb = nn.Parameter(torch.randn(NUM_NODES, 128) * 0.02)
            self.film = nn.Linear(128, 2 * D)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)      # identity at init
        gd = gat_dim * heads
        if use_gat:
            self.gat1 = GATLayer(D, gat_dim, heads)
            self.gat2 = GATLayer(gd, gat_dim, heads)
            self.register_buffer("adj", torch.from_numpy(build_adjacency(landmark_scheme)))
            if self.learnable_adj_alpha > 0.0:
                self.adj_res = nn.Parameter(torch.zeros(NUM_NODES, NUM_NODES))
            self.readout = nn.Linear(gd, 1)
        head_in = gd if use_gat else D                              # no_gat pools 13x1280 -> 1280
        if self.use_global_branch:
            self.global_pool = GeMPool2d(p=3.0) if global_pool == "gem" else nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.global_proj = nn.Sequential(nn.Linear(D, 512), nn.LayerNorm(512), nn.SiLU(True))
            head_in += 512
        if self.late_sex_embed:
            self.late_sex_proj = nn.Sequential(nn.Linear(1, 64), nn.SiLU(True), nn.Linear(64, 64))
            head_in += 64
        self.head = nn.Sequential(nn.Linear(head_in, 512), nn.ReLU(True), nn.Dropout(dropout),
                                  nn.Linear(512, num_bins if ordinal else 1))
        if self.use_sex_residual_head:
            # Zero-init sex-conditioned residual correction (in months) capturing puberty divergence
            self.sex_res_head = nn.Sequential(
                nn.Linear(head_in + 1, 128), nn.SiLU(True), nn.Linear(128, 1)
            )
            nn.init.zeros_(self.sex_res_head[-1].weight)
            nn.init.zeros_(self.sex_res_head[-1].bias)
        self.register_buffer("bins", torch.arange(1, num_bins + 1, dtype=torch.float32))

    # ---- parameter groups (backbone gets a lower LR) ----
    def backbone_params(self):
        return list(self.backbone.parameters())

    def other_params(self):
        ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    @staticmethod
    def soft_argmax(heat):
        B, K, H, W = heat.shape
        p = torch.softmax(heat.float().flatten(2) * SOFTARGMAX_BETA, -1).view(B, K, H, W)
        xs = (torch.arange(W, device=heat.device, dtype=torch.float32) + 0.5) / W
        ys = (torch.arange(H, device=heat.device, dtype=torch.float32) + 0.5) / H
        return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)     # B,K,2

    @staticmethod
    def soft_argmax_with_stats(heat):
        """Return (coords [B,K,2], spatial_std [B,K], norm_entropy [B,K], peak_mass [B,K])."""
        B, K, H, W = heat.shape
        p_flat = torch.softmax(heat.float().flatten(2) * SOFTARGMAX_BETA, -1)
        p = p_flat.view(B, K, H, W)
        xs = (torch.arange(W, device=heat.device, dtype=torch.float32) + 0.5) / W
        ys = (torch.arange(H, device=heat.device, dtype=torch.float32) + 0.5) / H
        px = p.sum(2)
        py = p.sum(3)
        cx = (px * xs).sum(-1)
        cy = (py * ys).sum(-1)
        coords = torch.stack([cx, cy], -1)
        var_x = (px * (xs - cx.unsqueeze(-1)) ** 2).sum(-1)
        var_y = (py * (ys - cy.unsqueeze(-1)) ** 2).sum(-1)
        coords_std = (var_x + var_y).clamp_min(1e-10).sqrt()
        entropy = -(p_flat * p_flat.clamp_min(1e-12).log()).sum(-1) / math.log(max(2, H * W))
        peak_mass = p_flat.max(dim=-1).values
        return coords, coords_std, entropy, peak_mass

    def _extract_backbone_scales(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run EfficientNetV2-S stages; collect (c5, c3, c4) when multiscale head or stride-16 pooling is active."""
        need_scales = (
            (self.use_landmark and getattr(self, "heat_mode", "standard") == "multiscale")
            or (getattr(self, "pool_source", "c5") == "c4")
        )
        if not need_scales:
            return self.backbone(img), None, None
        x = img
        c3 = c4 = None
        idx3 = getattr(self, "_bb_idx3", 3)
        idx4 = getattr(self, "_bb_idx4", 5)
        for idx, block in enumerate(self.backbone):
            x = block(x)
            if idx == idx3:
                c3 = x
            elif idx == idx4:
                c4 = x
        return x, c3, c4

    def node_features(self, feat, return_aux: bool = False, c3=None, c4=None):
        B, D, _, _ = feat.shape
        lm_stats = None
        if self.use_landmark:
            if getattr(self, "heat_mode", "standard") == "multiscale" and c3 is not None and c4 is not None:
                heat = self.heat_head(c3, c4, feat)
            else:
                heat = self.heat_head(feat)
            if return_aux:
                coords, coords_std, coords_entropy, peak_mass = self.soft_argmax_with_stats(heat)
                lm_stats = (coords_std, coords_entropy, peak_mass)
            else:
                coords = self.soft_argmax(heat)
            c_roi = coords.detach() if self.detach_roi_coords else coords
        else:
            heat = None
            coords = self.grid_coords.unsqueeze(0).expand(B, -1, -1)
            c_roi = coords

        pool_feat = self.c4_proj(c4) if (getattr(self, "pool_source", "c5") == "c4" and c4 is not None) else feat
        _, _, Hf, Wf = pool_feat.shape
        if getattr(self, "pool_mode", "roi_align") == "soft_heatmap" and heat is not None:
            # Paper Sec. III-E: normalized predicted heatmaps act as soft spatial pooling masks.
            # When detach_soft_heatmap=True (default with detach_roi_coords=True), stop KL gradients
            # from leaking back into heat_head through the attention pooling weights.
            hm_src = heat.float().detach() if getattr(self, "detach_soft_heatmap", self.detach_roi_coords) else heat.float()
            hm_resized = F.interpolate(hm_src, size=(Hf, Wf), mode="bilinear", align_corners=False)
            w_flat = torch.softmax(hm_resized.flatten(2) * 10.0, dim=-1)      # B, K, Hf*Wf
            f_flat = pool_feat.float().flatten(2)                             # B, D, Hf*Wf
            nodes = torch.einsum("bkn,bdn->bkd", w_flat, f_flat) + self.coord_embed(c_roi)
            half = self.roi_frac * Wf
            cx, cy = c_roi[..., 0] * Wf, c_roi[..., 1] * Hf
        else:
            half = self.roi_frac * Wf
            cx, cy = c_roi[..., 0] * Wf, c_roi[..., 1] * Hf
            bidx = torch.arange(B, device=pool_feat.device, dtype=torch.float32).view(B, 1).expand(B, NUM_NODES)
            boxes = torch.stack([bidx, cx - half, cy - half, cx + half, cy + half], -1).reshape(-1, 5)
            r = roi_align(pool_feat.float(), boxes, output_size=2, spatial_scale=1.0, sampling_ratio=2, aligned=True)
            nodes = r.mean((2, 3)).view(B, NUM_NODES, D) + self.coord_embed(c_roi)

        aux_boxes = None
        if return_aux:
            aux_boxes = torch.stack([
                (cx - half) / Wf, (cy - half) / Hf,
                (cx + half) / Wf, (cy + half) / Hf
            ], -1)  # B, NUM_NODES, 4
        return nodes, heat, coords, aux_boxes, lm_stats

    def forward(self, img, male, chron=None, chron_mask=None, return_aux: bool = False):
        feat, c3, c4 = self._extract_backbone_scales(img)
        nodes, heat, coords, aux_boxes, lm_stats = self.node_features(feat, return_aux=return_aux, c3=c3, c4=c4)
        if chron is None or not self.use_chron:
            chron_n, cm = torch.zeros_like(male), torch.zeros_like(male)
        else:
            chron_n, cm = chron / 120.0 * chron_mask, chron_mask
        meta = self.meta_mlp(torch.stack([male, chron_n, cm], -1))                   # B,128
        film_gamma, film_beta = None, None
        pre_film_norm, post_film_norm = None, None
        if self.use_film:
            if return_aux:
                pre_film_norm = nodes.norm(dim=-1)
            cond = meta.unsqueeze(1) + self.node_emb.unsqueeze(0)
            g, b = self.film(cond).chunk(2, -1)
            nodes = (1 + g) * nodes + b
            if return_aux:
                film_gamma, film_beta = g, b
                post_film_norm = nodes.norm(dim=-1)
        else:                                                                         # ablation: concatenation
            if return_aux:
                pre_film_norm = nodes.norm(dim=-1)
            nodes = self.concat_proj(torch.cat([nodes, meta.unsqueeze(1).expand(-1, nodes.shape[1], -1)], -1))
            if return_aux:
                post_film_norm = nodes.norm(dim=-1)
        gat_attns = []
        if self.use_gat:
            adj_bias = None
            if getattr(self, "learnable_adj_alpha", 0.0) > 0.0 and hasattr(self, "adj_res"):
                # Fixed anatomical adjacency prior + bounded learned residual edge bias
                base_mask = (self.adj == 0).float() * (-10.0)
                adj_bias = base_mask + self.learnable_adj_alpha * torch.tanh(self.adj_res)
            x, a1 = self.gat1(nodes.float(), self.adj, adj_bias=adj_bias)
            x, a2 = self.gat2(x, self.adj, adj_bias=adj_bias)
            if return_aux:
                gat_attns = [a1, a2]
            w = torch.softmax(self.readout(x), 1)
            z = (w * x).sum(1)
        else:
            z = nodes.float().mean(1)
            w = torch.full((nodes.shape[0], nodes.shape[1], 1), 1.0 / nodes.shape[1], device=nodes.device)
        parts_z = [z]
        if getattr(self, "use_global_branch", False):
            g_vec = self.global_proj(self.global_pool(feat.float()))
            parts_z.append(g_vec)
        if getattr(self, "late_sex_embed", False):
            parts_z.append(self.late_sex_proj(male.float().unsqueeze(-1)))
        z_fused = torch.cat(parts_z, dim=-1) if len(parts_z) > 1 else z
        out = self.head(z_fused)
        res = {"heat": heat, "coords": coords, "node_weights": w.squeeze(-1)}
        if return_aux:
            res["roi_boxes"] = aux_boxes
            res["gat_attention"] = gat_attns
            res["film_gamma"] = film_gamma
            res["film_beta"] = film_beta
            res["pre_film_norm"] = pre_film_norm
            res["post_film_norm"] = post_film_norm
            res["heat_mode"] = getattr(self, "heat_mode", "standard")
            if lm_stats is not None:
                res["coords_std"] = lm_stats[0]
                res["coords_entropy"] = lm_stats[1]
                res["peak_mass"] = lm_stats[2]
        if self.ordinal:
            p = torch.softmax(out.float(), -1)
            mean = (p * self.bins).sum(-1)
            var = (p * (self.bins - mean.unsqueeze(-1)) ** 2).sum(-1)
            if getattr(self, "use_sex_residual_head", False) and hasattr(self, "sex_res_head"):
                delta = self.sex_res_head(torch.cat([z_fused.float(), male.float().unsqueeze(-1)], dim=-1)).squeeze(-1)
                mean = (mean + delta).clamp(1.0, float(self.bins[-1].item()))
                res["sex_residual_months"] = delta
            res.update(logits=out, probs=p, pred=mean, std=var.clamp_min(1e-8).sqrt())
        else:
            pred_lin = 120.0 + 50.0 * out.squeeze(-1)
            if getattr(self, "use_sex_residual_head", False) and hasattr(self, "sex_res_head"):
                delta = self.sex_res_head(torch.cat([z_fused.float(), male.float().unsqueeze(-1)], dim=-1)).squeeze(-1)
                pred_lin = (pred_lin + delta).clamp(1.0, 228.0)
                res["sex_residual_months"] = delta
            res.update(pred=pred_lin, std=torch.zeros_like(male))
        return res


def build_model(name: str, **kw) -> nn.Module:
    from .baselines import (
        ResNet18Reg,
        ResNet50Reg,
        EffNetConcat,
        EffNetXAttn,
        AttnGuidedCNN,
        TwoStageTransformer,
    )
    if name == "osga":
        return OSGANet(**kw)
    table = {
        "resnet18": ResNet18Reg,
        "resnet50": ResNet50Reg,
        "effnet_concat": EffNetConcat,
        "effnet_xattn": EffNetXAttn,
        "attn_cnn": AttnGuidedCNN,
        "transformer": TwoStageTransformer,
    }
    if name not in table:
        raise ValueError(f"unknown model {name}; choose osga|{'|'.join(table)}")
    return table[name](pretrained=kw.get("pretrained", True))
