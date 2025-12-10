import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

# ----------------------------
# Basic conv block
# ----------------------------
class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

# ----------------------------
# CBAM (channel + spatial)
# ----------------------------
class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channels = channels
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid_channel = nn.Sigmoid()
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x):
        # Channel attention
        avg = self.mlp(self.avg_pool(x))
        maxi = self.mlp(self.max_pool(x))
        ch_attn = self.sigmoid_channel(avg + maxi)
        x = x * ch_attn
        # Spatial attention
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        sp = torch.cat([avg_map, max_map], dim=1)
        sp_attn = self.sigmoid_spatial(self.conv_spatial(sp))
        x = x * sp_attn
        return x

# ----------------------------
# FBAM (simple version adapted to your flow)
# Accepts transformer feature map and refines it (channel + spatial attention + conv)
# ----------------------------
class FBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channels = channels
        # channel attention
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        # spatial attention
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.spatial_sigmoid = nn.Sigmoid()
        # final refinement conv
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, t_feat):
        # t_feat: [B, C, H, W]
        ca = self.fc(t_feat)  # [B,C,1,1]
        t1 = t_feat * ca
        avg_map = torch.mean(t1, dim=1, keepdim=True)
        max_map, _ = torch.max(t1, dim=1, keepdim=True)
        sp = torch.cat([avg_map, max_map], dim=1)
        sp_attn = self.spatial_sigmoid(self.spatial_conv(sp))
        t2 = t1 * sp_attn
        out = self.fuse(t2)
        return out

# ----------------------------
# Patch embedding (conv-based)
# ----------------------------
class PatchEmbed(nn.Module):
    def __init__(self, in_ch=3, embed_dim=256, patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        # returns tokens and (Hgrid,Wgrid)
        x = self.proj(x)  # [B, embed_dim, H/ps, W/ps]
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1,2)  # [B, N, embed_dim]
        return tokens, (H, W)

# ----------------------------
# Lightweight Transformer encoder (using nn.TransformerEncoder)
# ----------------------------
class SimpleTransformer(nn.Module):
    def __init__(self, embed_dim=256, depth=4, nhead=8, dim_feedforward=512, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=nhead,
                                                   dim_feedforward=dim_feedforward,
                                                   dropout=dropout, activation='gelu',
                                                   batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens):
        # tokens: [B, N, D]
        x = self.encoder(tokens)
        x = self.norm(x)
        return x

# ----------------------------
# AFF (Adaptive Feature Fusion) - accepts concatenated features and produces fused output
# Input channels = 2 * channels
# ----------------------------
class AFF(nn.Module):
    def __init__(self, in_ch_concat, out_ch, reduction=16):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch_concat, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, out_ch // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // reduction, out_ch, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, concat_feat):
        f = self.conv1(concat_feat)  # [B, out_ch, H, W]
        g = self.gate(f)             # [B, out_ch, 1, 1]
        out = f * g + f * (1 - g)    # simple adaptive combination
        return out

# ----------------------------
# Attention Gate (UNet-like)
# ----------------------------
class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, g):
        # x: features to be filtered [B, F_l, H, W]
        # g: gating signal [B, F_g, H, W] (must be broadcastable spatially)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        coef = self.psi(psi)
        return x * coef

# ----------------------------
# Upsample + conv block used after AG
# ----------------------------
class UpsampleConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch)
        self.conv2 = ConvBNReLU(out_ch, out_ch)
    def forward(self, x, target_size):
        # x: [B, C, h, w], upsample to target_size (H, W)
        up = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        up = self.conv1(up)
        up = self.conv2(up)
        return up

# ----------------------------
# Full model implementing your clarified architecture
# ----------------------------
class Modified_CAFCTNet(nn.Module):
    def __init__(self,
                 num_classes=1,
                 resnet_pretrained=False,
                 embed_dim=256,
                 vit_depth=4,
                 vit_nhead=8,
                 patch_size=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        # Two independent ResNet50 backbones for pipeline1 & pipeline2
        backbone1 = resnet50(pretrained=resnet_pretrained)
        backbone2 = resnet50(pretrained=resnet_pretrained)

        # keep stem + layers up to layer3 (stride 16)
        self.stem1 = nn.Sequential(backbone1.conv1, backbone1.bn1, backbone1.relu, backbone1.maxpool)
        self.layer1_1 = backbone1.layer1
        self.layer2_1 = backbone1.layer2
        self.layer3_1 = backbone1.layer3  # output channels 1024

        self.stem2 = nn.Sequential(backbone2.conv1, backbone2.bn1, backbone2.relu, backbone2.maxpool)
        self.layer1_2 = backbone2.layer1
        self.layer2_2 = backbone2.layer2
        self.layer3_2 = backbone2.layer3  # output channels 1024

        # Reduce channels from resnet layer3 (1024) to embed_dim
        self.reduce1 = nn.Conv2d(1024, embed_dim, kernel_size=1, bias=False)
        self.reduce2 = nn.Conv2d(1024, embed_dim, kernel_size=1, bias=False)

        # CBAM on pipeline2
        self.cbam2 = CBAM(embed_dim)

        # Transformer pipelines (two independent transformers)
        self.patch_embed = PatchEmbed(in_ch=3, embed_dim=embed_dim, patch_size=patch_size)
        self.transformer3 = SimpleTransformer(embed_dim=embed_dim, depth=vit_depth, nhead=vit_nhead)
        self.transformer4 = SimpleTransformer(embed_dim=embed_dim, depth=max(1, vit_depth//2), nhead=vit_nhead)

        # FBAM takes transformer3 feature (refinement)
        self.fbam3 = FBAM(embed_dim)

        # AFF: takes concatenated [feat_cbam2, feat_fbam3] -> produce Xf (embed_dim)
        self.aff = AFF(in_ch_concat=embed_dim*2, out_ch=embed_dim, reduction=16)

        # Attention gates: using Xf as gating for pipeline1 and pipeline4 branches
        # AGs expect F_g (gating channels) = embed_dim, F_l (target channels) = embed_dim
        self.ag1 = AttentionGate(F_g=embed_dim, F_l=embed_dim, F_int=embed_dim//2)
        self.ag2 = AttentionGate(F_g=embed_dim, F_l=embed_dim, F_int=embed_dim//2)

        # Upsample conv blocks to bring to original input resolution
        # We'll upsample to the input H,W later dynamically
        self.upsample_block1 = UpsampleConvBlock(in_ch=embed_dim, out_ch=embed_dim//2)
        self.upsample_block2 = UpsampleConvBlock(in_ch=embed_dim, out_ch=embed_dim//2)

        # Final conv after concatenation of Xu1 and Xu2
        self.final_conv = nn.Sequential(
            ConvBNReLU((embed_dim//2)*2, embed_dim//2),
            nn.Conv2d(embed_dim//2, num_classes, kernel_size=1)
        )

    def forward(self, x):
        """
        x: [B, 3, H, W]
        returns logits [B, num_classes, H, W]
        """
        B, C, H, W = x.shape
        # ---------- Pipeline 1 (ResNet50) ----------
        s1 = self.stem1(x)            # [B,64,H/4,W/4]
        l1_1 = self.layer1_1(s1)      # [B,256,H/4,W/4]
        l2_1 = self.layer2_1(l1_1)    # [B,512,H/8,W/8]
        l3_1 = self.layer3_1(l2_1)    # [B,1024,H/16,W/16]
        feat1 = self.reduce1(l3_1)    # [B,embed_dim,H/16,W/16]

        # ---------- Pipeline 2 (ResNet50 -> CBAM) ----------
        s2 = self.stem2(x)
        l1_2 = self.layer1_2(s2)
        l2_2 = self.layer2_2(l1_2)
        l3_2 = self.layer3_2(l2_2)    # [B,1024,H/16,W/16]
        feat2 = self.reduce2(l3_2)    # [B,embed_dim,H/16,W/16]
        feat2_cbam = self.cbam2(feat2)

        # ---------- Pipeline 3 (Transformer -> FBAM) ----------
        tokens, (ht, wt) = self.patch_embed(x)  # tokens: [B, N, embed_dim] with N = (H/ps)*(W/ps)
        t3 = self.transformer3(tokens)          # [B, N, embed_dim]
        t3_feat = t3.transpose(1,2).contiguous().view(B, -1, ht, wt)  # [B,embed_dim,ht,wt]
        # ensure same spatial as CNN feats (H/16, W/16) -> patch_size chosen accordingly
        if t3_feat.shape[2:] != feat2_cbam.shape[2:]:
            t3_feat = F.interpolate(t3_feat, size=feat2_cbam.shape[2:], mode='bilinear', align_corners=False)
        feat3_fbam = self.fbam3(t3_feat)  # [B,embed_dim,H/16,W/16]

        # ---------- Concatenate feat2_cbam and feat3_fbam -> AFF -> Xf ----------
        concat_23 = torch.cat([feat2_cbam, feat3_fbam], dim=1)  # [B, 2*embed_dim, H/16, W/16]
        Xf = self.aff(concat_23)  # [B, embed_dim, H/16, W/16]

        # ---------- Pipeline 4 (Transformer) ----------
        t4 = self.transformer4(tokens)  # can reuse same tokens but different transformer
        t4_feat = t4.transpose(1,2).contiguous().view(B, -1, ht, wt)
        if t4_feat.shape[2:] != Xf.shape[2:]:
            t4_feat = F.interpolate(t4_feat, size=Xf.shape[2:], mode='bilinear', align_corners=False)
        feat4 = t4_feat  # [B, embed_dim, H/16, W/16]

        # ---------- AG + upsample for branch 1: feat1 & Xf -> Xu1 ----------
        ag1_out = self.ag1(feat1, Xf)  # filter feat1 by gating Xf -> [B,embed_dim,H/16,W/16]
        Xu1 = self.upsample_block1(ag1_out, target_size=(H, W))  # [B, embed_dim//2, H, W]

        # ---------- AG + upsample for branch 4: feat4 & Xf -> Xu2 ----------
        ag2_out = self.ag2(feat4, Xf)  # [B,embed_dim,H/16,W/16]
        Xu2 = self.upsample_block2(ag2_out, target_size=(H, W))  # [B, embed_dim//2, H, W]

        # ---------- concat Xu1 & Xu2 -> final conv ----------
        concat_final = torch.cat([Xu1, Xu2], dim=1)  # [B, (embed_dim//2)*2, H, W]
        logits = self.final_conv(concat_final)       # [B, num_classes, H, W]
        return logits

# ----------------------------
# Example usage / quick test
# ----------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Modified_CAFCTNet(num_classes=1, resnet_pretrained=False, embed_dim=256, vit_depth=4, vit_nhead=8, patch_size=16)
    model = model.to(device)
    x = torch.randn(2, 3, 448, 448).to(device)
    with torch.no_grad():
        out = model(x)
    print("Input:", x.shape)
    print("Output:", out.shape)  # expected [B, num_classes, H, W]
