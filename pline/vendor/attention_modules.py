"""
YOLO11seg 模块注入 — CoordAtt (P3) + SpatialAttention (Proto) + Focal Loss

用法:
    from attention_modules import apply_attention, apply_focal_loss
    from ultralytics import YOLO
    model = YOLO('yolo11s-seg.pt')
    apply_focal_loss(model, gamma=2.0)
    apply_attention(model, ca=True, sa=True)
    model.train(...)

不修改 YAML / 层索引, 通过 patch forward 方法实现, 避免 Concat 引用断裂。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ════════════════════════════════════════════════════════════════
#  模块定义
# ════════════════════════════════════════════════════════════════

class CoordAtt(nn.Module):
    """Coordinate Attention (CVPR 2021), gamma-gated for exact identity at init.

    gamma 初始为 0 → forward 返回 identity 逐比特相等, 与 baseline 的
    epoch-0 指标完全一致。训练中 gamma 偏离 0 后 attention 开始生效。
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(8, channels // reduction)

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.SiLU()

        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        n, c, h, w = x.shape

        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        att = self.conv_h(x_h).sigmoid() * self.conv_w(x_w).sigmoid()
        return identity + self.gamma * (identity * att)


class SpatialAttention(nn.Module):
    """空间注意力 (CBAM 的 SA 部分) — 7×7 卷积核。

    沿通道维度取 avg+max 得到 2 通道 → 7×7 卷积 → sigmoid → 乘回原特征。
    bias=True + weight=0 + bias=4 → sigmoid(4)≈0.982, 初始接近恒等。
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 4.0)  # sigmoid(4) ≈ 0.982
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        max_val, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg, max_val], dim=1)
        return x * self.sigmoid(self.conv(y))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力 — 最轻量级通道重标定。

    GAP → FC(mid) → SiLU → FC(channels) → Sigmoid → channel-wise scale.
    对 YOLO11s Neck P3=128ch: reduction=16 使 mid=8ch, 参数量 ~2K。
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.SiLU(),
            nn.Linear(mid, channels, bias=True),
            nn.Sigmoid(),
        )
        # identity init: weight=0, bias=4 → sigmoid(4)≈0.982 → x·0.982
        nn.init.zeros_(self.fc[4].weight)
        nn.init.constant_(self.fc[4].bias, 4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).view(x.shape[0], -1, 1, 1)
        return x * w


# ════════════════════════════════════════════════════════════════
#  注入逻辑 (PyTorch hook 机制 — 不依赖 Python 方法解析顺序)
# ════════════════════════════════════════════════════════════════

def _ca_pre_hook(module, args):
    """forward_pre_hook: 在 Segment.__call__ 入口拦截, 对 x[0]=P3 施加 CoordAtt。"""
    if module._ca is None:
        return  # 防御: 模块已被外部清空但 hook 尚未注销
    x = args[0]
    if isinstance(x, (list, tuple)):
        x = list(x)
        x[0] = module._ca(x[0])
        return (x,)
    # single-tensor input (某些 ultralytics 版本 / trace 模式)
    return (module._ca(x),)


def _sa_hook(module, _input, output):
    """forward_hook: 拦截 Proto.cv1 的输出, 施加 SpatialAttention 后替换。"""
    if module._sa is None:
        return output  # 防御: 模块已被外部清空但 hook 尚未注销
    return module._sa(output)


def _se_hook(module, _input, output):
    """forward_hook: 拦截 Neck C3k2 P3 输出, 施加 SE 通道注意力后替换。"""
    if module._se is None:
        return output  # 防御: 模块已被外部清空但 hook 尚未注销
    return module._se(output)


def _unwrap(model, max_depth=5):
    """递进解包: YOLO → DetectionModel → nn.Sequential, 返回内部层列表。"""
    m = model
    for _ in range(max_depth):
        if not hasattr(m, 'model') or isinstance(m, nn.Sequential):
            break
        m = m.model
    return m


def _find_neck_p3_c3k2(inner, seg_head):
    """Find Neck P3 C3k2 by matching output channels to Segment's first input."""
    from ultralytics.nn.modules.block import C3k2

    # P3 channels from Segment head
    if hasattr(seg_head, 'ch') and len(seg_head.ch) > 0:
        p3_channels = seg_head.ch[0]
    else:
        p3_channels = seg_head.proto.cv1.conv.in_channels

    candidates = []
    for idx, m in enumerate(inner):
        if isinstance(m, C3k2):
            out_ch = m.cv3.conv.out_channels if hasattr(m, 'cv3') else None
            if out_ch is not None and out_ch == p3_channels:
                candidates.append((idx, m))

    if candidates:
        return candidates[-1][1], p3_channels  # last = neck (closest to head)

    # Fallback: try index 16 (works for most YOLO11 variants)
    m = inner[16]
    if isinstance(m, C3k2):
        return m, p3_channels

    c3k2_info = [(i, type(m).__name__) for i, m in enumerate(inner) if isinstance(m, C3k2)]
    raise RuntimeError(
        f"Cannot find Neck P3 C3k2. Found C3k2 modules: {c3k2_info}")


def apply_attention(model, ca: bool = True, sa: bool = True, se: bool = False,
                    ca_reduction: int = 16, sa_kernel: int = 7,
                    se_reduction: int = 16):
    """向已加载的 YOLO11seg 模型注入注意力模块。

    使用 PyTorch 内置 register_forward_pre_hook / register_forward_hook,
    不替换 forward 方法, 保证 __call__ 钩子链始终触发, 不会被 AMP/编译等绕过。

    p3_channels 从 Segment head 自动探测, 兼容 s/m/l/x 全系列。

    Args:
        model: YOLO() 实例 或 raw DetectionModel/SegmentationModel
        ca: 是否在 Seg Head P3 入口插入 CoordAtt
        sa: 是否在 Proto 分支插入 SpatialAttention
        se: 是否在 Neck C3k2 P3 输出插入 SE Block
        ca_reduction: CoordAtt 瓶颈压缩比
        sa_kernel: SpatialAttention 卷积核尺寸
        se_reduction: SE Block 瓶颈压缩比
    """
    inner = _unwrap(model)
    from ultralytics.nn.modules.head import Segment
    # 按类型找 Segment head (模型中仅一个), 不依赖硬编码索引
    seg_head = None
    for m in inner:
        if isinstance(m, Segment):
            seg_head = m
            break
    assert seg_head is not None, \
        "Segment head not found in model layers. Wrong ultralytics version?"
    neck_p3, p3_channels = _find_neck_p3_c3k2(inner, seg_head)
    proto = seg_head.proto                       # Proto

    p = next(seg_head.parameters(), None)
    device = p.device if p is not None else torch.device("cpu")
    dtype = p.dtype if p is not None else torch.float32

    if ca:
        # 防御: 先清理旧 hook, 防止重复注入时 hook 堆叠
        if hasattr(seg_head, '_ca_handle') and seg_head._ca_handle is not None:
            seg_head._ca_handle.remove()
        ca_module = CoordAtt(p3_channels, ca_reduction).to(
            device=device, dtype=dtype)
        seg_head.add_module("_ca", ca_module)
        seg_head._ca_handle = seg_head.register_forward_pre_hook(_ca_pre_hook)
        print(f"[CA] CoordAtt injected via forward_pre_hook on Segment "
              f"({p3_channels}ch, r={ca_reduction})")
    else:
        if '_ca' in seg_head._modules:
            delattr(seg_head, '_ca')
        seg_head._ca_handle = None

    if sa:
        if hasattr(proto, '_sa_handle') and proto._sa_handle is not None:
            proto._sa_handle.remove()
        sa_module = SpatialAttention(sa_kernel).to(device=device, dtype=dtype)
        proto.add_module("_sa", sa_module)
        # SA 挂在 Proto.cv1 上, hook 里通过 module._sa 访问 (plain ref)
        object.__setattr__(proto.cv1, '_sa', sa_module)
        proto._sa_handle = proto.cv1.register_forward_hook(_sa_hook)
        print(f"[SA] SpatialAttention injected via forward_hook on Proto.cv1 "
              f"(kernel={sa_kernel}×{sa_kernel})")
    else:
        if '_sa' in proto._modules:
            delattr(proto, '_sa')
        proto._sa_handle = None

    # SE Block: 注入到 Neck C3k2 P3 输出 (动态查找)
    if se:
        if hasattr(neck_p3, '_se_handle') and neck_p3._se_handle is not None:
            neck_p3._se_handle.remove()
        se_module = SEBlock(p3_channels, se_reduction).to(
            device=device, dtype=dtype)
        neck_p3.add_module("_se", se_module)
        neck_p3._se_handle = neck_p3.register_forward_hook(_se_hook)
        print(f"[SE] SEBlock injected via forward_hook on Neck C3k2 P3 "
              f"({p3_channels}ch, r={se_reduction})")
    else:
        if '_se' in neck_p3._modules:
            delattr(neck_p3, '_se')
        neck_p3._se_handle = None


def remove_attention(model):
    """移除注意力 hook 并清理模块引用。"""
    inner = _unwrap(model)
    from ultralytics.nn.modules.head import Segment
    seg_head = None
    for m in inner:
        if isinstance(m, Segment):
            seg_head = m
            break
    assert seg_head is not None, "Segment head not found in model layers"
    proto = seg_head.proto
    neck_p3, _ = _find_neck_p3_c3k2(inner, seg_head)

    if hasattr(seg_head, '_ca_handle') and seg_head._ca_handle is not None:
        seg_head._ca_handle.remove()
        seg_head._ca_handle = None
    if '_ca' in seg_head._modules:
        delattr(seg_head, '_ca')

    if hasattr(proto, '_sa_handle') and proto._sa_handle is not None:
        proto._sa_handle.remove()
        proto._sa_handle = None
    if '_sa' in proto._modules:
        delattr(proto, '_sa')
    if hasattr(proto.cv1, '_sa'):
        proto.cv1._sa = None

    if hasattr(neck_p3, '_se_handle') and neck_p3._se_handle is not None:
        neck_p3._se_handle.remove()
        neck_p3._se_handle = None
    if '_se' in neck_p3._modules:
        delattr(neck_p3, '_se')

    print("[*] Attention hooks removed.")


# ════════════════════════════════════════════════════════════════
#  Focal Loss 注入
# ════════════════════════════════════════════════════════════════

class _FocalBCEWithLogitsLoss(nn.Module):
    """Focal Loss 包装 BCEWithLogitsLoss (reduction='none', element-wise)。

    气孔检测中替换标准 BCE 分类 loss:
      FL(p_t) = -(1-p_t)^γ · log(p_t)

    γ=0 退化为标准 BCE; γ=2 使模型聚焦于低置信度难例 (淡印迹气孔)。
    """

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        if self.gamma <= 0:
            return bce
        prob = pred.sigmoid()
        p_t = target * prob + (1 - target) * (1 - prob)   # p if y=1 else (1-p)
        return bce * (1 - p_t) ** self.gamma


_original_loss_init = None
_fl_gamma_value = 0.0


def apply_focal_loss(gamma: float = 2.0):
    """向 ultralytics 分类 loss 注入 Focal Loss (全局 patch)。

    在 model.train() 之前调用, 替换 v8DetectionLoss 的 self.bce。

    Args:
        gamma: Focal Loss 聚焦强度 (0=标准BCE, 推荐 2.0)
    """
    global _original_loss_init, _fl_gamma_value
    _fl_gamma_value = gamma

    from ultralytics.utils.loss import v8DetectionLoss

    # 每次调用前恢复到干净状态，确保同进程多轮训练不残留上一次的 patch
    if _original_loss_init is not None:
        v8DetectionLoss.__init__ = _original_loss_init
    _original_loss_init = v8DetectionLoss.__init__

    def _patched_loss_init(self, *args, **kwargs):
        _original_loss_init(self, *args, **kwargs)
        if _fl_gamma_value > 0:
            self.bce = _FocalBCEWithLogitsLoss(gamma=_fl_gamma_value)

    v8DetectionLoss.__init__ = _patched_loss_init
    print(f"[Focal]  Focal Loss injected (gamma={gamma})")


def restore_focal_loss():
    """恢复原始 BCE 分类 loss。"""
    global _original_loss_init, _fl_gamma_value
    _fl_gamma_value = 0.0
    if _original_loss_init is not None:
        from ultralytics.utils.loss import v8DetectionLoss
        v8DetectionLoss.__init__ = _original_loss_init
        _original_loss_init = None
        print("[Focal]  Focal Loss removed, BCE restored.")


# ════════════════════════════════════════════════════════════════
#  Dice Loss 注入 (分割头 single_mask_loss)
# ════════════════════════════════════════════════════════════════

_dice_weight_value = 0.0
_original_single_mask_loss = None


def apply_dice_loss(weight: float = 0.5):
    """向分割头 mask loss 注入 Dice Loss, 与 BCE 加权组合。

    BCE + Dice 直接优化区域重叠 (Dice ≈ F1 ≈ IoU), 缓解气孔前景占比
    仅 0.5% 时 BCE 被背景梯度淹没的问题。

    Args:
        weight: Dice 权重 (0=纯BCE, 0.5=1:1, 0.7=0.3:0.7 偏Dice)
    """
    global _dice_weight_value, _original_single_mask_loss
    _dice_weight_value = weight

    from ultralytics.utils.loss import v8SegmentationLoss, crop_mask as _cm

    # 每次调用前恢复到干净状态，确保同进程多轮训练不残留上一次的 patch
    if _original_single_mask_loss is not None:
        v8SegmentationLoss.single_mask_loss = _original_single_mask_loss
    _original_single_mask_loss = v8SegmentationLoss.single_mask_loss

    @staticmethod
    def _patched_single_mask_loss(gt_mask, pred, proto, xyxy, area):
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)

        # BCE (原始逻辑)
        bce = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        bce_loss = (_cm(bce, xyxy).mean(dim=(1, 2)) / area).sum()

        if _dice_weight_value <= 0:
            return bce_loss

        # Dice Loss (bbox 内计算, 与 BCE 的空间约束一致)。
        # 用 .mean() 而非 .sum() 使 per-image 量级 (~0.5) 与 BCE (~1.4) 可比较，
        # 确保 weight=0.5 时两者实际贡献接近 1:1。
        # (之前的 .sum() 使 Dice ~215 vs BCE ~1.4, 权重比 ~99:1;
        #  /area 也不行, 因为 1-dice≈0.5 天生比 mean(bce)≈0.0006 大 ~1000 倍)
        pred_sigmoid = pred_mask.sigmoid()
        pred_crop = _cm(pred_sigmoid, xyxy)
        gt_crop = _cm(gt_mask, xyxy)

        inter = (pred_crop * gt_crop).sum(dim=(1, 2))
        union = pred_crop.sum(dim=(1, 2)) + gt_crop.sum(dim=(1, 2))
        dice = (2.0 * inter + 1.0) / (union + 1.0)  # smooth=1
        dice_loss = (1.0 - dice).mean()

        return (1.0 - _dice_weight_value) * bce_loss + _dice_weight_value * dice_loss

    v8SegmentationLoss.single_mask_loss = _patched_single_mask_loss
    print(f"[Dice] Dice Loss injected (weight={weight}, BCE:Dice = {1-weight:.1f}:{weight:.1f})")


def restore_dice_loss():
    """恢复原始 BCE-only mask loss。"""
    global _dice_weight_value, _original_single_mask_loss
    _dice_weight_value = 0.0
    if _original_single_mask_loss is not None:
        from ultralytics.utils.loss import v8SegmentationLoss
        v8SegmentationLoss.single_mask_loss = _original_single_mask_loss
        _original_single_mask_loss = None
        print("[Dice] Dice Loss removed.")


# ════════════════════════════════════════════════════════════════
#  High-Resolution Proto 注入 (stride=8 → stride=4 → stride=2)
# ════════════════════════════════════════════════════════════════

class ProtoHighRes(nn.Module):
    """高分辨率 Proto 分支 — 比默认多一次上采样 (stride=8 → 4 → 2)。

    默认 Proto: P3(c1 ch, 100×100@800) → upsample×2 → 200×200 → 32 masks
    HighRes:    P3(c1 ch, 100×100@800) → upsample×2 → upsample×2 → 400×400 → 32 masks

    c1 从原 proto 自动探测 (yolo11s=128, yolo11m=256), c_mid 为 bottleneck 通道数。
    """

    def __init__(self, c1: int, c_proto: int = 32, c_mid: int = 128):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv as UltConv
        self.c1 = c1
        self.cv1 = UltConv(c1, c1, 3)
        self.upsample1 = nn.ConvTranspose2d(c1, c1, 2, 2)
        self.cv2 = UltConv(c1, c1, 3)
        self.upsample2 = nn.ConvTranspose2d(c1, c_mid, 2, 2)
        self.bn2 = nn.BatchNorm2d(c_mid)
        self.cv3 = UltConv(c_mid, c_proto, 1)

    def forward(self, x):
        x = self.cv1(x)
        x = self.upsample1(x)
        x = self.cv2(x)
        x = self.upsample2(x)
        x = self.bn2(x)
        return self.cv3(x)


_original_seg_process_batch = None
_original_seg_postprocess = None
_original_seg_prepare_batch = None


def _copy_weight(new_mod, old_mod):
    """Copy weight/bias, slicing dims to min(new, old) — works for Conv2d & ConvTranspose2d."""
    slices = tuple(slice(0, min(n, o)) for n, o in zip(new_mod.weight.shape, old_mod.weight.shape))
    new_mod.weight.data.copy_(old_mod.weight[slices])
    if hasattr(new_mod, 'bias') and new_mod.bias is not None and old_mod.bias is not None:
        n_b = new_mod.bias.shape[0]
        new_mod.bias.data.copy_(old_mod.bias[:n_b])


def _copy_bn(new_bn, old_bn):
    """Copy BatchNorm stats, slicing channels to match new shape."""
    n_ch = new_bn.weight.shape[0]
    new_bn.weight.data.copy_(old_bn.weight[:n_ch])
    new_bn.bias.data.copy_(old_bn.bias[:n_ch])
    new_bn.running_mean.data.copy_(old_bn.running_mean[:n_ch])
    new_bn.running_var.data.copy_(old_bn.running_var[:n_ch])


def _transfer_proto_weights(new_proto, old_proto):
    """用预训练 Proto 权重初始化 ProtoHighRes — 自适应通道数。

    old: cv1(c1→c_) → up(c_→c_) → cv2(c_→c_) → cv3(c_→32)  [stride=4]
    new: cv1(c1→c1) → up1(c1→c1) → cv2(c1→c1) → up2(c1→c_mid) → cv3(c_mid→32)  [stride=2]

    各层按 shape 自动截断迁移; up2 是新层 (无旧对应), 低幅值初始化;
    cv3 BN 重置 (输入分布改变).
    """
    _copy_weight(new_proto.cv1.conv, old_proto.cv1.conv)
    _copy_bn(new_proto.cv1.bn, old_proto.cv1.bn)

    _copy_weight(new_proto.upsample1, old_proto.upsample)

    _copy_weight(new_proto.cv2.conv, old_proto.cv2.conv)
    _copy_bn(new_proto.cv2.bn, old_proto.cv2.bn)

    # up2: NEW layer, no old counterpart — low-magnitude init
    nn.init.normal_(new_proto.upsample2.weight, mean=0.0, std=0.02)
    nn.init.constant_(new_proto.upsample2.bias, 0.001)

    _copy_weight(new_proto.cv3.conv, old_proto.cv3.conv)
    # cv3 BN reset: input channel distribution changed
    nn.init.constant_(new_proto.cv3.bn.weight, 1.0)
    nn.init.constant_(new_proto.cv3.bn.bias, 0.0)
    nn.init.constant_(new_proto.cv3.bn.running_mean, 0.0)
    nn.init.constant_(new_proto.cv3.bn.running_var, 1.0)

    c1 = new_proto.c1
    print(f"[HighResProto] Weights transferred from pretrained Proto "
          f"(c1={c1}, cv1→cv1, up→up1, cv2→cv2, cv3→cv3; up2 fresh init)")


def apply_highres_proto(model):
    """替换 Segment head 的 proto 分支为高分辨率版本，并修补验证器。

    在 model.train() 前调用, 或通过 monkey-patch get_model 在模型重建后注入。
    """
    global _original_seg_process_batch, _original_seg_postprocess, _original_seg_prepare_batch

    # 1. Replace proto
    inner = _unwrap(model)
    from ultralytics.nn.modules.head import Segment
    # 按类型找 Segment head (模型中仅一个)
    seg_head = None
    for m in inner:
        if isinstance(m, Segment):
            seg_head = m
            break
    assert seg_head is not None, \
        "Segment head not found in model layers. Wrong ultralytics version?"
    _find_neck_p3_c3k2(inner, seg_head)  # validate model structure
    old_proto = seg_head.proto
    c1 = old_proto.cv1.conv.in_channels  # auto-detect: yolo11s=128, yolo11m=256

    # 仅当 proto 尚未替换时才执行 (幂等性)
    if not isinstance(old_proto, ProtoHighRes):
        p = next(old_proto.parameters(), None)
        device = p.device if p is not None else torch.device("cpu")
        dtype = p.dtype if p is not None else torch.float32

        new_proto = ProtoHighRes(c1=c1).to(device=device, dtype=dtype)
        old_params = sum(p.numel() for p in old_proto.parameters())
        new_params = sum(p.numel() for p in new_proto.parameters())
        _transfer_proto_weights(new_proto, old_proto)

        # Re-register SA hook if previously injected on old proto
        if '_sa' in old_proto._modules or hasattr(old_proto, '_sa'):
            sa_module = old_proto._sa
            if sa_module is not None:
                if hasattr(old_proto, '_sa_handle') and old_proto._sa_handle is not None:
                    old_proto._sa_handle.remove()
                new_proto.add_module("_sa", sa_module)
                object.__setattr__(new_proto.cv1, '_sa', sa_module)
                new_proto._sa_handle = new_proto.cv1.register_forward_hook(_sa_hook)
                print("[HighResProto] SA hook re-registered on new proto.cv1")

        seg_head.proto = new_proto
        del old_proto
        print(f"[HighResProto] Proto replaced: stride=8→4→2 (400×400 @ 800), "
              f"params {old_params:,} → {new_params:,} (Δ={new_params - old_params:+,})")

    # 2. Patch validator: high-res proto 输出 stride=2 (非默认 stride=4),
    #    导致 postprocess 中 imgsz=4*proto_size 计算错误 (800→1600),
    #    process_mask 会错误缩放 bbox 坐标, 使 pred masks 与 GT 完全不重叠。
    #    修复: imgsz=2*proto_size, 并保留 _process_batch 的 resolution 对齐。
    #    通过检查 _original_seg_postprocess 是否为 None 实现幂等 patch。
    from ultralytics.models.yolo.segment.val import SegmentationValidator
    from ultralytics.utils import ops as _ult_ops

    # --- Patch 2a: postprocess — 修复 imgsz 计算 ---
    # 不能调用原始 SegmentationValidator.postprocess，因其内部 pop("extra") 生成
    # stride=4 mask 后 "extra" 键已消失。改为直接调用父类 DetectionValidator.
    # postprocess (仅 NMS)，保留 "extra" 键供本函数以 stride=2 生成 mask。
    if _original_seg_postprocess is None:
        _original_seg_postprocess = SegmentationValidator.postprocess
    from ultralytics.models.yolo.detect import DetectionValidator

    def _patched_postprocess(self, preds):
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        preds = DetectionValidator.postprocess(self, preds[0])
        imgsz = [2 * x for x in proto.shape[2:]]  # stride=2 (原代码 stride=4)
        for i, pred in enumerate(preds):
            coefficient = pred.pop("extra")
            pred["masks"] = (
                self.process(proto[i], coefficient, pred["bboxes"], shape=imgsz)
                if coefficient.shape[0]
                else torch.zeros(
                    (0, *(imgsz if self.process == _ult_ops.process_mask_native else proto.shape[2:])),
                    dtype=torch.uint8,
                    device=pred["bboxes"].device,
                )
            )
        return preds

    SegmentationValidator.postprocess = _patched_postprocess
    print("[HighResProto] Patched SegmentationValidator.postprocess "
          "to use stride=2 (2×proto_size) instead of default stride=4")

    # --- Patch 2b: _process_batch — pred/GT mask 分辨率对齐 ---
    if _original_seg_process_batch is None:
        _original_seg_process_batch = SegmentationValidator._process_batch

    def _patched_seg_process_batch(self, preds, batch):
        if "masks" in preds and "masks" in batch:
            pm = preds["masks"]
            bm = batch["masks"]
            if pm.ndim >= 3 and pm.shape[-2:] != bm.shape[-2:]:
                if pm.ndim == 4:
                    pm = pm.squeeze(1)
                pm = F.interpolate(
                    pm.float().unsqueeze(1), size=bm.shape[-2:],
                    mode="nearest"
                ).squeeze(1).gt_(0.5)
                preds = {**preds, "masks": pm}
        return _original_seg_process_batch(self, preds, batch)

    SegmentationValidator._process_batch = _patched_seg_process_batch
    print("[HighResProto] Patched SegmentationValidator._process_batch "
          "to handle mask size mismatch")

    # --- Patch 2c: _prepare_batch — 修复 GT mask 的 s//4 硬编码 stride=4 ---
    # val.py L137: mask_size = [s // 4 for s in imgsz] 假定 stride=4，
    # 但 highres proto 的 stride=2, 需要 s//2。这里 override 整个方法，
    # 用 class-level _proto_stride 替换硬编码的 //4。
    # self.model 在 validation 流程中是局部变量而非 instance attribute，
    # 所以无法通过 self.model 检测 proto 类型；用 class flag 代替。
    SegmentationValidator._proto_stride = 2
    if _original_seg_prepare_batch is None:
        _original_seg_prepare_batch = SegmentationValidator._prepare_batch

    def _patched_prepare_batch(self, si, batch):
        prepared_batch = _original_seg_prepare_batch(self, si, batch)
        nl = prepared_batch["cls"].shape[0]
        if self.args.overlap_mask:
            masks = batch["masks"][si]
            index = torch.arange(1, nl + 1, device=masks.device).view(nl, 1, 1)
            masks = (masks == index).float()
        else:
            masks = batch["masks"][batch["batch_idx"] == si]
        if nl:
            proto_stride = getattr(type(self), '_proto_stride', 4)
            mask_size = [s if self.process == _ult_ops.process_mask_native
                         else s // proto_stride for s in prepared_batch["imgsz"]]
            if masks.shape[1:] != mask_size:
                masks = F.interpolate(masks[None], mask_size,
                                      mode="bilinear", align_corners=False)[0]
                masks = masks.gt_(0.5)
        prepared_batch["masks"] = masks
        return prepared_batch

    SegmentationValidator._prepare_batch = _patched_prepare_batch
    print("[HighResProto] Patched SegmentationValidator._prepare_batch "
          f"to use stride=2 (s//2 for GT mask prep)")


def restore_proto(model):
    """恢复默认 Proto (用于 cleanup, 通常不需要)。"""
    inner = _unwrap(model)
    from ultralytics.nn.modules.head import Segment, Proto
    seg_head = None
    for m in inner:
        if isinstance(m, Segment):
            seg_head = m
            break
    assert seg_head is not None, "Segment head not found in model layers"
    old_proto = seg_head.proto
    c1 = old_proto.cv1.conv.in_channels if hasattr(old_proto, 'cv1') else 128
    p = next(old_proto.parameters(), None)
    device = p.device if p is not None else torch.device("cpu")
    dtype = p.dtype if p is not None else torch.float32
    seg_head.proto = Proto(c1).to(device=device, dtype=dtype)

    global _original_seg_postprocess, _original_seg_process_batch, _original_seg_prepare_batch
    from ultralytics.models.yolo.segment.val import SegmentationValidator
    if hasattr(SegmentationValidator, '_proto_stride'):
        delattr(SegmentationValidator, '_proto_stride')
    if _original_seg_postprocess is not None:
        SegmentationValidator.postprocess = _original_seg_postprocess
        _original_seg_postprocess = None
    if _original_seg_process_batch is not None:
        SegmentationValidator._process_batch = _original_seg_process_batch
        _original_seg_process_batch = None
    if _original_seg_prepare_batch is not None:
        SegmentationValidator._prepare_batch = _original_seg_prepare_batch
        _original_seg_prepare_batch = None
    print("[*] Proto and Validator restored to default.")
