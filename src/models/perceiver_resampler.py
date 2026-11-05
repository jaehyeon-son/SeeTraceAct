import torch
from torch import nn, einsum
from einops import rearrange, repeat
from einops_exts import rearrange_many

try:
    from flash_attn import flash_attn_func
    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False


def exists(val):
    return val is not None


def FeedForward(dim, mult = 4):
    inner_dim = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias = False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias = False)
    )


class PerceiverAttention(nn.Module):
    def __init__(
        self,
        *,
        dim,
        dim_head = 64,
        heads = 8,
        media_dim = None
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        inner_dim = dim_head * heads

        media_dim = media_dim if media_dim is not None else dim

        self.norm_media = nn.LayerNorm(media_dim)
        self.norm_latents = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias = False)
        self.to_kv = nn.Linear(media_dim, inner_dim * 2, bias = False)
        self.to_out = nn.Linear(inner_dim, dim, bias = False)

    def forward(self, x, latents):
        """
        einstein notation
        b - batch
        n - sequence (flattened time * spatial tokens)
        d - dimension
        """
        x = self.norm_media(x)
        latents = self.norm_latents(latents)

        b, n, h = *x.shape[:2], self.heads

        q = self.to_q(latents)

        # the paper differs from Perceiver in which they also concat the key / values derived from the latents to be attended to
        # Only do this when feature dimensions match (e.g. media_dim == dim)
        kv_input = torch.cat((x, latents), dim = -2) if x.shape[-1] == latents.shape[-1] else x
        k, v = self.to_kv(kv_input).chunk(2, dim = -1)

        q, k, v = rearrange_many((q, k, v), 'b n (h d) -> b h n d', h = h)

        # attention: flash_attn expects (batch, seqlen, nheads, headdim)
        if HAS_FLASH_ATTN and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
            # Perceiver cross-attention: q from latents, k/v from media (no causal mask)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            out = flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=self.scale, causal=False)
            out = rearrange(out, 'b n h d -> b n (h d)', h = h)
        else:
            raise NotImplementedError("Flash attention is not available or not supported for this device/dtype")
            # q = q * self.scale
            # sim = einsum('... i d, ... j d  -> ... i j', q, k)
            # sim = sim - sim.amax(dim = -1, keepdim = True).detach()
            # attn = sim.softmax(dim = -1)
            # out = einsum('... i j, ... j d -> ... i d', attn, v)
            # out = rearrange(out, 'b h n d -> b n (h d)', h = h)
        return self.to_out(out)


class PerceiverResampler(nn.Module):
    def __init__(
        self,
        *,
        dim,
        depth,
        dim_head = 64,
        heads = 8,
        num_latents = 64,
        media_dim = None,
        ff_mult = 4
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, dim))

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PerceiverAttention(dim = dim, dim_head = dim_head, heads = heads, media_dim = media_dim),
                FeedForward(dim = dim, mult = ff_mult)
            ]))

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        Args:
            x: flattened input tensor of shape [batch, num_tokens, dim]
               where num_tokens = time * spatial_tokens (already flattened)
        Returns:
            latents: output tensor of shape [batch, num_latents, dim]
        
        Note: Temporal positional embeddings should be added BEFORE calling this function.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input tensor [batch, tokens, dim], got shape {x.shape}")
        
        b = x.shape[0]
        
        # Latents are not replicated across time - single set per batch
        latents = repeat(self.latents, 'n d -> b n d', b = b)

        for attn, ff in self.layers:
            latents = attn(x, latents) + latents
            latents = ff(latents) + latents

        return self.norm(latents)


# gated cross attention
class MaskedCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        dim,
        dim_head = 64,
        heads = 8,
        only_attend_immediate_media = True
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias = False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias = False)
        self.to_out = nn.Linear(inner_dim, dim, bias = False)

        # whether for text to only attend to immediate preceding image, or all images

        self.only_attend_immediate_media = only_attend_immediate_media

    def forward(
        self,
        x,
        media,
        media_locations = None
    ):
        b, t, m = media.shape[:3]
        h = self.heads

        x = self.norm(x)

        q = self.to_q(x)
        media = rearrange(media, 'b t n d -> b (t n) d')

        k, v = self.to_kv(media).chunk(2, dim = -1)
        q, k, v = rearrange_many((q, k, v), 'b n (h d) -> b h n d', h = h)

        q = q * self.scale

        sim = einsum('... i d, ... j d -> ... i j', q, k)

        if exists(media_locations):
            text_time = media_locations.cumsum(dim = -1) # at each boolean of True, increment the time counter (relative to media time)
            media_time = torch.arange(t, device = x.device) + 1

            # text time must equal media time if only attending to most immediate image
            # otherwise, as long as text time is greater than media time (if attending to all previous images / media)
            mask_op = torch.eq if self.only_attend_immediate_media else torch.ge

            text_to_media_mask = mask_op(rearrange(text_time, 'b i -> b 1 i 1'), repeat(media_time, 'j -> 1 1 1 (j m)', m = m))
            sim = sim.masked_fill(~text_to_media_mask, -torch.finfo(sim.dtype).max)

        sim = sim - sim.amax(dim = -1, keepdim = True).detach()
        attn = sim.softmax(dim = -1)

        if exists(media_locations) and self.only_attend_immediate_media:
            # any text without a preceding media needs to have attention zeroed out
            text_without_media_mask = text_time == 0
            text_without_media_mask = rearrange(text_without_media_mask, 'b i -> b 1 i 1')
            attn = attn.masked_fill(text_without_media_mask, 0.)

        out = einsum('... i j, ... j d -> ... i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class GatedCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        dim,
        dim_head = 64,
        heads = 8,
        ff_mult = 4,
        only_attend_immediate_media = True
    ):
        super().__init__()
        self.attn = MaskedCrossAttention(dim = dim, dim_head = dim_head, heads = heads, only_attend_immediate_media = only_attend_immediate_media)
        self.attn_gate = nn.Parameter(torch.tensor([0.]))

        self.ff = FeedForward(dim, mult = ff_mult)
        self.ff_gate = nn.Parameter(torch.tensor([0.]))

    def forward(
        self,
        x,
        media,                  # media tensor, encoded by perceiver resample - (batch, time, latents, dim)
        media_locations = None  # boolean tensor indicating positions of media - (batch, sequence)
    ):
        x = self.attn(x, media, media_locations = media_locations) * self.attn_gate.tanh() + x
        x = self.ff(x) * self.ff_gate.tanh()  + x
        return x
    
    
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    perceiver = PerceiverResampler(
        dim=1024, depth=2, dim_head=64, heads=8,
        num_latents=64
    )
    perceiver.to(device)
    
    # Example: Video with 4 time steps, 10 spatial tokens per frame
    batch, time, spatial, dim = 1, 4, 10, 1024
    medias = torch.randn(batch, time, spatial, dim).to(device)
    
    # Flatten spatio-temporal dimensions before passing to Perceiver
    # (batch, time, spatial, dim) -> (batch, time*spatial, dim)
    medias_flat = rearrange(medias, 'b t s d -> b (t s) d')
    
    perceived = perceiver(medias_flat)
    
    print(perceiver)
    print('Original shape (batch, time, spatial, dim):', medias.shape)
    print('Flattened input shape (batch, tokens, dim):', medias_flat.shape)
    print('Output shape (batch, num_latents, dim):', perceived.shape)
    print(f'Expected output shape: torch.Size([{batch}, 64, {dim}])')
