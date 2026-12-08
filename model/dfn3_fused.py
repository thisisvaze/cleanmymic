"""Streaming dual-branch DeepFilterNet3 fusion model for Core ML export.

Combines a stock DeepFilterNet3 voice-preservation branch (flat tone, pristine
phase, strong stationary/transient noise removal) with a CleanMyMic nearby-voice
guide branch (`hold-10k`) inside a single Core ML `.mlpackage` with shared STFT
feature normalizers and zero extra latency (40 ms total: 20 ms window + 20 ms
lookahead).

The in-graph combiner applies:
- A strictly attenuating (<= 1.0) causal ERB + per-bin DF (0-4.8 kHz) mask from
  the guide-to-clean amplitude ratio, ignoring guide energy above 8 kHz so clean
  wideband speech stays flat with zero high-frequency fizz while nearby talkers
  (including overlapping harmonics) are suppressed by 35-65 dB.
- A gated dropout-rescue blend (active only when stock DFN3 suppresses a narrowband
  or quiet foreground voice by >3x relative to the guide branch, rolled off above
  4 kHz so it never adds high-frequency brightness on wideband mics).

Run `uv run --locked model/dfn3_fused.py <clean.ckpt.best> <guide.pt>` to verify
offline == streaming parity and silence finiteness.
"""

import sys

import torch
import torch.nn.functional as F
from torch import nn

import dfn3
from dfn3 import (
    BINS,
    CH,
    DF_ORDER,
    FFT,
    HIDDEN,
    HOP,
    LOOK,
    NB_DF,
    NB_ERB,
    SR,
    WINDOW,
    WNORM,
)


class DFN3Fused(nn.Module):
    """Single-package fused DFN3 clean voice + nearby-voice suppression guide."""

    state_names = [
        # Shared deterministic STFT feature & spectrum history
        "s_erb",
        "s_spec",
        "f_erb",
        "f_spec",
        "spec",
        # Clean (stock DFN3) recurrent state
        "c0_d",
        "h_enc_d",
        "h_erb_d",
        "h_df_d",
        # Guide (nearby-voice DFN3) recurrent state
        "c0_g",
        "h_enc_g",
        "h_erb_g",
        "h_df_g",
        # Causal mask smoothers (g_bb/g_erb/g_bin offset from 1.0; w_res zero-init)
        "g_bb",
        "g_erb",
        "g_bin",
        "w_res",
    ]
    window = WINDOW

    def __init__(
        self,
        clean_model: dfn3.DFN3,
        guide_model: dfn3.DFN3,
        knee: float = 0.45,
        bb_knee: float = 0.35,
        bin_knee: float = 0.35,
        power: float = 1.5,
        a_open: float = 0.80,
        a_close: float = 0.25,
        a_bin_close: float = 0.35,
        rescue_eg_lo: float = 0.08,
        rescue_eg_hi: float = 0.24,
        rescue_lo: float = 3.0,
        rescue_hi: float = 6.0,
        a_res: float = 0.25,
    ):
        super().__init__()
        self.clean = clean_model
        self.guide = guide_model
        self.knee = float(knee)
        self.bb_knee = float(bb_knee)
        self.bin_knee = float(bin_knee)
        self.power = float(power)
        self.a_open = float(a_open)
        self.a_close = float(a_close)
        self.a_bin_close = float(a_bin_close)
        self.rescue_eg_lo = float(rescue_eg_lo)
        self.rescue_eg_hi = float(rescue_eg_hi)
        self.rescue_lo = float(rescue_lo)
        self.rescue_hi = float(rescue_hi)
        self.a_res = float(a_res)

        erb_fb = clean_model.erb_fb.clone()  # [481, 32]
        erb_inv = clean_model.mask.erb_inv_fb.clone()  # [32, 481]
        freqs = torch.linspace(0.0, SR / 2.0, BINS)
        erb_fc = (freqs[:, None] * erb_fb).sum(0)  # [32]
        sb_w = ((erb_fc >= 150.0) & (erb_fc <= 4000.0)).float()
        sb_w = sb_w / sb_w.sum()
        hi_mask = (erb_fc > 8000.0).float()
        ref_w = ((erb_fc >= 4000.0) & (erb_fc <= 8000.0)).float()
        ref_w = ref_w / ref_w.sum()
        rescue_cap = torch.clamp(1.0 - (freqs - 4000.0) / 4000.0, 0.0, 1.0)

        # Pre-bake 3-bin [0.25, 0.5, 0.25] frequency smoothing into ERB->bin projection
        inv_pad = F.pad(erb_inv, (1, 1), mode="replicate")
        erb_inv_smooth = (
            0.25 * inv_pad[:, :-2] + 0.5 * inv_pad[:, 1:-1] + 0.25 * inv_pad[:, 2:]
        )

        self.register_buffer("erb_fb", erb_fb)
        self.register_buffer("erb_inv_smooth", erb_inv_smooth)
        self.register_buffer("sb_w", sb_w)
        self.register_buffer("hi_mask", hi_mask)
        self.register_buffer("ref_w", ref_w)
        self.register_buffer("rescue_cap", rescue_cap)

    def initial_state(self, b: int = 1):
        z = lambda *s: torch.zeros(b, *s)
        return {
            "s_erb": z(NB_ERB),
            "s_spec": z(NB_DF),
            "f_erb": z(1, 2, NB_ERB),
            "f_spec": z(2, 2, NB_DF),
            "spec": z(4, 2 * BINS),
            "c0_d": z(CH, 4, NB_DF),
            "h_enc_d": torch.zeros(1, b, HIDDEN),
            "h_erb_d": torch.zeros(2, b, HIDDEN),
            "h_df_d": torch.zeros(2, b, HIDDEN),
            "c0_g": z(CH, 4, NB_DF),
            "h_enc_g": torch.zeros(1, b, HIDDEN),
            "h_erb_g": torch.zeros(2, b, HIDDEN),
            "h_df_g": torch.zeros(2, b, HIDDEN),
            "g_bb": z(1),
            "g_erb": z(NB_ERB),
            "g_bin": z(NB_DF),
            "w_res": z(1),
        }

    @staticmethod
    def _branch_step(
        m: dfn3.DFN3,
        f_erb,
        f_spec,
        o_re,
        o_im,
        h_re,
        h_im,
        c0_st,
        h_enc,
        h_erb,
        h_df,
    ):
        enc = m.enc
        e0 = enc.erb_conv0.frame(f_erb)
        e1 = enc.erb_conv1.frame(e0)
        e2 = enc.erb_conv2.frame(e1)
        e3 = enc.erb_conv3.frame(e2)
        c0 = enc.df_conv0.frame(f_spec)
        c1 = enc.df_conv1.frame(c0)
        emb = e3.permute(0, 2, 3, 1).flatten(2) + enc.df_fc_emb(
            c1.permute(0, 2, 3, 1).flatten(2)
        )
        emb, h_enc_out = enc.emb_gru(emb, h_enc)

        d = m.erb_dec
        y, h_erb_out = d.emb_gru(emb, h_erb)
        y = y.unflatten(-1, (NB_ERB // 4, CH)).permute(0, 3, 1, 2)
        y = d.convt3.frame(d.conv3p.frame(e3) + y)
        y = d.convt2(d.conv2p.frame(e2) + y)
        y = d.convt1(d.conv1p.frame(e1) + y)
        gains = d.gains(d.conv0p.frame(e0) + y)[:, 0]

        dd = m.df_dec
        c, h_df_out = dd.df_gru(emb, h_df)
        c = c + dd.df_skip(emb)
        c0s = torch.cat([c0_st, c0], 2)
        coefs = dd.df_out(c)[:, 0].unflatten(
            -1, (NB_DF, DF_ORDER * 2)
        ) + dd.df_convp.frame(c0s)[:, :, 0].transpose(1, 2)
        c_re, c_im = coefs[..., 0::2], coefs[..., 1::2]

        g = gains @ m.mask.erb_inv_fb
        df_re = (h_re * c_re - h_im * c_im).sum(-1)
        df_im = (h_re * c_im + h_im * c_re).sum(-1)
        y_re = torch.cat([df_re, (g * o_re)[:, NB_DF:]], 1)
        y_im = torch.cat([df_im, (g * o_im)[:, NB_DF:]], 1)
        return y_re, y_im, c0s[:, :, 1:], h_enc_out, h_erb_out, h_df_out

    @staticmethod
    def _branch_forward(m: dfn3.DFN3, f_erb, f_spec, o_re, o_im, h):
        enc = m.enc
        e0 = enc.erb_conv0(f_erb)
        e1 = enc.erb_conv1(e0)
        e2 = enc.erb_conv2(e1)
        e3 = enc.erb_conv3(e2)
        c0 = enc.df_conv0(f_spec)
        c1 = enc.df_conv1(c0)
        emb = e3.permute(0, 2, 3, 1).flatten(2) + enc.df_fc_emb(
            c1.permute(0, 2, 3, 1).flatten(2)
        )
        emb, _ = enc.emb_gru(emb)

        d = m.erb_dec
        y, _ = d.emb_gru(emb)
        y = y.unflatten(-1, (NB_ERB // 4, CH)).permute(0, 3, 1, 2)
        y = d.convt3(d.conv3p(e3) + y)
        y = d.convt2(d.conv2p(e2) + y)
        y = d.convt1(d.conv1p(e1) + y)
        gains = d.gains(d.conv0p(e0) + y)

        dd = m.df_dec
        c, _ = dd.df_gru(emb)
        c = c + dd.df_skip(emb)
        coefs = dd.df_out(c).unflatten(-1, (NB_DF, DF_ORDER * 2)) + dd.df_convp(
            c0
        ).permute(0, 2, 3, 1)
        c_re, c_im = coefs[..., 0::2], coefs[..., 1::2]

        df_re = (h[..., 0, :] * c_re.float() - h[..., 1, :] * c_im.float()).sum(-1)
        df_im = (h[..., 0, :] * c_im.float() + h[..., 1, :] * c_re.float()).sum(-1)
        g = gains.float() @ m.mask.erb_inv_fb
        y_re = torch.cat([df_re, (g * o_re)[..., NB_DF:]], -1)
        y_im = torch.cat([df_im, (g * o_im)[..., NB_DF:]], -1)
        return y_re, y_im

    def _combine_step(
        self, ud_re, ud_im, ug_re, ug_im, g_bb_prev, g_erb_prev, g_bin_prev, w_res_prev
    ):
        Pd = (ud_re * ud_re + ud_im * ud_im) @ self.erb_fb  # [B, 32]
        Pg = (ug_re * ug_re + ug_im * ug_im) @ self.erb_fb  # [B, 32]
        ed = torch.sqrt(Pd + 1e-16)
        eg = torch.sqrt(Pg + 1e-16)
        ed_bb = torch.sqrt((Pd * self.sb_w).sum(-1, keepdim=True) + 1e-16)  # [B, 1]
        eg_bb = torch.sqrt((Pg * self.sb_w).sum(-1, keepdim=True) + 1e-16)  # [B, 1]

        r_bb = eg_bb / (ed_bb + 1e-8)
        raw_bb = torch.where(
            r_bb >= self.bb_knee,
            torch.ones_like(r_bb),
            torch.maximum(r_bb, torch.pow((r_bb / self.bb_knee).clamp(0.0, 1.0), 2.0)),
        )
        tgt_bb = torch.where(ed_bb < 1e-4, torch.ones_like(raw_bb), raw_bb)

        a_bb = torch.where(tgt_bb > g_bb_prev, self.a_open, self.a_close)
        g_bb = g_bb_prev + a_bb * (tgt_bb - g_bb_prev)

        eff_knee = torch.where(
            g_bb > 0.7, torch.full_like(g_bb, self.knee), torch.full_like(g_bb, 0.70)
        )
        r = eg / (ed + 1e-8)
        raw_erb = torch.where(
            r >= eff_knee,
            torch.ones_like(r),
            torch.maximum(r, torch.pow((r / eff_knee).clamp(0.0, 1.0), self.power)),
        )
        tgt_erb = torch.where(ed < 1e-4, g_bb.expand_as(raw_erb), raw_erb)
        tied = torch.minimum(tgt_erb, torch.maximum(g_bb, tgt_erb * 0.5))
        tgt_erb = torch.where(g_bb < 0.25, tied, tgt_erb)

        ref_hi = (tgt_erb * self.ref_w).sum(-1, keepdim=True)
        hi_tgt = torch.minimum(g_bb, ref_hi)
        tgt_erb = tgt_erb * (1.0 - self.hi_mask) + hi_tgt * self.hi_mask

        a_erb = torch.where(tgt_erb > g_erb_prev, self.a_open, self.a_close)
        g_erb = g_erb_prev + a_erb * (tgt_erb - g_erb_prev)

        G_bins = (g_erb @ self.erb_inv_smooth).clamp(0.0, 1.0)

        # Fine per-bin strictly-attenuating mask inside 0-4.8 kHz DF band for overlapping talkers
        md = torch.sqrt(ud_re[:, :NB_DF] ** 2 + ud_im[:, :NB_DF] ** 2 + 1e-16)
        mg = torch.sqrt(ug_re[:, :NB_DF] ** 2 + ug_im[:, :NB_DF] ** 2 + 1e-16)
        rb = mg / (md + 1e-8)
        raw_b = torch.where(
            rb >= self.bin_knee,
            torch.ones_like(rb),
            torch.maximum(
                rb, torch.pow((rb / self.bin_knee).clamp(0.0, 1.0), self.power)
            ),
        )
        w_md = ((md - 1e-4) / 3e-4).clamp(0.0, 1.0)
        tgt_b = G_bins[:, :NB_DF] * (1.0 - w_md) + raw_b * w_md
        a_b = torch.where(tgt_b > g_bin_prev, self.a_open, self.a_bin_close)
        g_bin = g_bin_prev + a_b * (tgt_b - g_bin_prev)
        G_bins = torch.cat(
            [torch.minimum(G_bins[:, :NB_DF], g_bin), G_bins[:, NB_DF:]], 1
        )

        # Rescue frames where stock DFN3 drops out on narrowband/quiet speech while guide keeps it
        level_gate = (
            (eg_bb - self.rescue_eg_lo) / (self.rescue_eg_hi - self.rescue_eg_lo)
        ).clamp(0.0, 1.0)
        ratio_gate = (
            (r_bb - self.rescue_lo) / (self.rescue_hi - self.rescue_lo)
        ).clamp(0.0, 1.0)
        tgt_res = level_gate * ratio_gate
        w_res = w_res_prev + self.a_res * (tgt_res - w_res_prev)

        mr, mi = ud_re * G_bins, ud_im * G_bins
        out_re = mr * (1.0 - w_res) + (ug_re * self.rescue_cap) * w_res
        out_im = mi * (1.0 - w_res) + (ug_im * self.rescue_cap) * w_res
        return out_re, out_im, g_bb, g_erb, g_bin, w_res

    def step(self, x, **state):
        if len(state) < len(self.state_names):
            state = self.initial_state(x.shape[0]) | state
        X = x[:, 0] * WNORM
        re, im = X[:, :BINS], X[:, BINS:]

        e = 10 * torch.log10((re**2 + im**2) @ self.erb_fb + 1e-10)
        s_erb = e * (1 - dfn3.ALPHA) + (state["s_erb"] + dfn3.ERB_INIT) * dfn3.ALPHA
        mag = (re[:, :NB_DF] ** 2 + im[:, :NB_DF] ** 2).sqrt()
        s_spec = (
            mag * (1 - dfn3.ALPHA) + (state["s_spec"] + dfn3.SPEC_INIT) * dfn3.ALPHA
        )
        norm = s_spec.clamp(min=1e-12).sqrt()
        f_erb = torch.cat([state["f_erb"], ((e - s_erb) / 40)[:, None, None]], 2)
        f_spec = torch.cat(
            [
                state["f_spec"],
                torch.stack([re[:, :NB_DF] / norm, im[:, :NB_DF] / norm], 1)[
                    :, :, None
                ],
            ],
            2,
        )

        specs = torch.cat([state["spec"], X[:, None]], 1)
        o_re, o_im = specs[:, LOOK, :BINS], specs[:, LOOK, BINS:]
        h_re = specs[..., :NB_DF].transpose(1, 2)
        h_im = specs[..., BINS : BINS + NB_DF].transpose(1, 2)

        yd_re, yd_im, c0_d, h_enc_d, h_erb_d, h_df_d = self._branch_step(
            self.clean,
            f_erb,
            f_spec,
            o_re,
            o_im,
            h_re,
            h_im,
            state["c0_d"],
            state["h_enc_d"],
            state["h_erb_d"],
            state["h_df_d"],
        )
        yg_re, yg_im, c0_g, h_enc_g, h_erb_g, h_df_g = self._branch_step(
            self.guide,
            f_erb,
            f_spec,
            o_re,
            o_im,
            h_re,
            h_im,
            state["c0_g"],
            state["h_enc_g"],
            state["h_erb_g"],
            state["h_df_g"],
        )

        inv_w = 1.0 / WNORM
        ud_re, ud_im = yd_re * inv_w, yd_im * inv_w
        ug_re, ug_im = yg_re * inv_w, yg_im * inv_w

        out_re, out_im, g_bb, g_erb, g_bin, w_res = self._combine_step(
            ud_re,
            ud_im,
            ug_re,
            ug_im,
            state["g_bb"] + 1.0,
            state["g_erb"] + 1.0,
            state["g_bin"] + 1.0,
            state["w_res"],
        )
        y_out = torch.cat([out_re, out_im], 1)[:, None]

        return (
            y_out,
            s_erb - dfn3.ERB_INIT,
            s_spec - dfn3.SPEC_INIT,
            f_erb[:, :, 1:],
            f_spec[:, :, 1:],
            specs[:, 1:],
            c0_d,
            h_enc_d,
            h_erb_d,
            h_df_d,
            c0_g,
            h_enc_g,
            h_erb_g,
            h_df_g,
            g_bb - 1.0,
            g_erb - 1.0,
            g_bin - 1.0,
            w_res,
        )

    def forward(self, wav):
        wav_f = wav.float()
        b, n = wav_f.shape
        x = F.pad(wav_f, (HOP, HOP * (LOOK + 1) + (-n) % HOP))
        win = WINDOW.to(wav.device)
        X = torch.fft.rfft(x.unfold(1, FFT, HOP) * win) * WNORM
        re, im = X.real, X.imag
        with torch.no_grad():
            e = 10 * torch.log10((re**2 + im**2) @ self.erb_fb + 1e-10)
            mag = (re[..., :NB_DF] ** 2 + im[..., :NB_DF] ** 2).sqrt()
            s_erb, s_spec = (
                dfn3.ema(v, init.to(v.device))
                for v, init in ((e, dfn3.ERB_INIT), (mag, dfn3.SPEC_INIT))
            )
            norm = s_spec.clamp(min=1e-12).sqrt()
            f_erb = ((e - s_erb) / 40)[:, None]
            f_spec = torch.stack([re[..., :NB_DF] / norm, im[..., :NB_DF] / norm], 1)

        T = X.shape[1]
        low = F.pad(
            torch.stack([re[..., :NB_DF], im[..., :NB_DF]], -1),
            (0, 0, 0, 0, DF_ORDER - 1, 0),
        )
        h = low.unfold(1, DF_ORDER, 1)
        o_re, o_im = (F.pad(a, (0, 0, LOOK, 0))[:, :T] for a in (re, im))

        yd_re, yd_im = self._branch_forward(self.clean, f_erb, f_spec, o_re, o_im, h)
        yg_re, yg_im = self._branch_forward(self.guide, f_erb, f_spec, o_re, o_im, h)

        inv_w = 1.0 / WNORM
        ud_re, ud_im = yd_re * inv_w, yd_im * inv_w
        ug_re, ug_im = yg_re * inv_w, yg_im * inv_w

        g_bb = torch.ones(b, 1, device=wav.device)
        g_erb = torch.ones(b, NB_ERB, device=wav.device)
        g_bin = torch.ones(b, NB_DF, device=wav.device)
        w_res = torch.zeros(b, 1, device=wav.device)
        out_re, out_im = [], []
        for t in range(T):
            fr, fi, g_bb, g_erb, g_bin, w_res = self._combine_step(
                ud_re[:, t],
                ud_im[:, t],
                ug_re[:, t],
                ug_im[:, t],
                g_bb,
                g_erb,
                g_bin,
                w_res,
            )
            out_re.append(fr)
            out_im.append(fi)

        Y = torch.complex(torch.stack(out_re, dim=1), torch.stack(out_im, dim=1))
        frames = torch.fft.irfft(Y[:, LOOK:], n=FFT) * win
        return (frames[:, 1:, :HOP] + frames[:, :-1, HOP:]).flatten(1)[:, :n]


def load(clean_path: str, guide_path: str) -> DFN3Fused:
    """Load stock DFN3 clean voice branch + CleanMyMic nearby-voice guide branch."""
    clean = dfn3.load(clean_path)
    guide = dfn3.load(guide_path)
    return DFN3Fused(clean, guide).eval()


def stream(model: DFN3Fused, wav: torch.Tensor) -> torch.Tensor:
    """App streaming loop: 480 samples in, 480 out, lagging 480 * (1 + LOOK) samples."""
    buf, tail, state, out = torch.zeros(FFT), torch.zeros(HOP), {}, []
    with torch.no_grad():
        for i in range(0, len(wav) - HOP + 1, HOP):
            buf = torch.cat([buf[HOP:], wav[i : i + HOP]])
            X = torch.fft.rfft(buf * WINDOW)
            y, *s = model.step(torch.cat([X.real, X.imag])[None, None], **state)
            state = dict(zip(model.state_names, s))
            frame = torch.fft.irfft(torch.complex(*y[0, 0].chunk(2)), n=FFT) * WINDOW
            out.append(tail + frame[:HOP])
            tail = frame[HOP:]
    return torch.cat(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    if len(sys.argv) >= 3:
        model = load(sys.argv[1], sys.argv[2])
    else:
        model = DFN3Fused(dfn3.DFN3(), dfn3.DFN3()).eval()

    # 1) Digital silence stays strictly finite and near zero
    sil = stream(model, torch.zeros(SR))
    assert torch.isfinite(sil).all() and sil.abs().max().item() < 1e-4, (
        f"silence check failed: max={sil.abs().max().item()}"
    )

    # 2) Offline forward() == streaming step() parity
    t = torch.arange(3 * SR) / SR
    wav = 0.1 * torch.sin(2 * 3.14159265 * 220 * t) * (
        1 + torch.sin(2 * 3.14159265 * 3 * t)
    ) * (t > 1) + 0.01 * torch.randn(3 * SR)
    lag = HOP * (1 + LOOK)
    with torch.no_grad():
        a = model(wav[None])[0, :-lag]
        b = stream(model, wav)[lag:]
    snr = 10 * torch.log10(b.pow(2).sum() / ((a - b).pow(2).sum() + 1e-12))
    print(f"DFN3Fused forward() vs stream() parity: {snr:.1f} dB SNR")
    assert snr > 60, f"offline/streaming mismatch: {snr:.1f} dB"
    print("ok: DFN3Fused self-test passed")
