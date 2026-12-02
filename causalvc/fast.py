"""Block-by-block conversion that computes only what is new.

`causalvc.stream.StreamingVC` re-runs the encoder and pitch tracker over the last
four seconds for every block and regenerates a third of a second of waveform to
emit 20 ms. Every network here only looks backward, so all of that older work is
already final. This runtime keeps, for each layer, the little history the layer
needs (a few frames for a convolution, the attention window for the encoder) and
runs each layer on the new frames alone. Same weights, same output, a fraction
of the work.

Same interface as StreamingVC. Models with decoder lookahead or the diagnostic
conditioning options are not handled here; `streaming()` falls back for those.

With ``graphs``, `prepare()` records one block's work as a CUDA graph and every
later block replays it: a block is a few hundred small kernels, and launching
them one by one from Python costs more than running them. The stream then
starts from the state four seconds of silence leave (instead of from nothing),
which only changes its first three seconds.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchaudio

from causalvc.decoder.model import (
    AP_LOOKBACK,
    BREATH_TAPS,
    FRAME,
    HIDDEN_GATE,
    PS_LOOKBACK,
    SR,
    AntiAliasAct,
    CausalLPF,
    Decoder,
    _ap_buffers,
    _ps_idx,
    _tone_buffers,
    aperiodicity,
    gate_hidden,
    pitch_sync_loudness,
    tone,
)
from causalvc.index import lookup
from causalvc.infer import load_encoder
from causalvc.voice import encoder_path
from causalvc.pitch_causal import load_pitch
from causalvc.stream import (
    DELAY,
    PITCH_EDGE_FRAMES,
    F0_RANGE,
    PITCH_CURVE_LUT_SIZE,
    PITCH_CURVE_UNVOICED,
    REF_TONE,
    _ref_tone,
    apply_pitch_curve,
    build_pitch_curve_lut,
    map_f0,
    normalize_tone,
    smooth_f0,
    update_pitch_meter,
)

TAIL = 4800  # 48 kHz samples of input kept between blocks (100 ms): covers every front end's history


def check_tail_capacity(base_delay: int) -> None:
    """Ensure pitch_sync_loudness, aperiodicity, and tone slices stay non-negative inside the 100 ms TAIL buffer."""
    assert (
        base_delay * FRAME + PS_LOOKBACK <= TAIL
        and base_delay * FRAME + AP_LOOKBACK <= TAIL
        and (base_delay + 1) * FRAME <= TAIL
    ), f"base_delay={base_delay} exceeds TAIL={TAIL // FRAME} frames"


def supported(dec: Decoder) -> bool:
    return dec.lookahead == 0 and set(dec.smooth_in) <= {"c", "p", "h", "g"} and dec.mel is None and dec.exc in ("full", "bandlimit", "multirate")


def map_f0_tensor(f0: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """`map_f0` with its settings in a tensor, p = [ratio, offset, ceiling, keep, floor, floor_keep, bounded],
    so a recorded graph follows changes to them. bounded is 1 when offset, ceiling, or floor is in use."""
    y = (f0 * p[0] + p[1]).clamp(*F0_RANGE)
    c = p[2]
    fl = torch.where(c > 0, torch.minimum(p[4], c), p[4])
    y = torch.where((fl > 0) & (y < fl), fl * (y / fl.clamp_min(1e-6)) ** p[5], y)
    y = torch.where((c > 0) & (y > c), c * (y / c.clamp_min(1e-6)) ** p[3], y)
    y = y.clamp(*F0_RANGE)
    return torch.where(p[6] > 0, torch.where(f0 > 0, y, torch.zeros_like(f0)), f0 * p[0])


class FastStreamingVC:
    def __init__(self, decoder: str, pitch: str, device: str = "cuda:0", encoder: str | None = None, level: float | None = None,
                 graphs: bool = False):
        assert level is None, "the automatic input gain lives in StreamingVC only"
        ckpt = torch.load(decoder, map_location="cpu")
        self.device, self.speakers = device, ckpt["speakers"]
        self.enc = load_encoder(encoder_path(encoder or ckpt.get("encoder")), device)
        self.pitch = load_pitch(pitch, device)
        self.dec = Decoder(len(self.speakers), **ckpt["cfg"])
        self.dec.load_state_dict(ckpt["generator"])
        self.dec.to(device).eval().requires_grad_(False)
        assert supported(self.dec), "this decoder needs causalvc.stream.StreamingVC"
        # Weight normalisation recomputes every kernel on every call; the weights are fixed now, so store them plain.
        for mod in self.dec.modules():
            if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
        # Rotary position factors for every length the attention cache can have, computed once.
        e = self.enc
        d = e.blocks[0].qkv.out_features // 3 // e.blocks[0].heads // 2
        freq = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(d, device=device) / d)
        ang = torch.arange(e.window + 64, device=device)[:, None].float() * freq[None]
        self.rot = (ang.cos(), ang.sin())
        # The same filter as torchaudio.functional.resample, built once (and so recordable in a graph).
        self.resample = torchaudio.transforms.Resample(SR, 16000).to(device)
        self.hop100 = getattr(self.enc, "hop", 320) == 160
        self.base_delay = (self.pitch.lookahead + PITCH_EDGE_FRAMES) if self.hop100 else DELAY
        self.late = int(self.dec.source.glide == "next")
        self.delay = self.base_delay + self.late
        if self.hop100:
            assert self.enc.lookahead <= self.base_delay
        else:
            assert self.enc.lookahead * 2 <= DELAY - 1 and self.pitch.lookahead + 4 <= DELAY + 1
        check_tail_capacity(self.base_delay)
        self.ratio, self.offset, self.ceiling, self.keep, self.floor, self.floor_keep = 1.0, 0.0, 0.0, 1.0, 0.0, 1.0
        # Kept in place (a recorded graph reads them where they are): the speaker and the pitch settings.
        self.spk = torch.zeros(1, dtype=torch.long, device=device)
        self.pmap = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0], device=device)
        self.pitch_lut = torch.zeros(PITCH_CURVE_LUT_SIZE, device=device)
        self.curve_pivot = torch.tensor(120.0, device=device)
        self.curve_enabled = torch.zeros((), device=device)
        self.meter_f0 = torch.zeros(3, device=device)
        # The voice's index (causalvc.index), if it has one, and how strongly it is blended in (0-1).
        self.index = self.index_unit = None
        self.index_rate, self.rate = torch.zeros((), device=device), 0.0
        # Gated hidden-frame smoothing (decoder.model.gate_hidden): its strength, read by a recorded graph, so the
        # app can switch it on any voice while the stream runs (0 = off, exactly as without it). Voices trained
        # with it (smooth_in "g") start with it on.
        self.hidden_gate = torch.full((), HIDDEN_GATE if "g" in self.dec.smooth_in else 0.0, device=device)
        _ps_idx(torch.device(device))
        if self.dec.source.aper:
            _ap_buffers(torch.device(device))
        self.tone_ref = torch.tensor(ckpt.get("tone_ref") or REF_TONE, dtype=torch.float32, device=device)  # what the tone lift aims for
        if self.dec.tone is not None:
            _tone_buffers(torch.device(device))
            _ref_tone(torch.device(device))
        self.graphs = bool(graphs) and str(device).startswith("cuda")
        self.graph = None
        self.reset()

    def set_voice(
        self,
        speaker: str,
        semitones: float = 0.0,
        offset_hz: float = 0.0,
        ceiling_hz: float = 0.0,
        ceiling_keep: float = 1.0,
        floor_hz: float = 0.0,
        floor_keep: float = 1.0,
    ) -> None:
        """The voice to convert to and its pitch mapping; see ``map_f0``."""
        self.spk.fill_(self.speakers.index(speaker))
        self.ratio, self.offset = 2.0 ** (semitones / 12.0), float(offset_hz)
        self.ceiling, self.keep = float(ceiling_hz), float(ceiling_keep)
        self.floor, self.floor_keep = float(floor_hz), float(floor_keep)
        bounded = float(self.offset != 0.0 or self.ceiling > 0.0 or self.floor > 0.0)
        vals = torch.tensor(
            [
                self.ratio,
                self.offset,
                self.ceiling,
                max(0.0, min(1.0, self.keep)),
                self.floor,
                max(0.0, min(1.0, self.floor_keep)),
                bounded,
            ],
            device=self.pmap.device,
            dtype=self.pmap.dtype,
        )
        self.pmap.copy_(vals)

    def set_pitch_curve(
        self,
        mode: str = "off",
        strength: float = 0.35,
        pivot_hz: float = 120.0,
        points=None,
    ) -> None:
        """Update the contour-split pitch curve LUT and baseline pivot in place (CUDA-graph safe)."""
        lut = build_pitch_curve_lut(mode, strength, points)
        self.pitch_lut.copy_(torch.tensor(lut, device=self.device, dtype=self.pitch_lut.dtype))
        self.curve_pivot.fill_(max(F0_RANGE[0], min(F0_RANGE[1], float(pivot_hz))))
        active = 1.0 if (mode in ("m2f", "f2m") and float(strength) > 0.0) or mode == "custom" else 0.0
        self.curve_enabled.fill_(active)

    def latest_pitch_hz(self) -> tuple[float, float]:
        """Most recent block's mean voiced (input_hz, output_hz); held up to 150 ms after the last voiced frame."""
        vals = self.meter_f0.detach().cpu().tolist()
        return float(vals[0]), float(vals[1])

    def set_index(self, frames: torch.Tensor | None) -> None:
        """The voice's index frames [N, C] (None: no index). Set before ``prepare``: a recorded graph
        either looks up in the index or does not."""
        self.graph = None
        if frames is None:
            self.index = self.index_unit = None
        else:
            self.index = frames.to(self.device, torch.float32)
            self.index_unit = torch.nn.functional.normalize(self.index, dim=-1)

    def set_index_rate(self, rate: float) -> None:
        """How much of each content frame comes from the index (0 = none, 1 = all)."""
        self.rate = max(0.0, min(1.0, float(rate)))
        self.index_rate.fill_(self.rate)

    def set_hidden_gate(self, on: bool) -> None:
        """Switch gated hidden-frame smoothing (steadier held vowels) on or off; the stream carries on."""
        self.hidden_gate.fill_(HIDDEN_GATE if on else 0.0)

    @torch.inference_mode()  # the recorded state tensors were made in inference mode
    def reset(self) -> None:
        if self.graph is not None:  # back to the recorded starting state, in place
            for buf, start in zip(self.static, self.snapshot):
                buf.copy_(start)
            self.meter_f0.zero_()
            self.frames = self.snapshot_frames
            return
        d = self.device
        self.tail = torch.zeros(TAIL, device=d)  # newest input, 48 kHz
        self.st: dict = {}  # per-layer history, created on first use
        self.steps: list[torch.Tensor] = []  # newest encoder outputs [768]; the last is the newest step
        self.phase = torch.zeros(1, dtype=torch.float64, device=d)
        self.prev_f0 = torch.zeros(1, device=d)
        self.smooth_state = torch.zeros(1, device=d)
        self.curve_state = torch.full((1,), PITCH_CURVE_UNVOICED, device=d)
        self.tone_state = torch.cat([self.tone_ref, self.tone_ref.new_zeros(1)])
        self.meter_f0.zero_()
        self.pending_f0 = torch.zeros(1, device=d)
        self.pending_v = torch.zeros(1, device=d)
        self.pending_h = None  # features of the newest frame, waiting for its excitation (glide="next")
        if self.dec.source.aper:
            self.prev_ap = torch.ones(1, self.dec.source.aper, device=d)
            self.pending_ap = torch.ones(1, self.dec.source.aper, device=d)
            self.breath_white = torch.zeros(1, self.dec.source.aper, BREATH_TAPS - 1, device=d)
        else:
            self.prev_ap = self.pending_ap = self.breath_white = None
        self.frames = 0  # 100 Hz frames of input received so far

    # ---- history helpers -------------------------------------------------

    def _hist(self, key, x: torch.Tensor, n: int) -> torch.Tensor:
        """x [..., T] preceded by the last n samples seen under this key (zeros at the start); remembers the new tail."""
        old = self.st.get(key)
        if old is None:
            old = x.new_zeros(*x.shape[:-1], n)
        z = torch.cat([old, x], dim=-1)
        self.st[key] = z[..., z.shape[-1] - n :]
        return z

    def _cconv(self, m, x: torch.Tensor, key) -> torch.Tensor:
        """A causal convolution (decoder.model.CConv) on new frames only."""
        return m.conv(self._hist(key, x, m.pad)) if m.pad else m.conv(x)

    def _lpf(self, lpf: CausalLPF, x: torch.Tensor, key) -> torch.Tensor:
        return F.conv1d(self._hist(key, x, lpf.pad), lpf.weight, groups=lpf.channels)

    def _aa_act(self, act: AntiAliasAct, x: torch.Tensor, key) -> torch.Tensor:
        b, c, t = x.shape
        u = F.conv1d(self._hist((key, "u"), x, act.pad_up), act.w_up.to(x.dtype), groups=c).view(b, c, 2, t).transpose(2, 3).reshape(b, c, 2 * t)
        u = act.act(u) if act.act is not None else F.leaky_relu(u, 0.1)
        return F.conv1d(self._hist((key, "d"), u, act.pad_dn), act.w_dn.to(u.dtype), stride=2, groups=c)

    # ---- content encoder -------------------------------------------------

    def _encode(self, wav16: torch.Tensor, n: int) -> torch.Tensor:
        """The last 240 + hop * n samples at 16 kHz -> n new encoder steps [n, 768]."""
        e = self.enc
        m = torch.log(e.mel(wav16[None]).clamp_min(1e-5))  # [1, mels, 2n at 50 Hz or n at 100 Hz]
        h = F.gelu(e.conv1(self._hist("e.mel", m, 2)))
        h2_pad = 3 if getattr(e, "hop", 320) == 160 else 2
        x = F.gelu(e.conv2(self._hist("e.h", h, h2_pad))).transpose(1, 2)  # [1, n, dim]
        for i, blk in enumerate(e.blocks):
            b, t, c = x.shape
            q, k, v = blk.qkv(blk.n1(x)).view(b, t, 3, blk.heads, c // blk.heads).permute(2, 0, 3, 1, 4)
            if ("e.k", i) in self.st:
                k, v = torch.cat([self.st["e.k", i], k], dim=2), torch.cat([self.st["e.v", i], v], dim=2)
            total = k.shape[2]
            # keep what the next step may attend to: itself plus `window` frames back means `window` cached frames
            self.st["e.k", i], self.st["e.v", i] = k[:, :, -e.window :], v[:, :, -e.window :]
            if t == 1:  # one new step sees every cached key: the cache is exactly its window
                a = F.scaled_dot_product_attention(self._rot(q, total - 1, total), self._rot(k, 0, total), v)
            else:
                pos = torch.arange(total, device=x.device)
                rel = pos[-t:, None] - pos[None, :]
                a = F.scaled_dot_product_attention(self._rot(q, total - t, total), self._rot(k, 0, total), v, attn_mask=(rel >= 0) & (rel <= e.window))
            x = x + blk.proj(a.transpose(1, 2).reshape(b, t, c))
            hh = self._hist(("e.c", i), blk.n2(x).transpose(1, 2), blk.kernel - 1)
            x = x + blk.conv_out(F.gelu(blk.conv(hh).transpose(1, 2)))
            x = x + blk.ff(blk.n3(x))
        return e.head(e.norm(x))[0]

    def _rot(self, x: torch.Tensor, a: int, b: int) -> torch.Tensor:
        """encoder.model.rotary for positions a..b-1, from the stored factors."""
        cos, sin = self.rot[0][a:b], self.rot[1][a:b]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    # ---- pitch tracker ---------------------------------------------------

    def _pitch_with_voicing(self, wav16: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The last 1120 + 160 m samples at 16 kHz -> (F0 [m], voicing [m]) of m new frames."""
        p = self.pitch
        # The m newest frames the delay allows: the last one's 64 ms window runs 2 ms past the newest sample, filled by
        # the analysis's mirror padding as in StreamingVC (Hann weight under 1% there).
        off = 4 + self.pitch.lookahead + 3 - self.base_delay
        mel = torch.log(p.mel(wav16[None]).clamp_min(1e-5))[..., off : off + m]
        x = p.inp(self._hist("p.mel", mel, 2))
        for i, b in enumerate(p.blocks):
            y = b.dw(self._hist(("p.b", i), x, b.pad)).transpose(1, 2)
            x = x + b.fc2(F.gelu(b.fc1(b.norm(y)))).transpose(1, 2)
        x = x.transpose(1, 2)
        g, self.st["p.gru"] = p.gru(x, self.st.get("p.gru"))
        f0, v = p.decode_with_voicing(torch.sigmoid(p.head(torch.cat([x, g], dim=-1))))
        return f0[0], v[0]

    def _pitch(self, wav16: torch.Tensor, m: int) -> torch.Tensor:
        return self._pitch_with_voicing(wav16, m)[0]

    # ---- decoder ---------------------------------------------------------

    def _features(
        self,
        content: torch.Tensor,
        f0: torch.Tensor,
        loud: torch.Tensor,
        g: torch.Tensor,
        tn: torch.Tensor | None = None,
        voicing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """content [m, 768], f0 [m], loud [m] for the new frames -> hidden [1, D, m]."""
        d = self.dec
        x = d.content(content[None]) + d.pitch_embed(f0[None]) + d.loud((loud[None, :, None] + 40.0) / 20.0)
        if d.f0_proj is not None:
            rv = d.register_vec(f0[None], None if voicing is None else voicing[None]).to(d.f0_proj.weight.dtype)
            x = x + d.f0_proj(rv)
        if tn is not None:
            t_emb = d.tone((tn[None] / 10.0).to(d.tone.weight.dtype))
            if d.expressive:
                t_emb = t_emb * d.tone_gate(loud[None])[..., None].to(t_emb.dtype)
            x = x + t_emb
        x = x.transpose(1, 2)
        for i, b in enumerate(d.blocks):
            y = self._cconv(b.dw, x, ("d.b", i)).transpose(1, 2) + b.cond(g)[:, None]
            x = x + b.fc2(F.gelu(b.fc1(b.norm(y)))).transpose(1, 2)
        if "h" in d.smooth_in:
            z = self._hist("d.h", x, 1)
            x = (z[..., 1:] + z[..., :-1]) / 2
        # as Decoder.features does for smooth_in "g", with the frame before this block from the last one; at
        # strength 0 (switched off) it leaves x exactly as it is
        hz, fz, lz = self._hist("d.g", x, 1), self._hist("d.gf", f0[None].float(), 1), self._hist("d.gl", loud[None].float(), 1)
        x = gate_hidden(x, f0[None], loud[None], prev=(hz[..., :1], fz[:, :1], lz[:, :1]), alpha=self.hidden_gate)
        return x

    def _generate(self, h: torch.Tensor, g: torch.Tensor, exc: torch.Tensor, reg: torch.Tensor | None = None) -> torch.Tensor:
        """hidden [1, D, m] and excitation [1, C, m * FRAME] for the same frames -> waveform [m * FRAME]."""
        d = self.dec
        x = self._cconv(d.pre, h, "g.pre") + d.pre_cond(g)[..., None]
        if d.reg_cond is not None and reg is not None:
            x = x + d.reg_cond(reg.to(d.reg_cond.weight.dtype)).transpose(1, 2)
        for i, (up, src, res) in enumerate(zip(d.ups, d.src, d.res)):
            if d.pre_acts is None:
                x = F.leaky_relu(x, 0.1)
            elif isinstance(d.pre_acts[i], AntiAliasAct):  # aa_filter 3: its filters carry history across blocks
                x = self._aa_act(d.pre_acts[i], x, ("g.pre", i))
            else:
                x = d.pre_acts[i](x)
            z = self._hist(("g.up", i), x, 1)  # output hop depends on this frame and the one before
            if up.linear:
                u = self._cconv(up.post_conv, up.upsample_linear(x, z), ("g.upconv", i))
            else:
                u = up.conv(z)[..., up.stride : z.shape[-1] * up.stride]
                if up.lpf is not None:
                    u = self._lpf(up.lpf, u, ("g.uplpf", i))
            if d.exc == "multirate":
                e_i = d.source.stage_excitation(exc, d.stage_rates[i], d.stage_rem[i]).to(x.dtype)
                s_i = self._cconv(src, e_i, ("g.src", i))
            elif d.exc == "bandlimit":
                s_i = src(d.limit(exc[:, :-1], exc[:, -1:], d.stage_rates[i]).to(x.dtype))
            else:
                s_i = src(exc)
            x = u + s_i
            out = 0
            for j, r in enumerate(res):
                y = x
                if r.a1 is not None:
                    for k, (c1, c2, a1, a2) in enumerate(zip(r.c1, r.c2, r.a1, r.a2)):
                        t = self._cconv(c1, self._aa_act(a1, y, ("g.a", i, j, k, 1)), ("g.r", i, j, k, 1))
                        y = y + self._cconv(c2, self._aa_act(a2, t, ("g.a", i, j, k, 2)), ("g.r", i, j, k, 2))
                elif r.s1 is not None:
                    for k, (c1, c2, s1, s2) in enumerate(zip(r.c1, r.c2, r.s1, r.s2)):
                        t = self._cconv(c1, s1(y), ("g.r", i, j, k, 1))
                        y = y + self._cconv(c2, s2(t), ("g.r", i, j, k, 2))
                elif getattr(r, "soft", None) is not None:
                    for k, (c1, c2) in enumerate(zip(r.c1, r.c2)):
                        t = self._cconv(c1, r.soft(y), ("g.r", i, j, k, 1))
                        y = y + self._cconv(c2, r.soft(t), ("g.r", i, j, k, 2))
                else:
                    for k, (c1, c2) in enumerate(zip(r.c1, r.c2)):
                        t = self._cconv(c1, F.leaky_relu(y, 0.1), ("g.r", i, j, k, 1))
                        y = y + self._cconv(c2, F.leaky_relu(t, 0.1), ("g.r", i, j, k, 2))
                out = out + y
            x = out / len(res)
        if d.post_act is None:
            xp = F.leaky_relu(x, 0.1)
        elif isinstance(d.post_act, AntiAliasAct):
            xp = self._aa_act(d.post_act, x, "g.post_act")
        else:
            xp = d.post_act(x)
        return torch.tanh(self._cconv(d.post, xp, "g.post"))[0, 0]

    # ---- one block -------------------------------------------------------

    # ---- recorded graph --------------------------------------------------

    def _slots(self) -> list[torch.Tensor]:
        """Every tensor the stream carries from one block to the next."""
        late = [] if self.pending_h is None else [self.pending_h]
        aper = [self.prev_ap, self.pending_ap, self.breath_white] if self.dec.source.aper else []
        return [
            self.tail, self.phase, self.prev_f0, self.smooth_state, self.curve_state, self.tone_state,
            self.pending_f0, self.pending_v, *late, *aper, *self.steps, *(self.st[k] for k in self.keys),
        ]

    def _put(self, slots: list[torch.Tensor]) -> None:
        (
            self.tail, self.phase, self.prev_f0, self.smooth_state, self.curve_state,
            self.tone_state, self.pending_f0, self.pending_v,
        ) = slots[:8]
        i = 8
        if self.pending_h is not None:
            self.pending_h, i = slots[i], i + 1
        if self.dec.source.aper:
            self.prev_ap, self.pending_ap, self.breath_white = slots[i : i + 3]
            i += 3
        n = len(self.steps)
        self.steps = list(slots[i : i + n])
        for k, t in zip(self.keys, slots[i + n :]):
            self.st[k] = t

    def _step_in_place(self) -> torch.Tensor:
        """One block from `self.inp`, leaving the new state in the same tensors as the old."""
        out = self._process(self.inp)
        for old, new in zip(self.static, self._slots()):
            if new is not old:  # in slot order: a slot that moved (the encoder steps) is read before it is overwritten
                old.copy_(new)
        self._put(self.static)
        return out

    @torch.inference_mode()
    def prewarm(self, n: int) -> None:
        """Warm every history buffer and build static state slots for blocks of n samples.

        Runs purely eager ops (no CUDA graph capture), so a background thread can call it
        while another voice keeps converting live audio on the same GPU.
        """
        self.graph = None
        self.reset()
        self._prewarmed_n = None
        if not self.graphs:
            return
        try:
            with torch.cuda.device(self.device):
                silence = torch.zeros(32 * FRAME, device=self.device)  # blocks short enough for the rotary table
                for _ in range(13):  # four seconds: fills the encoder's 3-second attention window completely
                    self._process(silence)
                for _ in range(3):  # settle the encoder step list to this block length
                    self._process(torch.zeros(n, device=self.device))
                self.keys = sorted(self.st, key=repr)
                self.static = [t.clone() for t in self._slots()]
                self._put(self.static)
                self.snapshot, self.snapshot_frames = [t.clone() for t in self.static], self.frames
                self.inp = torch.zeros(n, device=self.device)
                for _ in range(2):
                    self._step_in_place()
                self._prewarmed_n = n
        except Exception as error:
            print(f"CUDA graph not used: {error}", flush=True)
            self.graph, self.graphs, self._prewarmed_n = None, False, None
            self.reset()

    @torch.inference_mode()
    def capture(self, n: int) -> None:
        """Record the CUDA graph for blocks of n samples (fast: ~5 ms when already prewarmed)."""
        if not self.graphs:
            self.reset()
            return
        if getattr(self, "_prewarmed_n", None) != n:
            self.prewarm(n)
            if not self.graphs:
                return
        try:
            with torch.cuda.device(self.device):
                # All on a side stream, so the default stream (another voice converting live audio
                # during a hot swap) never waits on this. capture_begin/end directly, not
                # torch.cuda.graph(), which first empties the allocator's cache and syncs the device.
                # thread_local: only this thread is held to capture's rules.
                side = torch.cuda.Stream(self.device)
                side.wait_stream(torch.cuda.current_stream(self.device))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(side):
                    self._step_in_place()
                    side.synchronize()
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        self.out = self._step_in_place()
                    finally:
                        graph.capture_end()
                side.synchronize()
                self.graph, self.graph_n = graph, n
        except Exception as error:  # a GPU or driver that cannot record: carry on without
            print(f"CUDA graph not used: {error}", flush=True)
            self.graph, self.graphs = None, False
        self.reset()

    @torch.inference_mode()
    def prepare(self, n: int) -> None:
        """Get ready for blocks of n samples; with `graphs`, record one block as a CUDA graph."""
        self.prewarm(n)
        self.capture(n)

    @torch.inference_mode()
    def copy_frontend_state(self, other: "FastStreamingVC") -> None:
        """Transfer live encoder, pitch-tracker, tone, and input-audio history from ``other`` in place.

        Keeps the new voice's recorded CUDA graph static buffer addresses intact so the very first
        block after a hot-swap already has full 3-second speech context (zero cold-start warble).
        """
        if not isinstance(other, FastStreamingVC):
            return
        if self.tail.shape == other.tail.shape:
            self.tail.copy_(other.tail)
        self.phase.copy_(other.phase)
        self.smooth_state.copy_(other.smooth_state)
        self.curve_state.copy_(other.curve_state)
        self.tone_state.copy_(other.tone_state)
        self.pending_v.copy_(other.pending_v)
        if self.dec.source.aper and other.dec.source.aper and self.pending_ap.shape == other.pending_ap.shape:
            self.prev_ap.copy_(other.prev_ap)
            self.pending_ap.copy_(other.pending_ap)
            if self.breath_white.shape == other.breath_white.shape:
                self.breath_white.copy_(other.breath_white)
        if len(self.steps) == len(other.steps) and all(a.shape == b.shape for a, b in zip(self.steps, other.steps)):
            for dst, src in zip(self.steps, other.steps):
                dst.copy_(src)
        for k, dst in self.st.items():
            prefix = k[0] if isinstance(k, tuple) else k
            if isinstance(prefix, str) and prefix.startswith(("e.", "p.")):
                src = other.st.get(k)
                if src is not None and src.shape == dst.shape:
                    dst.copy_(src)
        self.frames = other.frames

    @torch.inference_mode()
    def process(self, block: torch.Tensor) -> torch.Tensor:
        """[n] at 48 kHz (n a multiple of 960) -> [n], delayed by `delay` frames."""
        if self.graph is not None and block.shape[0] == self.graph_n:
            self.inp.copy_(block)
            with torch.cuda.device(self.device):
                self.graph.replay()
            self.frames += self.graph_n // FRAME
            return self.out.clone()
        if self.graph is not None:  # a different block length: back to running block by block
            self.graph = None
            self.reset()
        return self._process(block)

    def _process(self, block: torch.Tensor) -> torch.Tensor:
        m = block.shape[0] // FRAME
        assert block.shape[0] == m * FRAME and m >= 1 and (self.hop100 or m % 2 == 0)
        D = self.base_delay
        buf = torch.cat([self.tail, block.to(self.device)])
        self.tail = buf[-TAIL:]
        self.frames += m

        wav16 = self.resample(buf[None])[0]
        if self.hop100:
            for step in self._encode(wav16[-(240 + 160 * m) :], m):
                self.steps.append(step)
            self.steps = self.steps[-(m + D + 1) :]
            newest = self.frames - 1
            first = self.frames - D - m
            zero = self.steps[0].new_zeros(self.steps[0].shape)
            content = []
            for f in range(first, first + m):
                back = newest - (f + self.enc.lookahead)
                content.append(self.steps[-1 - back] if f >= 0 and 0 <= back < len(self.steps) else zero)
            content = torch.stack(content)
            if self.index is not None and (self.graphs or self.rate > 0):
                content = torch.lerp(content, lookup(content, self.index, self.index_unit), self.index_rate)
        else:
            for step in self._encode(wav16[-(240 + 160 * m) :], m // 2):
                self.steps.append(step)
            self.steps = self.steps[-(m // 2 + 3) :]
            # Frame f is final now (f = frames - D - m .. frames - D - 1); it uses content frame f // 2,
            # which is encoder step f // 2 + lookahead. The newest step is frames // 2 - 1.
            newest = self.frames // 2 - 1
            first = self.frames - D - m
            zero = self.steps[0].new_zeros(self.steps[0].shape)
            smooth_c = "c" in self.dec.smooth_in
            s_lo = first // 2 - int(smooth_c)
            s_hi = (first + m - 1) // 2
            c50 = []
            for s_idx in range(s_lo, s_hi + 1):
                back = newest - (s_idx + self.enc.lookahead)  # how many steps before the newest
                c50.append(self.steps[-1 - back] if s_idx >= 0 and 0 <= back < len(self.steps) else zero)
            c50_t = torch.stack(c50)
            if self.index is not None and (self.graphs or self.rate > 0):
                c50_t = torch.lerp(c50_t, lookup(c50_t, self.index, self.index_unit), self.index_rate)
            content = []
            for f in range(first, first + m):
                if f < 0:
                    content.append(zero)
                elif smooth_c and f % 2 == 0 and f > 0:
                    content.append(0.5 * (c50_t[f // 2 - s_lo] + c50_t[f // 2 - 1 - s_lo]))
                else:
                    content.append(c50_t[f // 2 - s_lo])
            content = torch.stack(content)

        raw_f0, v = self._pitch_with_voicing(wav16[-(1120 + 160 * m) :], m)
        if first < 0:  # before any real frame is final the old runtime's history is silence too
            valid = torch.arange(first, first + m, device=raw_f0.device) >= 0
            raw_f0 = torch.where(valid, raw_f0, torch.zeros_like(raw_f0))
            v = torch.where(valid, v, torch.zeros_like(v))
        f0_s, self.smooth_state = smooth_f0(raw_f0, self.smooth_state)
        f0_c, self.curve_state = apply_pitch_curve(
            f0_s, self.pitch_lut, self.curve_pivot, self.curve_enabled, self.curve_state
        )
        f0 = (
            map_f0_tensor(f0_c, self.pmap)
            if self.graphs
            else map_f0(f0_c, self.ratio, self.offset, self.ceiling, self.keep, self.floor, self.floor_keep)
        )
        update_pitch_meter(self.meter_f0, f0_s, f0)
        loud = pitch_sync_loudness(
            buf[None, buf.shape[0] - (D + m) * FRAME - PS_LOOKBACK : buf.shape[0] - D * FRAME],
            raw_f0[None],
            prepadded=True,
        )[0]

        g = self.dec.speaker(self.spk)
        tn = None
        if self.dec.tone is not None:  # each frame's tone is measured over it and the frame before
            raw_tn = tone(buf[None, buf.shape[0] - (D + m + 1) * FRAME : buf.shape[0] - D * FRAME])[0, 1:]
            tn, self.tone_state = normalize_tone(raw_tn, loud, raw_f0, self.tone_state, self.tone_ref)
        use_v = self.dec.expressive
        use_ap = bool(self.dec.source.aper)
        ap = None
        if use_ap:
            ap = aperiodicity(
                buf[None, buf.shape[0] - (D + m) * FRAME - AP_LOOKBACK : buf.shape[0] - D * FRAME],
                raw_f0[None],
                causal=True,
                edges=self.dec.source.breath_edges,
                prepadded=True,
            )[0]
        h = self._features(content, f0, loud, g, tn, v if use_v else None)
        if self.late:  # the excitation of a frame needs the next frame's pitch, so the waveform runs one frame behind
            f0_e = torch.cat([self.pending_f0, f0[:-1]])
            v_e = torch.cat([self.pending_v, v[:-1]]) if use_v else None
            ap_e = torch.cat([self.pending_ap, ap[:-1]], dim=0) if use_ap else None
            exc = self.dec.source(
                f0_e[None],
                self.phase,
                nxt=f0[-1:],
                voicing=None if v_e is None else v_e[None],
                nxt_v=v[-1:] if use_v else None,
                ap=None if ap_e is None else ap_e[None],
                nxt_ap=ap[-1:] if use_ap else None,
                breath_state=self.breath_white if use_ap else None,
            )
            self.pending_f0, self.pending_v = f0[-1:], v[-1:]
            if use_ap:
                self.pending_ap = ap[-1:]
            held = h.new_zeros(1, h.shape[1], 1) if self.pending_h is None else self.pending_h
            h, self.pending_h = torch.cat([held, h[..., :-1]], dim=-1), h[..., -1:]
            reg = self.dec.register_vec(f0_e[None], None if v_e is None else v_e[None]) if self.dec.reg_cond is not None else None
        else:
            exc = self.dec.source(
                f0[None],
                self.phase,
                self.prev_f0,
                voicing=v[None] if use_v else None,
                ap=None if ap is None else ap[None],
                prev_ap=self.prev_ap if use_ap else None,
                breath_state=self.breath_white if use_ap else None,
            )
            reg = self.dec.register_vec(f0[None], v[None] if use_v else None) if self.dec.reg_cond is not None else None
        self.phase, self.prev_f0 = self.dec.source.last_phase, f0[-1:]
        if use_ap:
            self.prev_ap = ap[-1:]
            self.breath_white = self.dec.source.last_breath_white
        return self._generate(h, g, exc, reg=reg)


def streaming(decoder: str, pitch: str, device: str = "cuda:0", encoder: str | None = None, level: float | None = None,
              graphs: bool = False):
    """The fastest runtime that handles this decoder."""
    cfg = torch.load(decoder, map_location="cpu")["cfg"]
    plain = (
        not cfg.get("lookahead")
        and set(cfg.get("smooth_in", "")) <= {"c", "p", "h", "g"}
        and not cfg.get("mel_cond")
        and cfg.get("exc", "full") in ("full", "bandlimit", "multirate")
    )
    if plain and level is None:
        return FastStreamingVC(decoder, pitch, device, encoder, graphs=graphs)
    from causalvc.stream import StreamingVC

    return StreamingVC(decoder, pitch, device, encoder, level=level)
