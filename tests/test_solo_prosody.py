"""Synthetic signals and mock stage wiring only."""

import json
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from test_native_pause_anchor import Model
from test_native_pause_feedback import High
from test_refine_turn_isolation import fixture, seal
from yunlu_nodes.native_speaker_windows import pause_feedback as fb
from yunlu_nodes.native_speaker_windows import solo_prosody as sp
from yunlu_nodes.native_speaker_windows.pause_anchor import (
    PPCNativePauseAnchor,
    PPCNativePauseReport,
)


LEFT = "春天到了山里的小树渐渐长出了嫩绿的新叶子"
RIGHT = "午后的阳光照在石桥上几只小鸟从河面飞过去"
RAW = LEFT + "。" + RIGHT + "。"


def signal():
    x = np.zeros((641600, 2), np.float32)
    for a, b in [(20, 180), (209, 355), (420, 514), (555, 628)]:
        t = np.arange(800 * (b - a)) / 32000
        x[800 * a : 800 * b] = (0.12 * np.sin(2 * np.pi * 205 * t))[:, None]
    return x


def case():
    plan, _, _ = fixture()
    del plan["plan_hash"]
    phrases = [LEFT[:10], LEFT[10:], RIGHT[:10], RIGHT[10:]]
    edges = [0, 119, 243, 328, 408, 481]
    lines = ["(S1) <d>[Chinese]" + p + "</d>" for p in phrases] + ["Silence."]
    lines[3] = lines[3].replace("河", "hé")
    plan.update(
        frame_count=481,
        events=[
            dict(
                event_index=i + 1,
                start_frame=a,
                end_frame=b,
                end_frame_exclusive=b,
                local_prompt=line,
            )
            for i, (a, b, line) in enumerate(zip(edges, edges[1:], lines))
        ],
    )
    seal(plan, "plan_hash")
    binding = seal(
        dict(
            task="ref2va",
            plan_hash=plan["plan_hash"],
            query_route=plan["query_route"],
            text_len=12,
            layout_contract=dict(segments=[(0, 2, "ref_audio")]),
            events=[
                dict(event_index=i + 1, text_key_start=2 * i, text_key_end=2 * i + 2)
                for i in range(5)
            ],
        ),
        "binding_hash",
    )
    return plan, binding


class Decoder:
    audio_sample_rate = 32000

    def encode(self, w):
        return torch.full(
            (1, 32, 2, w.shape[1] // 800), 0.28 if w.abs().sum() else 0.25
        )

    def decode(self, z):
        return torch.from_numpy(signal())[None]


def reader(*sentences):
    vals = iter(sentences)

    def f(wave, **kw):
        assert (
            kw["initial_prompt"] is None and kw["condition_on_previous_text"] is False
        )
        return {"text": next(vals)}

    return NS(transcribe=f)


class NativeProsody(unittest.TestCase):
    def test_parse_and_protect(self):
        plan, _ = case()
        owners = [1, 1, 1, 1, 0]
        parts = sp.parse(plan["events"], owners, LEFT + RIGHT)
        assert parts[3][2].count(2) == 1
        for text in [LEFT + RIGHT + "水", LEFT + RIGHT[:-1], RIGHT + LEFT]:
            with self.assertRaises(ValueError):
                sp.parse(plan["events"], owners, text)
        with self.assertRaises(ValueError):
            sp.parse(plan["events"], [1, 2, 1, 2, 0], LEFT + RIGHT)
        db = [-80.0] * 800
        assert not sp.match(parts, db, 628)
        zero = np.zeros((640000, 2), np.float32)
        groups = [[(20, 180)], [(209, 355)], [(420, 514)], [(555, 628)]]
        for x in (zero, signal()):
            y, w, ed = sp.guide(x, parts, groups, db, [1.0] * 802)
            assert not w.any() and not ed and np.array_equal(x, y)

    def test_paired_recovery(self):
        plan, _ = case()
        p = sp.parse(plan["events"], [1, 1, 1, 1, 0], LEFT + RIGHT)
        s = torch.from_numpy(signal()[:640000, 0])
        db = (10 * torch.log10(s.reshape(800, 800).square().mean(1) + 1.0e-12)).tolist()

        def run(a, b):
            return sp.recover(db, s, (LEFT + RIGHT, {}), RAW, p, [a, b], 802)

        assert run(reader(LEFT, RIGHT), reader(LEFT, RIGHT)) == (
            [(638, 802)],
            [(0, 628)],
        )
        for tail in (
            RIGHT[:-3],
            RIGHT + "啊",
            RIGHT + RIGHT,
            LEFT,
            RIGHT[:-3] + "月亮了",
        ):
            assert run(reader(LEFT, RIGHT), reader(LEFT, tail)) is None
            assert run(reader(LEFT, tail), reader(LEFT, RIGHT)) is None
        one = reader(LEFT, RIGHT)
        assert run(one, one) is None
        db[750:760] = [-20.0] * 10
        assert run(reader(), reader()) is None

    def test_activation(self):
        torch.set_num_threads(2)
        plan, binding = case()
        shape = (1, 32, 2, 802)
        lat = dict(
            samples=NS(is_nested=True, unbind=lambda: [None, torch.zeros(shape)])
        )
        net = NS(
            latent_shapes=[(1, 24, 1, 1, 4), shape],
            process_latent_out=lambda x: x / 2,
            process_latent_in=lambda x: x * 2,
        )
        x = torch.ones((1, 1, 96 + 32 * 2 * 802))
        args = dict(denoised=x, model=net)

        def make(protect):
            with (
                patch.dict(
                    sys.modules,
                    {
                        "comfy": NS(),
                        "comfy.patcher_extension": NS(
                            WrappersMP=NS(OUTER_SAMPLE="outer")
                        ),
                    },
                ),
                patch.object(fb, "_preflight", return_value="files_verified"),
            ):
                return PPCNativePauseAnchor().apply(
                    Model(binding),
                    High(binding),
                    plan,
                    lat,
                    Decoder(),
                    "both",
                    protect,
                    feedback_mode="solo_prosody_v2",
                    feedback_text=RAW,
                    plan_padding_seconds="[[0,17.75]]",
                )

        with self.assertRaises(ValueError):
            make("[[1,2]]")
        for mode in ("full", "paired", "none"):
            l, h, tr = make("[]")
            for _ in range(9):
                l.hooks[0](args)

            def execute():
                for _ in range(3):
                    y = h.hooks[0](args)
                    assert torch.equal(y[..., :96], x[..., :96])
                    assert torch.equal(
                        y[..., 96:].reshape(shape)[..., :20], torch.ones(1, 32, 2, 20)
                    )
                return y

            models = [
                reader("", "", LEFT, RIGHT),
                reader(LEFT, RIGHT if mode == "paired" else RIGHT[:-5]),
            ]
            if mode == "full":
                models = [reader("", RAW), reader(RAW)]
            with patch.object(fb, "_readers", return_value=models):
                result = h.run(execute)
            d = json.loads(PPCNativePauseReport().report(tr, lat)[0])["feedback"]
            assert d["confirmation"] == mode and (x == 1).all()
            if mode == "none":
                assert d["guide_passes"] == 0 and d["state"] == "unchanged"
            else:
                assert d["guide_passes"] == 3 and d["state"] == "applied"
                body = result[..., 96:].reshape(shape)[0, 0, 0, :638]
                assert (
                    d["guidance"]["ticks"] == int((body != 1).sum())
                    and (body < 1).any()
                )
                assert any(z["tone"] == 2 for z in d["guidance"]["edits"])
                assert any(z["extension_ms"] > 0 for z in d["guidance"]["edits"])
