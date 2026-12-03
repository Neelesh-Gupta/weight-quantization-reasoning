"""quant-grid-snap: weights snapping onto a symmetric grid as bits drop 8 -> 4 -> 2."""
from manim import *
import numpy as np

BG = "#0f1117"
X_SCALE = 6.0          # number-line unit -> screen units
AXIS_Y = -1.6


def grid_step(bits: int) -> float:
    return 1.0 / (2 ** (bits - 1) - 1)


def snap(w: np.ndarray, bits: int) -> np.ndarray:
    d = grid_step(bits)
    qmax = 2 ** (bits - 1) - 1
    return d * np.clip(np.round(w / d), -qmax, qmax)


class QuantGridSnap(Scene):
    def construct(self):
        self.camera.background_color = BG
        rng = np.random.default_rng(3)
        w = np.clip(rng.normal(0, 0.3, 60), -0.98, 0.98)
        heights = rng.uniform(AXIS_Y + 0.45, 1.7, 60)       # strip-plot jitter so dots don't overlap

        axis = NumberLine(x_range=[-1, 1, 0.5], length=2 * X_SCALE, include_numbers=True,
                          font_size=28, color=GREY_B).move_to([0, AXIS_Y, 0])

        state = {"bits": 8}
        s = ValueTracker(0.0)   # 0 = true weights, 1 = snapped to the grid

        def grid(bits: int) -> VGroup:
            d = grid_step(bits)
            qmax = 2 ** (bits - 1) - 1
            opacity = 0.18 if bits == 8 else 0.8
            return VGroup(*[
                Line([k * d * X_SCALE, AXIS_Y, 0], [k * d * X_SCALE, 1.9, 0],
                     stroke_width=1.2 if bits == 8 else 2.5, color=RED, stroke_opacity=opacity)
                for k in range(-qmax, qmax + 1)
            ])

        def positions() -> np.ndarray:
            q = snap(w, state["bits"])
            return w + s.get_value() * (q - w)

        ghosts = VGroup(*[Dot([wi * X_SCALE, h, 0], radius=0.06, color=TEAL, fill_opacity=0.25)
                          for wi, h in zip(w, heights)])
        errors = always_redraw(lambda: VGroup(*[
            Line([wi * X_SCALE, h, 0], [p * X_SCALE, h, 0], color=YELLOW, stroke_width=3)
            for wi, p, h in zip(w, positions(), heights) if abs(p - wi) * X_SCALE > 0.02
        ]))
        dots = always_redraw(lambda: VGroup(*[
            Dot([p * X_SCALE, h, 0], radius=0.07, color=TEAL)
            for p, h in zip(positions(), heights)
        ]))

        formula = MathTex(r"\hat w = \Delta \cdot \mathrm{round}(w/\Delta)", font_size=40)
        formula.to_corner(UL, buff=0.4)

        def label(bits: int) -> MathTex:
            d = grid_step(bits)
            txt = rf"b = {bits}\ \text{{bits}},\quad \Delta = {d:.4f}" if bits == 8 else \
                  rf"b = {bits}\ \text{{bits}},\quad \Delta = {d:.3f}"
            return MathTex(txt, font_size=40).to_corner(UR, buff=0.4)

        grid_mob = grid(8)
        lab = label(8)
        self.add(axis, grid_mob, ghosts, errors, dots, formula, lab)
        self.wait(0.3)

        for nxt in (4, 2, 8):
            self.play(s.animate.set_value(1), run_time=0.8, rate_func=smooth)
            self.wait(0.8)
            self.play(s.animate.set_value(0), run_time=0.6, rate_func=smooth)
            state["bits"] = nxt
            self.play(Transform(grid_mob, grid(nxt)), Transform(lab, label(nxt)), run_time=0.6)
        self.wait(0.3)
