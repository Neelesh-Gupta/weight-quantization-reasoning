"""outlier-stretch: one growing outlier widens the INT4 grid until ordinary weights collapse onto 0."""
from manim import *
import numpy as np

BG = "#0f1117"
VIEW = 0.16            # number-line half-range shown (weight units)
HALF_W = 6.0           # screen half-width of the number line
AXIS_Y = -1.7
QMAX = 7               # symmetric INT4


def to_x(v: float) -> float:
    return v / VIEW * HALF_W


class OutlierStretch(Scene):
    def construct(self):
        self.camera.background_color = BG
        rng = np.random.default_rng(7)
        w = rng.normal(0, 0.02, 40)
        heights = rng.uniform(AXIS_Y + 0.45, 1.3, 40)
        k = ValueTracker(1.0)

        def outlier() -> float:
            return 0.05 * k.get_value()

        def delta() -> float:
            return max(outlier(), np.abs(w).max()) / QMAX

        def rounded() -> np.ndarray:
            d = delta()
            return d * np.clip(np.round(w / d), -QMAX, QMAX)

        axis = NumberLine(x_range=[-0.15, 0.15, 0.05], length=2 * HALF_W * 0.15 / VIEW,
                          include_numbers=True, font_size=26, color=GREY_B,
                          decimal_number_config={"num_decimal_places": 2}).move_to([0, AXIS_Y, 0])

        grid = always_redraw(lambda: VGroup(*[
            Line([to_x(j * delta()), AXIS_Y, 0], [to_x(j * delta()), 1.55, 0],
                 color=RED, stroke_width=2, stroke_opacity=0.75)
            for j in range(-QMAX, QMAX + 1) if abs(j * delta()) <= VIEW
        ]))
        ghosts = VGroup(*[Dot([to_x(wi), h, 0], radius=0.06, color=TEAL, fill_opacity=0.22)
                          for wi, h in zip(w, heights)])
        dots = always_redraw(lambda: VGroup(*[
            Dot([to_x(r), h, 0], radius=0.075, color=TEAL) for r, h in zip(rounded(), heights)
        ]))

        def outlier_mob() -> VGroup:
            x = to_x(outlier())
            if x <= HALF_W + 0.3:
                return VGroup(Dot([x, OUT_Y, 0], radius=0.11, color=PINK))
            return VGroup(Arrow([HALF_W - 0.2, OUT_Y, 0], [HALF_W + 0.9, OUT_Y, 0], color=PINK, buff=0,
                                stroke_width=6, max_tip_length_to_length_ratio=0.35))
        OUT_Y = 1.85                                     # above the cluster (which tops out at 1.3)
        out = always_redraw(outlier_mob)

        out_label = VGroup(Text("outlier w =", font_size=26, color=PINK),
                           DecimalNumber(outlier(), num_decimal_places=2, font_size=34, color=PINK)).arrange(RIGHT, buff=0.15)
        out_label[1].add_updater(lambda m: m.set_value(outlier()))
        out_label.add_updater(lambda m: m.next_to(out[0], UP, buff=0.12).set_x(min(out[0].get_x(), HALF_W - 1.0)))
        out_label.update()

        formula = MathTex(r"\Delta", r"= \max_i |w_i| \,/\, 7", font_size=42)
        formula[0].set_color(YELLOW)
        formula.to_corner(UL, buff=0.4)

        d_row = VGroup(MathTex(r"\Delta =", font_size=38, color=YELLOW),
                       DecimalNumber(delta(), num_decimal_places=4, font_size=38, color=YELLOW)).arrange(RIGHT, buff=0.15)
        d_row[1].add_updater(lambda m: m.set_value(delta()))
        z_row = VGroup(Text("ordinary weights at 0:", font_size=26),
                       DecimalNumber(100 * np.mean(rounded() == 0), num_decimal_places=0, unit=r"\%",
                                     font_size=36)).arrange(RIGHT, buff=0.2)
        z_row[1].add_updater(lambda m: m.set_value(100 * np.mean(rounded() == 0)))
        stats = VGroup(d_row, z_row).arrange(DOWN, aligned_edge=RIGHT, buff=0.2).to_corner(UR, buff=0.4)

        self.add(axis, grid, ghosts, dots, out, out_label, formula, stats)
        self.wait(0.5)
        self.play(k.animate.set_value(20), run_time=3.5, rate_func=smooth)
        self.wait(0.8)
        self.play(k.animate.set_value(1), run_time=3.5, rate_func=smooth)
        self.wait(0.5)
