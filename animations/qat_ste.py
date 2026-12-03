"""qat-ste: forward pass uses the staircase, backward pass pretends it is the identity (STE)."""
from manim import *
import numpy as np

BG = "#0f1117"
DELTA = 1 / 3          # INT3 symmetric grid on [-1, 1]: 7 levels


def staircase(w: float) -> float:
    return DELTA * np.clip(np.round(w / DELTA), -3, 3)


class QatSte(Scene):
    def construct(self):
        self.camera.background_color = BG
        w = ValueTracker(-0.9)

        top = Axes(x_range=[-1, 1, 0.5], y_range=[-1.1, 1.1, 0.5], x_length=8, y_length=3.2,
                   axis_config={"color": GREY_B, "include_ticks": False}).move_to([1.7, 1.55, 0])
        bot = Axes(x_range=[-1, 1, 0.5], y_range=[-0.3, 1.4, 1], x_length=8, y_length=1.9,
                   axis_config={"color": GREY_B, "include_ticks": False}).move_to([1.7, -2.3, 0])

        identity = DashedLine(top.c2p(-1, -1), top.c2p(1, 1), color=GREY_C, dash_length=0.1, stroke_width=2)
        jumps = [(k + 0.5) * DELTA for k in range(-3, 3)]
        edges = [-1.0] + jumps + [1.0]
        steps = VGroup(*[
            Line(top.c2p(a, staircase((a + b) / 2)), top.c2p(b, staircase((a + b) / 2)), color=TEAL, stroke_width=6)
            for a, b in zip(edges[:-1], edges[1:])
        ])

        true_grad = VGroup(Line(bot.c2p(-1, 0), bot.c2p(1, 0), color=GREY_D, stroke_width=4),
                           *[DashedLine(bot.c2p(j, 0), bot.c2p(j, 1.25), color=GREY_D, dash_length=0.06)
                             for j in jumps])
        ste_line = Line(bot.c2p(-1, 1), bot.c2p(1, 1), color=YELLOW, stroke_width=5)

        top_dot = always_redraw(lambda: Dot(top.c2p(w.get_value(), staircase(w.get_value())), radius=0.11, color=YELLOW))
        bot_dot = always_redraw(lambda: Dot(bot.c2p(w.get_value(), 1), radius=0.11, color=YELLOW))
        guide = always_redraw(lambda: DashedLine(top.c2p(w.get_value(), -1.1), bot.c2p(w.get_value(), 1.4),
                                                 color=GREY_C, dash_length=0.08, stroke_width=1.5))

        fwd_title = Text("forward", font_size=30, color=TEAL)
        fwd_eq = MathTex(r"\hat w = \Delta\,\mathrm{round}(w/\Delta)", font_size=36)
        w_row = VGroup(MathTex(r"\hat w =", font_size=36),
                       DecimalNumber(staircase(-0.9), num_decimal_places=2, font_size=36, color=YELLOW)).arrange(RIGHT, buff=0.15)
        w_row[1].add_updater(lambda m: m.set_value(staircase(w.get_value())))
        fwd = VGroup(fwd_title, fwd_eq, w_row).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([-4.9, 1.6, 0])

        bwd_title = Text("backward", font_size=30, color=YELLOW)
        bwd_eq = MathTex(r"\frac{\partial \hat w}{\partial w} \approx 1", font_size=38, color=YELLOW)
        bwd_note = Text("true gradient: 0", font_size=22, color=GREY_B)
        bwd = VGroup(bwd_title, bwd_eq, bwd_note).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([-4.9, -2.2, 0])

        ste_tag = Text("STE", font_size=24, color=YELLOW).next_to(bot.c2p(1, 1), RIGHT, buff=0.15)
        true_tag = Text("true", font_size=22, color=GREY_B).next_to(bot.c2p(1, 0), RIGHT, buff=0.15)
        w_axis_label = MathTex("w", font_size=32, color=GREY_B).next_to(top.c2p(1, -1.1), RIGHT, buff=0.1)

        self.add(top, bot, identity, steps, true_grad, ste_line, guide, top_dot, bot_dot,
                 fwd, bwd, ste_tag, true_tag, w_axis_label)
        self.wait(0.4)
        self.play(w.animate.set_value(0.9), run_time=3.6, rate_func=smooth)
        self.wait(0.4)
        self.play(w.animate.set_value(-0.9), run_time=3.6, rate_func=smooth)
        self.wait(0.4)
