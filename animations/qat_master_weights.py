"""qat-master-weights: the FP32 master weight drifts smoothly; its quantized copy jumps between grid levels."""
from manim import *
import numpy as np

BG = "#0f1117"
DELTA = 0.25
TARGET = 0.5
LR = 0.03
W0 = 0.10
Y0, Y1 = -3.0, 2.6             # screen y of value 0 and value 1
X_MASTER, X_DEPLOY = -4.2, -1.6


def vy(v: float) -> float:
    return Y0 + (Y1 - Y0) * v


def quant(w: float) -> float:
    return DELTA * np.round(w / DELTA)


def trajectory() -> list[float]:
    ws, w = [W0], W0
    while True:
        g = 2 * (quant(w) - TARGET)            # STE: dL/dw_hat applied to w
        if abs(g) < 1e-12:
            break
        w = w - LR * g
        ws.append(w)
    return ws


class QatMasterWeights(Scene):
    def construct(self):
        self.camera.background_color = BG
        w = ValueTracker(W0)
        path = trajectory()

        levels = [0, 0.25, 0.5, 0.75, 1.0]
        grid = VGroup(*[Line([X_MASTER - 0.8, vy(v), 0], [X_DEPLOY + 0.8, vy(v), 0], color=RED, stroke_width=2.5)
                        for v in levels])
        bounds = VGroup(*[DashedLine([X_MASTER - 0.8, vy(v), 0], [X_DEPLOY + 0.8, vy(v), 0], color=GREY_D,
                                     dash_length=0.08, stroke_width=1.5) for v in (0.125, 0.375, 0.625, 0.875)])
        tick_labels = VGroup(*[MathTex(f"{v:g}", font_size=28, color=GREY_B).next_to([X_MASTER - 0.8, vy(v), 0], LEFT, buff=0.15)
                               for v in levels])
        col_master = Text("master w (FP32)", font_size=22, color=BLUE).move_to([X_MASTER, Y1 + 0.75, 0])
        col_deploy = Text("deployed ŵ", font_size=22, color=RED).move_to([X_DEPLOY, Y1 + 0.75, 0])

        master = always_redraw(lambda: Dot([X_MASTER, vy(w.get_value()), 0], radius=0.13, color=BLUE))
        deployed = always_redraw(lambda: Circle(radius=0.15, color=RED, stroke_width=5)
                                 .move_to([X_DEPLOY, vy(quant(w.get_value())), 0]))
        link = always_redraw(lambda: DashedLine(master.get_center(), deployed.get_center(), color=YELLOW,
                                                dash_length=0.08, stroke_width=2))
        movers = VGroup(master, deployed, link)

        eqs = VGroup(MathTex(r"L = (\hat w - 0.5)^2", font_size=40),
                     MathTex(r"w \leftarrow w - \eta \cdot 2(\hat w - 0.5)", font_size=36),
                     MathTex(r"\eta = 0.03,\quad \Delta = 0.25", font_size=32, color=GREY_B)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.2, 2.3, 0])

        base_y, bar_h = -3.0, 3.6                       # loss bar: L = 0.25 -> full height
        bar_frame = Rectangle(width=0.9, height=bar_h, color=GREY_C, stroke_width=2).move_to([2.0, base_y + bar_h / 2, 0])
        bar = always_redraw(lambda: Rectangle(width=0.9, height=max(1e-3, bar_h * (quant(w.get_value()) - TARGET) ** 2 / 0.25),
                                              fill_color=ORANGE, fill_opacity=0.85, stroke_width=0)
                            .align_to(bar_frame, DOWN).set_x(2.0))
        bar_title = MathTex(r"\text{loss } L", font_size=32).next_to(bar_frame, UP, buff=0.15)
        l_row = VGroup(MathTex("L =", font_size=34),
                       DecimalNumber((quant(W0) - TARGET) ** 2, num_decimal_places=4, font_size=34, color=ORANGE)
                       ).arrange(RIGHT, buff=0.15).next_to(bar_frame, RIGHT, buff=0.5).shift(UP * 0.8)
        l_row[1].add_updater(lambda m: m.set_value((quant(w.get_value()) - TARGET) ** 2))
        w_row = VGroup(MathTex("w =", font_size=34, color=BLUE),
                       DecimalNumber(W0, num_decimal_places=3, font_size=34, color=BLUE)).arrange(RIGHT, buff=0.15)
        w_row[1].add_updater(lambda m: m.set_value(w.get_value()))
        wq_row = VGroup(MathTex(r"\hat w =", font_size=34, color=RED),
                        DecimalNumber(quant(W0), num_decimal_places=2, font_size=34, color=RED)).arrange(RIGHT, buff=0.15)
        wq_row[1].add_updater(lambda m: m.set_value(quant(w.get_value())))
        readout = VGroup(w_row, wq_row, l_row).arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(bar_frame, RIGHT, buff=0.6)
        bar_group = VGroup(bar_frame, bar, bar_title)

        self.add(grid, bounds, tick_labels, col_master, col_deploy, eqs, bar_group, readout, movers)
        self.wait(0.4)
        step_time = 5.6 / (len(path) - 1)
        for v in path[1:]:
            self.play(w.animate.set_value(v), run_time=step_time, rate_func=smooth)
        self.wait(1.4)
        self.play(FadeOut(movers), run_time=0.4)
        w.set_value(W0)
        self.play(FadeIn(movers), run_time=0.4)
        self.wait(0.2)
