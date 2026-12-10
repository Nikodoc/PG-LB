"""Generate the method diagrams used by Chapters 3 and 4 as editable SVG files."""

from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_figures"

BLUE = "#4C86B8"
TEAL = "#3A9D8F"
ORANGE = "#E69F00"
RED = "#D65F59"
DARK = "#334155"
GRAY = "#6B7280"
LIGHT = "#F4F7FA"


class Svg:
    def __init__(self, width, height, description):
        self.width = width
        self.height = height
        self.parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            '<title id="title">UCF-MAS method diagram</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<defs>',
            self._markers(),
            '</defs>',
            '<style>',
            '''
              text { font-family: "Times New Roman", "Songti SC", "SimSun", serif; fill: #263442; }
              .label { font-size: 18px; }
              .small { font-size: 15px; fill: #52606D; }
              .tiny { font-size: 13px; fill: #667381; }
              .panel { font-size: 19px; font-weight: 700; fill: #263442; }
              .formula { font-size: 17px; font-style: italic; }
              .box { fill: #FFFFFF; stroke: #334155; stroke-width: 1.7; }
              .blue { fill: #EAF3FA; stroke: #4C86B8; stroke-width: 1.8; }
              .teal { fill: #E9F5F1; stroke: #3A9D8F; stroke-width: 1.8; }
              .orange { fill: #FFF4D8; stroke: #E69F00; stroke-width: 1.8; }
              .red { fill: #FBECEA; stroke: #D65F59; stroke-width: 1.8; }
              .gray { fill: #F4F7FA; stroke: #8793A1; stroke-width: 1.6; }
              .band { fill: #FAFBFC; stroke: #CBD3DB; stroke-width: 1.4; stroke-dasharray: 7 6; }
              .arrow { fill: none; stroke: #334155; stroke-width: 2; marker-end: url(#arrow-dark); }
              .arrow-blue { fill: none; stroke: #4C86B8; stroke-width: 2.2; marker-end: url(#arrow-blue); }
              .arrow-teal { fill: none; stroke: #3A9D8F; stroke-width: 2.2; marker-end: url(#arrow-teal); }
              .arrow-orange { fill: none; stroke: #E69F00; stroke-width: 2.2; marker-end: url(#arrow-orange); }
              .arrow-red { fill: none; stroke: #D65F59; stroke-width: 2.2; marker-end: url(#arrow-red); }
              .dash { stroke-dasharray: 7 6; }
              .thin { stroke-width: 1.5; }
            ''',
            '</style>',
            f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>',
        ]

    @staticmethod
    def _markers():
        colors = {
            "dark": DARK,
            "blue": BLUE,
            "teal": TEAL,
            "orange": ORANGE,
            "red": RED,
        }
        return "".join(
            f'<marker id="arrow-{name}" markerWidth="10" markerHeight="10" refX="9" refY="3" '
            f'orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L9,3 z" fill="{color}"/></marker>'
            for name, color in colors.items()
        )

    def rect(self, x, y, w, h, cls="box", rx=9):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="{cls}"/>')

    def line(self, x1, y1, x2, y2, cls="arrow"):
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{cls}"/>')

    def path(self, d, cls="arrow"):
        self.parts.append(f'<path d="{d}" class="{cls}"/>')

    def text(self, x, y, lines, cls="label", anchor="middle", gap=23, weight=None):
        if isinstance(lines, str):
            lines = [lines]
        weight_attr = f' font-weight="{weight}"' if weight else ""
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}"{weight_attr}>')
        offset = -((len(lines) - 1) * gap) / 2
        for index, line in enumerate(lines):
            dy = offset if index == 0 else gap
            self.parts.append(f'<tspan x="{x}" dy="{dy}">{escape(line)}</tspan>')
        self.parts.append('</text>')

    def box(self, x, y, w, h, lines, cls="box", text_cls="label", icon=None):
        self.rect(x, y, w, h, cls)
        if icon:
            getattr(self, f"icon_{icon}")(x + 28, y + h / 2)
            tx = x + w / 2 + 12
        else:
            tx = x + w / 2
        self.text(tx, y + h / 2 + 6, lines, text_cls)

    def circle(self, cx, cy, r, fill="#FFFFFF", stroke=DARK, sw=1.7):
        self.parts.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def diamond(self, cx, cy, w, h, lines, cls="orange"):
        points = f"{cx},{cy-h/2} {cx+w/2},{cy} {cx},{cy+h/2} {cx-w/2},{cy}"
        self.parts.append(f'<polygon points="{points}" class="{cls}"/>')
        self.text(cx, cy + 5, lines, "small", gap=19)

    def pill(self, x, y, w, h, label, fill, stroke, text_fill="#263442"):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h/2}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.4"/>'
        )
        self.parts.append(
            f'<text x="{x+w/2}" y="{y+h/2+5}" text-anchor="middle" font-size="14" fill="{text_fill}">{escape(label)}</text>'
        )

    def icon_chip(self, cx, cy):
        self.parts.append(f'<rect x="{cx-10}" y="{cy-10}" width="20" height="20" rx="3" fill="none" stroke="{BLUE}" stroke-width="2"/>')
        for d in (-6, 0, 6):
            self.parts.append(f'<line x1="{cx-15}" y1="{cy+d}" x2="{cx-10}" y2="{cy+d}" stroke="{BLUE}" stroke-width="1.7"/>')
            self.parts.append(f'<line x1="{cx+10}" y1="{cy+d}" x2="{cx+15}" y2="{cy+d}" stroke="{BLUE}" stroke-width="1.7"/>')
            self.parts.append(f'<line x1="{cx+d}" y1="{cy-15}" x2="{cx+d}" y2="{cy-10}" stroke="{BLUE}" stroke-width="1.7"/>')
            self.parts.append(f'<line x1="{cx+d}" y1="{cy+10}" x2="{cx+d}" y2="{cy+15}" stroke="{BLUE}" stroke-width="1.7"/>')

    def icon_table(self, cx, cy):
        self.parts.append(f'<rect x="{cx-13}" y="{cy-11}" width="26" height="22" fill="none" stroke="{TEAL}" stroke-width="1.8"/>')
        self.parts.append(f'<line x1="{cx-13}" y1="{cy-3}" x2="{cx+13}" y2="{cy-3}" stroke="{TEAL}" stroke-width="1.5"/>')
        self.parts.append(f'<line x1="{cx-3}" y1="{cy-11}" x2="{cx-3}" y2="{cy+11}" stroke="{TEAL}" stroke-width="1.5"/>')

    def icon_clock(self, cx, cy):
        self.circle(cx, cy, 13, fill="none", stroke=ORANGE, sw=1.8)
        self.parts.append(f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy-7}" stroke="{ORANGE}" stroke-width="1.8"/>')
        self.parts.append(f'<line x1="{cx}" y1="{cy}" x2="{cx+6}" y2="{cy+4}" stroke="{ORANGE}" stroke-width="1.8"/>')

    def icon_shield(self, cx, cy):
        self.parts.append(f'<path d="M {cx} {cy-15} L {cx+12} {cy-10} L {cx+10} {cy+5} Q {cx} {cy+16} {cx-10} {cy+5} L {cx-12} {cy-10} Z" fill="none" stroke="{TEAL}" stroke-width="1.9"/>')
        self.parts.append(f'<path d="M {cx-5} {cy} L {cx-1} {cy+5} L {cx+7} {cy-5}" fill="none" stroke="{TEAL}" stroke-width="1.9"/>')

    def icon_queue(self, cx, cy):
        for index, color in enumerate((BLUE, ORANGE, RED)):
            self.parts.append(f'<rect x="{cx-14+index*7}" y="{cy-11+index*7}" width="20" height="14" rx="2" fill="#FFFFFF" stroke="{color}" stroke-width="1.5"/>')

    def write(self, name):
        self.parts.append('</svg>')
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text("\n".join(self.parts), encoding="utf-8")


def figure_31():
    s = Svg(1200, 680, "Layered UCF-MAS architecture separating periodic control from per-request DPU execution.")
    s.rect(24, 28, 1152, 276, "band", 12)
    s.rect(24, 338, 1152, 304, "band", 12)
    s.pill(42, 44, 135, 30, "周期级控制面", "#EAF3FA", BLUE)
    s.pill(42, 354, 155, 30, "逐请求DPU数据面", "#E9F5F1", TEAL)

    boxes = [
        (70, 112, 175, 82, ["本地历史与", "邻居摘要"], "blue", "queue"),
        (280, 112, 175, 82, ["参考动作与", "单桶候选"], "gray", None),
        (490, 112, 175, 82, ["动作条件化", "概率模型"], "blue", "chip"),
        (700, 112, 175, 82, ["不确定性与", "QoS门控"], "orange", "shield"),
        (910, 112, 190, 82, ["策略编译与", "完整动作发布"], "teal", "table"),
    ]
    for x, y, w, h, lines, cls, icon in boxes:
        s.box(x, y, w, h, lines, cls, icon=icon)
    for x1, x2 in ((245, 280), (455, 490), (665, 700), (875, 910)):
        s.line(x1, 153, x2, 153, "arrow-blue")

    s.box(170, 224, 180, 54, ["邻居计划 / 消息年龄"], "orange", "small", "clock")
    s.box(400, 224, 180, 54, ["资源信用 / 版本"], "teal", "small", "shield")
    s.path("M260 224 L260 207 L157 207 L157 194", "arrow-orange thin")
    s.path("M490 224 L490 207 L367 207 L367 194", "arrow-teal thin")
    s.box(875, 220, 260, 58, ["超时或复核失败", "沿用有效旧策略 / 本地回退"], "gray", "tiny", "clock")
    s.path("M1005 194 L1005 220", "arrow-red thin")

    s.box(44, 438, 142, 78, ["混合QoS请求", "L / T"], "gray", icon="queue")
    s.box(222, 438, 170, 78, ["解析业务桶", "查询活动表"], "teal", icon="table")
    s.box(428, 438, 170, 78, ["版本、有效期", "与单跳检查"], "orange", icon="clock")
    s.box(634, 438, 170, 78, ["原子扣减配额", "与资源信用"], "teal", icon="shield")
    s.diamond(875, 477, 116, 94, ["远端条件", "均满足?"], "orange")
    s.box(980, 386, 170, 76, ["单跳转发", "目标节点入队"], "blue", icon="queue")
    s.box(980, 532, 170, 76, ["本地准入", "或CPU慢路径"], "gray", icon="queue")
    for x1, x2 in ((186, 222), (392, 428), (598, 634), (804, 817)):
        s.line(x1, 477, x2, 477, "arrow-teal")
    s.path("M933 477 L952 477 L952 424 L980 424", "arrow-blue")
    s.path("M875 524 L875 570 L980 570", "arrow")
    s.text(948, 445, "是", "tiny")
    s.text(894, 552, "否", "tiny", anchor="start")
    s.path("M1100 153 L1155 153 L1155 318 L307 318 L307 438", "arrow-teal dash")
    s.text(665, 310, "已发布的桶级策略表", "small")
    s.path("M1065 386 L1065 330 L1135 330 L1135 95 L245 95", "arrow-blue dash")
    s.text(700, 84, "执行反馈：完成 / 失败 / 排队 / 信用消耗", "tiny")
    s.pill(44, 594, 110, 28, "实线：请求/动作", "#FFFFFF", DARK)
    s.pill(166, 594, 128, 28, "虚线：控制/反馈", "#FFFFFF", GRAY)
    s.write("fig3_1_system_architecture.svg")


def figure_32():
    s = Svg(1200, 660, "Observation, bucketization, executable actions, resource credits, and one-hop constraints.")
    s.pill(35, 38, 130, 30, "状态与请求编码", "#EAF3FA", BLUE)
    s.pill(480, 38, 135, 30, "有限动作空间", "#FFF4D8", ORANGE)
    s.pill(875, 38, 155, 30, "确定性执行边界", "#E9F5F1", TEAL)

    s.box(40, 95, 180, 76, ["本地历史", "队列 / 压力 / 服务率"], "blue", "small", "queue")
    s.box(40, 196, 180, 76, ["邻居摘要", "状态 / 年龄 / 缺失掩码"], "orange", "small", "clock")
    s.box(40, 297, 180, 76, ["上一周期动作", "邻居拟执行计划"], "gray", "small")
    s.box(260, 172, 180, 112, ["可见信息", "H_i(t)", "固定长度历史"], "blue", "label", "chip")
    for y in (133, 234, 335):
        s.path(f"M220 {y} L240 {y} L240 228 L260 228", "arrow-blue")

    s.box(40, 438, 180, 92, ["请求 k", "QoS类 / 优先级", "截止期 / 工作量"], "gray", "small", "queue")
    s.box(260, 438, 180, 92, ["业务桶 β(k)", "(ℓ, g_p, g_d, g_s)"], "orange", "label")
    s.line(220, 484, 260, 484, "arrow-orange")

    s.box(500, 176, 210, 118, ["桶级可执行动作", "a_i,b = (j_i,b, q_i,b)", "目标 + 离散配额"], "orange", "label")
    s.path("M440 228 L500 228", "arrow-blue")
    s.path("M440 484 L470 484 L470 260 L500 260", "arrow-orange")

    s.circle(805, 160, 42, "#EAF3FA", BLUE, 2)
    s.text(805, 166, ["源节点", "i"], "small", gap=18)
    s.circle(1010, 112, 42, "#E9F5F1", TEAL, 2)
    s.text(1010, 118, ["邻居", "j₁"], "small", gap=18)
    s.circle(1010, 225, 42, "#E9F5F1", TEAL, 2)
    s.text(1010, 231, ["邻居", "j₂"], "small", gap=18)
    s.circle(1010, 338, 42, "#F4F7FA", GRAY, 2)
    s.text(1010, 344, ["不兼容", "j₃"], "small", gap=18)
    s.line(710, 235, 763, 183, "arrow-orange")
    s.path("M847 150 C900 125 930 117 968 114", "arrow-blue")
    s.path("M847 169 C900 190 930 215 968 222", "arrow-blue")
    s.path("M847 180 C900 245 930 315 968 330", "arrow-red dash")
    s.text(910, 95, "至多选择一个目标", "small")
    s.text(905, 351, "服务不兼容 → 排除", "tiny")

    checks = [
        (520, 390, 190, 62, ["服务能力与目标状态"], "blue", "chip"),
        (735, 390, 190, 62, ["配额 q 与源端预算"], "orange", None),
        (950, 390, 210, 62, ["多资源信用 G^r"], "teal", "shield"),
        (520, 480, 190, 62, ["版本与有效期"], "orange", "clock"),
        (735, 480, 190, 62, ["单跳标记 h_k = 0"], "gray", None),
        (950, 480, 210, 62, ["实际需求与剩余额度"], "teal", "shield"),
    ]
    for x, y, w, h, lines, cls, icon in checks:
        s.box(x, y, w, h, lines, cls, "small", icon)
    s.text(840, 585, "0 ≤ x_ij,b(t) ≤ min{到达工作量, q_i,b(t), 各资源剩余信用对应上限}", "formula")
    s.text(840, 618, "远端执行成功时 h_k: 0 → 1；请求不得再次转发", "small")
    s.write("fig3_2_state_action_constraints.svg")


def figure_41():
    s = Svg(1200, 760, "Offline GRU ensemble training and online paired counterfactual rollouts with common random numbers.")
    s.rect(28, 28, 1144, 272, "band", 12)
    s.rect(28, 330, 1144, 398, "band", 12)
    s.text(50, 58, "(a) 离线训练与冻结", "panel", anchor="start")
    s.text(50, 360, "(b) 在线成对反事实评估", "panel", anchor="start")

    s.box(55, 106, 180, 88, ["探索轨迹", "负载 / 异构性 / 延迟"], "gray", "small", "queue")
    s.box(275, 106, 180, 88, ["预处理与分块", "归一化 / 掩码 / 防泄漏"], "blue", "small")
    s.box(495, 83, 175, 55, ["GRU 模型 1"], "blue", "small", "chip")
    s.box(495, 151, 175, 55, ["GRU 模型 2"], "blue", "small", "chip")
    s.box(495, 219, 175, 55, ["GRU 模型 M_e"], "blue", "small", "chip")
    s.text(582, 213, "⋮", "panel")
    s.box(720, 75, 185, 58, ["高斯状态头"], "teal", "small")
    s.box(720, 145, 185, 58, ["负二项到达头"], "orange", "small")
    s.box(720, 215, 185, 58, ["Sigmoid 风险头"], "red", "small")
    s.box(950, 106, 180, 88, ["冻结模型参数", "保存集成 .npz"], "teal", "small", "shield")
    s.line(235, 150, 275, 150, "arrow-blue")
    for y in (110, 178, 246):
        s.path(f"M455 150 L475 150 L475 {y} L495 {y}", "arrow-blue thin")
    for y1 in (110, 178, 246):
        for y2 in (104, 174, 244):
            if abs(y1 - y2) < 12:
                s.line(670, y1, 720, y2, "arrow-teal thin")
    s.path("M905 104 L930 104 L930 150 L950 150", "arrow-teal")
    s.path("M905 174 L930 174 L930 150", "arrow-orange thin")
    s.path("M905 244 L930 244 L930 150", "arrow-red thin")

    s.box(52, 430, 175, 78, ["激活时刻估计状态", "z_i(τ_act)"], "blue", "small", "clock")
    s.box(265, 390, 160, 66, ["参考动作", "a_ref"], "gray", "small")
    s.box(265, 535, 160, 66, ["候选动作", "a_c"], "orange", "small")
    s.path("M227 469 L245 469 L245 423 L265 423", "arrow")
    s.path("M227 469 L245 469 L245 568 L265 568", "arrow-orange")

    ref_y, cand_y = 423, 568
    xs = [505, 670, 835]
    for idx, x in enumerate(xs):
        s.circle(x, ref_y, 31, "#F4F7FA", GRAY, 1.8)
        s.text(x, ref_y + 5, f"z_ref,{idx+1}", "tiny")
        s.circle(x, cand_y, 31, "#FFF4D8", ORANGE, 1.8)
        s.text(x, cand_y + 5, f"z_c,{idx+1}", "tiny")
    s.line(425, ref_y, 474, ref_y, "arrow")
    s.line(425, cand_y, 474, cand_y, "arrow-orange")
    for x1, x2 in zip(xs[:-1], xs[1:]):
        s.line(x1 + 31, ref_y, x2 - 31, ref_y, "arrow")
        s.line(x1 + 31, cand_y, x2 - 31, cand_y, "arrow-orange")
    for x in (587, 752):
        s.circle(x, 496, 23, "#FFF4D8", ORANGE, 1.6)
        s.text(x, 501, "ξ_h", "formula")
        s.path(f"M{x} 473 L{x} 454", "arrow-orange dash thin")
        s.path(f"M{x} 519 L{x} 537", "arrow-orange dash thin")
    s.text(670, 645, ["同一模型 m、同一样本 p：两分支共享到达与基础服务等外生随机量", "首步动作不同，后续由 π_roll 根据各自预测状态递推"], "small", gap=23)
    s.box(930, 384, 205, 82, ["J_ref 与风险样本", "p_ref,b"], "gray", "small")
    s.box(930, 525, 205, 82, ["J_c 与风险样本", "p_c,b"], "orange", "small")
    s.line(866, ref_y, 930, ref_y, "arrow")
    s.line(866, cand_y, 930, cand_y, "arrow-orange")
    s.box(930, 646, 205, 58, ["Δ^(m,p) = J_ref − J_c"], "teal", "formula")
    s.path("M1032 466 L1032 490 L1110 490 L1110 646", "arrow-teal thin")
    s.path("M1032 607 L1032 625 L1070 625 L1070 646", "arrow-teal thin")
    s.pill(66, 680, 150, 28, "对 m=1…M_e, p=1…P 重复", "#FFFFFF", BLUE)
    s.write("fig4_1_paired_counterfactual.svg")


def figure_42():
    s = Svg(1200, 760, "Sequential candidate construction with conservative improvement, QoS, uncertainty, validity, and final plan review gates.")
    s.box(40, 68, 150, 70, ["周期初始参考", "a_base"], "gray", "small")
    s.box(230, 68, 170, 70, ["生成单桶候选", "目标 / 离散配额"], "orange", "small")
    s.box(440, 68, 180, 70, ["成对反事实样本", "Δ^(m,p), p_b^(m,p)"], "blue", "small", "chip")
    s.box(660, 68, 200, 70, ["均值 + 双层方差", "模型间 / 模型内"], "blue", "small")
    s.box(900, 68, 245, 70, ["保守统计量", "下界 Δ_L 与风险上修 p_cons"], "teal", "small", "shield")
    for x1, x2 in ((190, 230), (400, 440), (620, 660), (860, 900)):
        s.line(x1, 103, x2, 103, "arrow-blue")

    s.box(125, 215, 245, 86, ["改善门", "Δ_L > θ_b"], "blue", "label")
    s.box(477, 215, 245, 86, ["QoS模式门", "满足阈值或减少风险超额"], "red", "small", "shield")
    s.box(830, 215, 245, 86, ["确定性有效门", "支持度 / 时效 / 信用 / 期限"], "orange", "small", "clock")
    s.path("M1020 138 L1020 180 L247 180 L247 215", "arrow-blue")
    s.path("M1020 180 L600 180 L600 215", "arrow-red")
    s.path("M1020 180 L952 180 L952 215", "arrow-orange")

    s.diamond(600, 386, 150, 105, ["三个条件", "同时通过?"], "teal")
    for x in (247, 600, 952):
        s.path(f"M{x} 301 L{x} 325 L600 325 L600 333", "arrow-teal")
    s.box(250, 360, 185, 62, ["丢弃候选"], "gray", "small")
    s.path("M525 386 L435 386", "arrow-red")
    s.text(475, 371, "否", "tiny")
    s.box(750, 355, 215, 72, ["接受候选", "更新当前参考动作"], "teal", "small")
    s.path("M675 386 L750 386", "arrow-teal")
    s.text(710, 371, "是", "tiny")
    s.box(75, 505, 225, 72, ["顺序候选搜索", "每桶至多修改一次", "无通过候选 / 预算耗尽则停止"], "gray", "tiny", "clock")
    s.path("M342 422 L342 465 L187 465 L187 505", "arrow")
    s.path("M857 427 L857 465 L187 465", "arrow-teal")
    s.path("M187 505 L22 505 L22 35 L315 35 L315 68", "arrow dash")
    s.text(110, 488, "继续", "tiny")
    s.box(350, 505, 225, 72, ["交换拟执行计划", "取得最新邻居信息"], "blue", "small")
    s.box(625, 505, 225, 72, ["完整动作最终复核", "与周期初始方案比较"], "orange", "small", "shield")
    s.diamond(970, 541, 150, 105, ["复核仍", "全部通过?"], "orange")
    for x1, x2 in ((300, 350), (575, 625), (850, 895)):
        s.line(x1, 541, x2, 541, "arrow-blue")
    s.box(860, 655, 145, 58, ["输出 a*", "进入策略编译"], "teal", "small")
    s.box(1030, 655, 145, 58, ["返回 a_base", "失效则本地回退"], "gray", "small")
    s.path("M948 593 L948 655", "arrow-teal")
    s.path("M1010 593 L1010 625 L1102 625 L1102 655", "arrow-red")
    s.text(930, 626, "是", "tiny")
    s.text(1060, 610, "否 / 超时", "tiny")
    s.pill(50, 700, 535, 30, "Accept = I{Δ_L > θ_b} · Q_mode · Valid；任一门失败均不发布该变更", "#FFFFFF", DARK)
    s.write("fig4_2_uncertainty_gating.svg")


def figure_43():
    s = Svg(1200, 760, "DPU policy compilation, double-buffer atomic activation, and per-request fast-path execution.")
    s.rect(25, 30, 1150, 262, "band", 12)
    s.rect(25, 326, 1150, 398, "band", 12)
    s.pill(42, 46, 125, 30, "控制面：按周期", "#EAF3FA", BLUE)
    s.pill(42, 342, 150, 30, "DPU数据面：逐请求", "#E9F5F1", TEAL)

    s.box(50, 115, 165, 80, ["最终动作 a*", "信用与版本 e_t"], "blue", "small")
    s.box(255, 115, 180, 80, ["编译全部桶表项", "目标 / 配额 / 回退"], "teal", "small", "table")
    s.box(475, 95, 190, 120, ["非活动表 B", "完整写入", "尚不可查询"], "gray", "small", "table")
    s.box(705, 115, 180, 80, ["复核信用版本", "目标状态 / 激活期限"], "orange", "small", "shield")
    s.diamond(975, 155, 135, 96, ["复核", "通过?"], "orange")
    s.line(215, 155, 255, 155, "arrow-blue")
    s.line(435, 155, 475, 155, "arrow-teal")
    s.line(665, 155, 705, 155, "arrow-orange")
    s.line(885, 155, 907, 155, "arrow-orange")
    s.box(900, 232, 150, 45, ["原子切换活动指针"], "teal", "tiny")
    s.path("M975 203 L975 232", "arrow-teal")
    s.text(955, 220, "是", "tiny", anchor="end")
    s.box(1065, 225, 90, 58, ["放弃更新", "沿用旧表"], "gray", "tiny")
    s.path("M1043 155 L1110 155 L1110 225", "arrow-red")
    s.text(1080, 145, "否", "tiny")
    s.pill(720, 242, 155, 28, "激活时刻 τ_act", "#FFFFFF", TEAL)

    s.box(48, 435, 135, 74, ["到达请求 k"], "gray", "small", "queue")
    s.box(220, 435, 150, 74, ["解析桶 β(k)"], "teal", "small")
    s.box(407, 435, 165, 74, ["查询活动表 A/B"], "teal", "small", "table")
    s.box(609, 421, 185, 102, ["版本 / 有效期 / h_k", "目标状态 / 服务标识", "配额与实际资源需求"], "orange", "tiny", "clock")
    s.box(831, 435, 170, 74, ["原子扣减", "配额 + 多资源信用"], "teal", "small", "shield")
    s.diamond(1090, 472, 112, 92, ["远端", "有效?"], "orange")
    for x1, x2 in ((183, 220), (370, 407), (572, 609), (794, 831), (1001, 1034)):
        s.line(x1, 472, x2, 472, "arrow-teal")
    s.path("M975 277 L975 310 L490 310 L490 435", "arrow-teal dash")

    s.box(820, 615, 170, 72, ["置 h_k = 1", "DMA / RDMA 单跳交付"], "blue", "small")
    s.box(1020, 615, 150, 72, ["目标验证、去重", "并入队"], "blue", "small", "queue")
    s.path("M1090 518 L1090 575 L905 575 L905 615", "arrow-blue")
    s.line(990, 651, 1020, 651, "arrow-blue")
    s.text(1072, 552, "是", "tiny", anchor="end")
    s.box(500, 615, 230, 72, ["本地容量准入", "或CPU慢路径 / 本地回退"], "gray", "small", "queue")
    s.path("M1146 472 L1170 472 L1170 580 L615 580 L615 615", "arrow-red")
    s.text(1160, 458, "否", "tiny")
    s.pill(55, 665, 385, 30, "失败不部分发布；过期额度不再消费；在途承诺保留至确认", "#FFFFFF", DARK)
    s.text(600, 390, "策略语义在模型评估、编译表项与数据面执行之间保持一致", "small")
    s.write("fig4_3_dpu_compilation_execution.svg")


def main():
    figure_31()
    figure_32()
    figure_41()
    figure_42()
    figure_43()
    print(f"generated 5 SVG figures in {OUT}")


if __name__ == "__main__":
    main()
