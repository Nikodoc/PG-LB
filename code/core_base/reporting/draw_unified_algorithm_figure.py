"""Draw one unified English SVG for UCF-MAS Sections 4.1 and 4.2."""

from math import cos, pi, sin

from draw_method_figures import BLUE, DARK, GRAY, LIGHT, ORANGE, OUT, RED, TEAL, Svg


def add(s, markup):
    s.parts.append(markup)


def data_stack(s, cx, cy):
    for dx, dy, stroke in ((-12, -12, BLUE), (-6, -6, ORANGE), (0, 0, TEAL)):
        add(s, f'<rect x="{cx-35+dx}" y="{cy-24+dy}" width="70" height="48" rx="6" fill="#FFFFFF" stroke="{stroke}" stroke-width="2"/>')
        for row in range(3):
            add(s, f'<line x1="{cx-23+dx}" y1="{cy-12+dy+row*12}" x2="{cx+23+dx}" y2="{cy-12+dy+row*12}" stroke="{stroke}" stroke-width="1.4" opacity="0.8"/>')


def transform_icon(s, cx, cy):
    s.circle(cx, cy, 36, "#EAF3FA", BLUE, 2)
    add(s, f'<path d="M {cx-18} {cy+10} C {cx-8} {cy-20}, {cx+5} {cy+22}, {cx+19} {cy-10}" fill="none" stroke="{BLUE}" stroke-width="2.4"/>')
    for x in (cx - 18, cx, cx + 19):
        add(s, f'<circle cx="{x}" cy="{cy + (10 if x == cx-18 else (-2 if x == cx else -10))}" r="4" fill="#FFFFFF" stroke="{BLUE}" stroke-width="1.8"/>')


def neural_ensemble(s, cx, cy):
    colors = (BLUE, TEAL, ORANGE)
    offsets = (-18, 0, 18)
    for offset, color in zip(offsets, colors):
        for layer, xoff in enumerate((-54, 0, 54)):
            ys = (-24, 0, 24) if layer != 1 else (-34, -11, 11, 34)
            for yoff in ys:
                add(s, f'<circle cx="{cx+xoff+offset/3}" cy="{cy+yoff+offset/4}" r="5" fill="#FFFFFF" stroke="{color}" stroke-width="1.7"/>')
        for y1 in (-24, 0, 24):
            for y2 in (-34, -11, 11, 34):
                add(s, f'<line x1="{cx-49+offset/3}" y1="{cy+y1+offset/4}" x2="{cx-5+offset/3}" y2="{cy+y2+offset/4}" stroke="{color}" stroke-width="0.8" opacity="0.45"/>')
        for y1 in (-34, -11, 11, 34):
            for y2 in (-24, 0, 24):
                add(s, f'<line x1="{cx+5+offset/3}" y1="{cy+y1+offset/4}" x2="{cx+49+offset/3}" y2="{cy+y2+offset/4}" stroke="{color}" stroke-width="0.8" opacity="0.45"/>')
    s.circle(cx, cy, 84, "none", "#B8C4CF", 1.5)


def head_icon(s, cx, cy, kind, color, label, subtitle):
    s.circle(cx, cy, 44, "#FFFFFF", color, 2)
    if kind == "state":
        add(s, f'<path d="M {cx-24} {cy+10} L {cx-13} {cy-4} L {cx-3} {cy+3} L {cx+8} {cy-16} L {cx+24} {cy-7}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        add(s, f'<line x1="{cx-24}" y1="{cy+19}" x2="{cx+24}" y2="{cy+19}" stroke="{GRAY}" stroke-width="1.3"/>')
    elif kind == "arrival":
        for index, height in enumerate((18, 31, 24, 38)):
            x = cx - 25 + index * 14
            add(s, f'<rect x="{x}" y="{cy+18-height}" width="9" height="{height}" rx="2" fill="{color}" opacity="{0.55+index*0.12}"/>')
    else:
        add(s, f'<path d="M {cx} {cy-25} L {cx+20} {cy-16} L {cx+16} {cy+10} Q {cx} {cy+29} {cx-16} {cy+10} L {cx-20} {cy-16} Z" fill="none" stroke="{color}" stroke-width="2.4"/>')
        add(s, f'<path d="M {cx} {cy-10} L {cx} {cy+5} M {cx} {cy+14} L {cx} {cy+16}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>')
    if isinstance(label, (list, tuple)):
        s.text(cx, cy + 75, label, "tiny", gap=17, weight="700")
        subtitle_y = cy + 113
    else:
        s.text(cx, cy + 70, label, "small", weight="700")
        subtitle_y = cy + 94
    s.text(cx, subtitle_y, subtitle, "tiny")


def file_crystal(s, cx, cy):
    pts = [(cx, cy - 42), (cx + 38, cy - 19), (cx + 38, cy + 25), (cx, cy + 47), (cx - 38, cy + 25), (cx - 38, cy - 19)]
    add(s, '<polygon points="{}" fill="#E9F5F1" stroke="{}" stroke-width="2"/>'.format(" ".join(f"{x},{y}" for x, y in pts), TEAL))
    add(s, f'<path d="M {cx-38} {cy-19} L {cx} {cy+4} L {cx+38} {cy-19} M {cx} {cy+4} L {cx} {cy+47}" fill="none" stroke="{TEAL}" stroke-width="1.6"/>')
    s.text(cx, cy + 10, ".npz", "small", weight="700")


def database(s, cx, cy, color=ORANGE):
    add(s, f'<ellipse cx="{cx}" cy="{cy-22}" rx="42" ry="13" fill="#FFF4D8" stroke="{color}" stroke-width="2"/>')
    add(s, f'<path d="M {cx-42} {cy-22} L {cx-42} {cy+25} C {cx-42} {cy+42}, {cx+42} {cy+42}, {cx+42} {cy+25} L {cx+42} {cy-22}" fill="#FFF9EA" stroke="{color}" stroke-width="2"/>')
    add(s, f'<path d="M {cx-42} {cy} C {cx-42} {cy+17}, {cx+42} {cy+17}, {cx+42} {cy}" fill="none" stroke="{color}" stroke-width="1.5"/>')


def state_orbit(s, cx, cy, label, color, fill):
    s.circle(cx, cy, 31, fill, color, 2)
    add(s, f'<circle cx="{cx-10}" cy="{cy-6}" r="4" fill="{color}" opacity="0.75"/>')
    add(s, f'<circle cx="{cx+9}" cy="{cy+7}" r="5" fill="{color}" opacity="0.45"/>')
    add(s, f'<path d="M {cx-21} {cy+12} Q {cx} {cy-21} {cx+23} {cy-7}" fill="none" stroke="{color}" stroke-width="1.5"/>')
    s.text(cx, cy + 52, label, "tiny")


def disturbance(s, cx, cy, label):
    s.circle(cx, cy, 24, "#FFF9EA", ORANGE, 1.8)
    add(s, f'<path d="M {cx-13} {cy+3} Q {cx-7} {cy-12}, {cx} {cy+3} T {cx+13} {cy+3}" fill="none" stroke="{ORANGE}" stroke-width="1.8"/>')
    s.text(cx, cy + 5, label, "formula")


def bell_curve(s, x, y, w, h, color, label):
    add(s, f'<line x1="{x}" y1="{y}" x2="{x+w}" y2="{y}" stroke="{GRAY}" stroke-width="1.2"/>')
    points = []
    for i in range(41):
        t = -3 + 6 * i / 40
        px = x + w * i / 40
        py = y - h * (2.718281828 ** (-0.5 * t * t))
        points.append(f"{px:.1f},{py:.1f}")
    add(s, f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.4"/>')
    s.text(x + w / 2, y + 27, label, "tiny")


def shield(s, cx, cy, color=TEAL, fill="#E9F5F1", scale=1.0):
    add(s, f'<path d="M {cx} {cy-34*scale} L {cx+29*scale} {cy-22*scale} L {cx+24*scale} {cy+15*scale} Q {cx} {cy+43*scale} {cx-24*scale} {cy+15*scale} L {cx-29*scale} {cy-22*scale} Z" fill="{fill}" stroke="{color}" stroke-width="2.2"/>')
    add(s, f'<path d="M {cx-12*scale} {cy} L {cx-3*scale} {cy+10*scale} L {cx+15*scale} {cy-12*scale}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')


def candidate_token(s, cx, cy, color, passed=False):
    s.circle(cx, cy, 13, "#FFFFFF", color, 2.2)
    if passed:
        add(s, f'<path d="M {cx-6} {cy} L {cx-1} {cy+6} L {cx+8} {cy-6}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linecap="round"/>')
    else:
        add(s, f'<path d="M {cx-5} {cy-5} L {cx+5} {cy+5} M {cx+5} {cy-5} L {cx-5} {cy+5}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>')


def clipboard(s, cx, cy):
    add(s, f'<rect x="{cx-31}" y="{cy-38}" width="62" height="76" rx="7" fill="#FFFFFF" stroke="{BLUE}" stroke-width="2"/>')
    add(s, f'<rect x="{cx-13}" y="{cy-45}" width="26" height="15" rx="5" fill="#EAF3FA" stroke="{BLUE}" stroke-width="1.7"/>')
    for index in range(3):
        yy = cy - 16 + index * 18
        add(s, f'<path d="M {cx-19} {yy} L {cx-14} {yy+5} L {cx-7} {yy-5}" fill="none" stroke="{TEAL}" stroke-width="1.8"/>')
        add(s, f'<line x1="{cx}" y1="{yy}" x2="{cx+20}" y2="{yy}" stroke="{GRAY}" stroke-width="1.5"/>')


def draw():
    s = Svg(1500, 900, "Unified UCF-MAS algorithm showing offline model learning, paired counterfactual rollouts, uncertainty estimation, and QoS-aware action gating.")
    add(s, '<style>.label{font-size:20px}.small{font-size:17px}.tiny{font-size:14.5px}.panel{font-size:22px}.formula{font-size:19px}</style>')

    # Soft visual regions rather than a box-only flowchart.
    add(s, '<path d="M25 55 Q25 25 55 25 H385 Q415 25 415 55 V845 Q415 875 385 875 H55 Q25 875 25 845 Z" fill="#FBFCFD" stroke="#CBD3DB" stroke-width="1.3" stroke-dasharray="7 7"/>')
    add(s, '<path d="M440 55 Q440 25 470 25 H1040 Q1070 25 1070 55 V845 Q1070 875 1040 875 H470 Q440 875 440 845 Z" fill="#FCFDFE" stroke="#CBD3DB" stroke-width="1.3" stroke-dasharray="7 7"/>')
    add(s, '<path d="M1095 55 Q1095 25 1125 25 H1445 Q1475 25 1475 55 V845 Q1475 875 1445 875 H1125 Q1095 875 1095 845 Z" fill="#FCFDFC" stroke="#CBD3DB" stroke-width="1.3" stroke-dasharray="7 7"/>')
    s.pill(48, 48, 185, 32, "OFFLINE LEARNING", "#EAF3FA", BLUE)
    s.pill(463, 48, 270, 32, "PAIRED COUNTERFACTUAL ROLLOUT", "#FFF4D8", ORANGE)
    s.pill(1118, 48, 235, 32, "UNCERTAINTY & QoS GATING", "#E9F5F1", TEAL)

    # Offline learning: visual data stack -> transform -> ensemble -> multi-head outputs.
    data_stack(s, 95, 145)
    s.text(95, 207, ["Exploration trajectories", "heterogeneity · load · delay"], "tiny", gap=18)
    transform_icon(s, 285, 145)
    s.text(285, 207, ["Normalize · log transform", "mask · trajectory-block split"], "tiny", gap=18)
    s.path("M145 145 C190 145 225 145 249 145", "arrow-blue")
    s.path("M285 181 C285 220 245 235 220 257", "arrow-blue")

    neural_ensemble(s, 220, 346)
    s.text(220, 455, "Bootstrapped GRU ensemble", "label", weight="700")
    s.text(220, 479, "M_e independently initialized models", "tiny")

    head_icon(s, 92, 565, "state", BLUE, ["Gaussian", "state head"], "next-state density")
    head_icon(s, 220, 585, "arrival", ORANGE, ["Negative-binomial", "arrival head"], "arrival counts")
    head_icon(s, 348, 565, "risk", RED, ["Critical-risk", "head"], "deadline risk")
    s.path("M180 421 C145 470 110 490 95 521", "arrow-blue thin")
    s.path("M220 430 L220 541", "arrow-orange thin")
    s.path("M260 421 C295 470 330 490 345 521", "arrow-red thin")

    file_crystal(s, 220, 748)
    s.text(220, 818, ["Frozen ensemble", "and π_roll"], "tiny", gap=18, weight="700")
    s.path("M220 676 L220 701", "arrow-teal")
    database(s, 75, 751)
    s.text(75, 818, ["Independent", "calibration states"], "tiny", gap=18)
    shield(s, 354, 748, TEAL, "#E9F5F1", 0.72)
    s.text(354, 818, ["Calibrate κ_Δ, κ_p", "and support"], "tiny", gap=18)
    s.path("M117 751 C145 751 165 751 181 751", "arrow-orange thin")
    s.path("M259 751 C285 751 309 751 329 751", "arrow-teal thin")

    # Online paired counterfactual simulation.
    s.circle(505, 151, 52, "#EAF3FA", BLUE, 2.3)
    add(s, f'<circle cx="505" cy="151" r="39" fill="none" stroke="{BLUE}" stroke-width="1.3" stroke-dasharray="4 4"/>')
    s.text(505, 145, ["Common state", "at τ_act"], "small", gap=20, weight="700")
    s.text(505, 223, "local history + delayed summaries", "tiny")
    s.path("M415 748 C455 748 455 210 469 183", "arrow-teal dash")

    s.pill(485, 285, 88, 28, "REFERENCE", "#F4F7FA", GRAY)
    s.pill(475, 560, 108, 28, "CANDIDATE", "#FFF4D8", ORANGE)
    s.path("M505 203 C505 245 540 255 585 298", "arrow")
    s.path("M505 203 C505 330 530 470 585 573", "arrow-orange")
    s.circle(610, 298, 28, "#F4F7FA", GRAY, 1.8)
    s.text(610, 303, "a_ref", "tiny")
    s.circle(610, 573, 28, "#FFF4D8", ORANGE, 1.8)
    s.text(610, 578, "a_c", "tiny")

    xs = (705, 830, 955)
    for index, x in enumerate(xs, start=1):
        state_orbit(s, x, 298, f"z_ref,{index}", GRAY, "#F4F7FA")
        state_orbit(s, x, 573, f"z_c,{index}", ORANGE, "#FFF9EA")
    s.line(638, 298, 674, 298, "arrow")
    s.line(638, 573, 674, 573, "arrow-orange")
    for x1, x2 in zip(xs[:-1], xs[1:]):
        s.line(x1 + 31, 298, x2 - 31, 298, "arrow")
        s.line(x1 + 31, 573, x2 - 31, 573, "arrow-orange")

    for x, label in ((768, "ξ₁"), (893, "ξ₂")):
        disturbance(s, x, 436, label)
        s.path(f"M{x} 412 L{x} 335", "arrow-orange dash thin")
        s.path(f"M{x} 460 L{x} 536", "arrow-orange dash thin")
    s.text(830, 394, "shared exogenous randomness", "tiny")

    # Cost/risk sample petals and paired improvement lens.
    for cy, color, fill, label1, label2 in (
        (298, GRAY, "#F4F7FA", "J_ref", "p_ref,b"),
        (573, ORANGE, "#FFF4D8", "J_c", "p_c,b"),
    ):
        s.circle(1030, cy, 40, fill, color, 2)
        s.text(1030, cy - 4, [label1, label2], "tiny", gap=18)
    s.line(986, 298, 990, 298, "arrow")
    s.line(986, 573, 990, 573, "arrow-orange")
    s.circle(1015, 436, 52, "#E9F5F1", TEAL, 2.3)
    s.text(1015, 431, ["Δ^(m,p)", "= J_ref − J_c"], "formula", gap=22)
    s.path("M1030 338 C1030 370 1020 385 1018 384", "arrow-teal thin")
    s.path("M1030 533 C1030 505 1020 488 1018 488", "arrow-teal thin")
    s.text(755, 686, ["Same model m · same sample p · common random numbers", "Only the first action differs; π_roll adapts thereafter"], "small", gap=24)
    s.pill(575, 746, 360, 32, "repeat for m = 1…M_e and p = 1…P", "#FFFFFF", BLUE)

    # Uncertainty summaries and conservative estimates.
    bell_curve(s, 1130, 180, 125, 58, BLUE, "benefit samples Δ")
    bell_curve(s, 1322, 180, 125, 58, RED, "risk samples p_b")
    s.text(1192, 247, ["Benefit lower bound", "Δ_L = Δ̄ − κ_Δ · max", "(U_Δ, u_min)"], "tiny", gap=17)
    s.text(1385, 247, ["Risk upper bound", "p_cons = min{1, p̄ + κ_p · max", "(U_p, u_p,min)}"], "tiny", gap=17)
    s.path("M1067 436 C1095 436 1095 315 1130 315", "arrow-teal")

    # Funnel-shaped three-way gate.
    add(s, '<path d="M1130 315 H1442 L1385 500 Q1368 530 1325 556 Q1282 530 1265 500 L1130 315 Z" fill="#FBFCFD" stroke="#8793A1" stroke-width="1.8"/>')
    add(s, f'<path d="M1130 315 H1442 L1427 368 H1148 Z" fill="#EAF3FA" stroke="{BLUE}" stroke-width="1.5"/>')
    add(s, f'<path d="M1148 368 H1427 L1404 428 H1173 Z" fill="#FBECEA" stroke="{RED}" stroke-width="1.5"/>')
    add(s, f'<path d="M1173 428 H1404 L1381 493 H1235 Z" fill="#FFF4D8" stroke="{ORANGE}" stroke-width="1.5"/>')
    s.text(1286, 346, "BENEFIT  ·  Δ_L > θ_b", "tiny", weight="700")
    s.text(1286, 404, "QoS MODE  ·  safe or lowers risk excess", "tiny", weight="700")
    s.text(1286, 466, "VALIDITY  ·  support · freshness · credit", "tiny", weight="700")
    shield(s, 1325, 527, TEAL, "#E9F5F1", 0.52)

    # Candidate tokens make the gate feel algorithmic rather than box-linear.
    candidate_token(s, 1453, 341, RED)
    candidate_token(s, 1453, 397, GRAY)
    candidate_token(s, 1453, 455, ORANGE)
    s.path("M1436 341 L1440 341", "arrow-red thin")
    s.path("M1415 397 L1440 397", "arrow thin")
    s.path("M1394 455 L1440 455", "arrow-orange thin")
    s.text(1120, 297, "paired evidence", "tiny")
    candidate_token(s, 1325, 592, TEAL, True)
    s.path("M1325 556 L1325 578", "arrow-teal")
    s.text(1288, 602, "ACCEPTED ACTION a*", "tiny", anchor="end", weight="700")

    # Sequential update and final review.
    add(s, f'<path d="M1200 705 A55 55 0 1 1 1238 755" fill="none" stroke="{BLUE}" stroke-width="2.2" marker-end="url(#arrow-blue)"/>')
    s.text(1200, 699, ["Update reference", "next unprocessed bucket"], "tiny", gap=18)
    s.path("M1312 592 C1265 607 1232 635 1205 662", "arrow-blue")
    clipboard(s, 1400, 713)
    s.text(1400, 776, ["Neighbor-plan exchange", "final full-action review"], "tiny", gap=18)
    s.path("M1338 592 C1380 607 1395 642 1398 668", "arrow-teal")
    s.pill(1265, 823, 110, 34, "PUBLISH", "#E9F5F1", TEAL)
    s.pill(1385, 823, 72, 34, "BASE", "#F4F7FA", GRAY)
    s.path("M1400 751 L1400 797 L1320 797 L1320 823", "arrow-teal")
    s.path("M1400 797 L1421 797 L1421 823", "arrow-red")
    s.text(1370, 806, "fail / timeout", "tiny", anchor="end")

    # Mechanism boundary note.
    s.pill(482, 822, 555, 32, "Accept = I{Δ_L > θ_b} · Q_mode · Valid; otherwise retain base or fallback", "#FFFFFF", DARK)
    s.write("fig4_unified_training_counterfactual_gating.svg")


if __name__ == "__main__":
    draw()
    print(OUT / "fig4_unified_training_counterfactual_gating.svg")
