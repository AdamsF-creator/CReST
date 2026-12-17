"""Generate IEEE publication-quality vector figures for the CReST paper."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon

MP_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = MP_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1_framework():
    fig, ax = plt.subplots(figsize=(7.4, 4.45))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 6.45)
    ax.axis("off")

    # Cohesive IEEE academic color palette
    NAVY = "#1E3A5F"
    SLATE = "#334155"
    MUTED = "#64748B"
    BLUE = "#1D4ED8"
    BLUE_BG = "#EFF6FF"
    AMBER = "#B45309"
    AMBER_BG = "#FFFBEB"
    INDIGO = "#3730A3"
    INDIGO_BG = "#EEF2FF"
    TEAL = "#0F766E"
    TEAL_BG = "#F0FDFA"
    RED_GUARD = "#B91C1C"
    RED_BG = "#FEF2F2"

    def draw_card(x, y, w, h, header, header_bg, border_c, body_bg="#FFFFFF", header_h=0.31, lw=0.95):
        # Subtle drop shadow
        shadow = FancyBboxPatch(
            (x + 0.035, y - 0.035), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.09",
            facecolor="#CBD5E1", edgecolor="none", alpha=0.45, zorder=1
        )
        ax.add_patch(shadow)
        # Main card body
        body = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.09",
            facecolor=body_bg, edgecolor=border_c, linewidth=lw, zorder=2
        )
        ax.add_patch(body)
        # Colored header bar
        hdr = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=header_bg, edgecolor=border_c, linewidth=lw, zorder=3
        )
        ax.add_patch(hdr)
        # Square off bottom corners of header bar for crisp join
        sq = Rectangle((x + 0.01, y + h - header_h), w - 0.02, header_h * 0.45,
                       facecolor=header_bg, edgecolor="none", zorder=3.1)
        ax.add_patch(sq)
        ax.text(x + w / 2, y + h - header_h / 2, header,
                ha="center", va="center", fontsize=7.6, fontweight="bold",
                color="white", zorder=4)

    def draw_car(cx, cy, w=0.22, h=0.11, fc="#2563EB", ec="#1E3A8A", alpha=1.0, ls="-", zorder=6):
        car = FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            facecolor=fc, edgecolor=ec, linewidth=0.65, alpha=alpha, linestyle=ls, zorder=zorder
        )
        ax.add_patch(car)

    def draw_signal_icon(cx, cy, active="green", zorder=7):
        housing = FancyBboxPatch(
            (cx - 0.11, cy - 0.24), 0.22, 0.48,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor="#1E293B", edgecolor="#0F172A", linewidth=0.7, zorder=zorder
        )
        ax.add_patch(housing)
        lights = [
            (cy + 0.14, "#EF4444" if active == "red" else "#475569"),
            (cy, "#F59E0B" if active == "amber" else "#475569"),
            (cy - 0.14, "#22C55E" if active == "green" else "#475569"),
        ]
        for ly, lc in lights:
            ax.add_patch(Circle((cx, ly), 0.052, facecolor=lc, edgecolor="none", zorder=zorder + 0.2))

    def ortho_arrow(pts, color=SLATE, lw=1.15, ls="-", zorder=5):
        # Draw polyline segments then arrowhead on final segment
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls,
                    solid_joinstyle="round", solid_capstyle="round", zorder=zorder)
        arr = FancyArrowPatch(
            pts[-2], pts[-1],
            arrowstyle="-|>,head_length=4.8,head_width=2.8",
            color=color, linewidth=lw, linestyle=ls, zorder=zorder
        )
        ax.add_patch(arr)

    # =========================================================================
    # LAYER 1 (TOP): PHYSICAL ROAD LINK & DISTRIBUTED SENSING SCHEMATIC
    # =========================================================================
    layer1_bg = FancyBboxPatch(
        (0.15, 4.46), 10.30, 1.88,
        boxstyle="round,pad=0.0,rounding_size=0.10",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9, zorder=0
    )
    ax.add_patch(layer1_bg)
    # Layer 1 pill badge
    ax.text(0.30, 6.18, "LAYER 1  Physical Road Link & Distributed Local Sensing",
            ha="left", va="center", fontsize=7.4, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.20", fc="#E2E8F0", ec="#94A3B8", lw=0.6), zorder=4)

    # Road geometry coordinates
    ry_bot, ry_top = 4.90, 5.68
    ry_mid = (ry_bot + ry_top) / 2
    lane_ys = [ry_bot + 0.14, ry_mid, ry_top - 0.14]

    # 1a. Upstream incoming approach (100 m local inlet detector zone)
    ax.add_patch(Rectangle((0.30, ry_bot), 1.38, ry_top - ry_bot,
                           facecolor="#E2E8F0", edgecolor="#64748B", linewidth=0.8, zorder=2))
    ax.add_patch(Rectangle((0.32, ry_bot + 0.02), 1.34, ry_top - ry_bot - 0.04,
                           facecolor=BLUE_BG, edgecolor=BLUE, linewidth=0.7, linestyle="--", alpha=0.85, zorder=2.5))
    for ly in [ry_bot + 0.26, ry_bot + 0.52]:
        ax.plot([0.34, 1.64], [ly, ly], color="#94A3B8", lw=0.6, ls=(0, (3, 3)), zorder=3)
    # Stopped cars (near stop line) and moving approaching platoon cars
    draw_car(1.48, lane_ys[2], fc="#DC2626", ec="#7F1D1D")
    draw_car(1.18, lane_ys[2], fc="#DC2626", ec="#7F1D1D")
    draw_car(1.48, lane_ys[1], fc="#DC2626", ec="#7F1D1D")
    draw_car(0.68, lane_ys[1], fc="#2563EB", ec="#1E3A8A")
    draw_car(0.95, lane_ys[0], fc="#2563EB", ec="#1E3A8A")
    # Small motion arrow for moving car
    ax.annotate("", xy=(0.94, lane_ys[1]), xytext=(0.80, lane_ys[1]),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8), zorder=7)
    ax.text(0.99, 5.83, "100 m Inlet Zone", ha="center", va="bottom",
            fontsize=6.7, fontweight="bold", color=BLUE, zorder=5)
    ax.text(0.99, 4.78, "Stopped $q$ & moving $q_{\\mathrm{run}}$", ha="center", va="top",
            fontsize=6.3, color=SLATE, zorder=5)

    # 1b. Upstream Intersection A box
    intA = FancyBboxPatch((1.68, 4.82), 0.86, 0.94,
                          boxstyle="round,pad=0.0,rounding_size=0.06",
                          facecolor="#DBEAFE", edgecolor=BLUE, linewidth=1.15, zorder=4)
    ax.add_patch(intA)
    draw_signal_icon(2.11, 5.29, active="green", zorder=6)
    ax.text(2.11, 5.84, "Upstream A", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color=NAVY, zorder=5)
    ax.text(2.11, 4.75, "Zero-delay", ha="center", va="top",
            fontsize=6.3, fontweight="bold", color=BLUE, zorder=5)

    # 1c. Directed Road Link r = (A -> B)
    ax.add_patch(Rectangle((2.54, ry_bot), 4.76, ry_top - ry_bot,
                           facecolor="#E2E8F0", edgecolor="#64748B", linewidth=0.85, zorder=2))
    for ly in [ry_bot + 0.26, ry_bot + 0.52]:
        ax.plot([2.58, 7.26], [ly, ly], color="white", lw=0.85, ls=(0, (4, 3)), zorder=3)

    # 20 m Blocked-Entrance Guard Zone right after A
    ax.add_patch(Rectangle((2.56, ry_bot + 0.02), 0.78, ry_top - ry_bot - 0.04,
                           facecolor=RED_BG, edgecolor=RED_GUARD, linewidth=0.85, linestyle="--", alpha=0.92, zorder=3.2))
    draw_car(2.94, lane_ys[2], fc="#EF4444", ec="#991B1B")
    ax.text(2.93, 5.83, "20 m Guard", ha="center", va="bottom",
            fontsize=6.4, fontweight="bold", color=RED_GUARD, zorder=5)
    ax.text(2.95, 4.78, "Flag $b_r^{\\mathrm{ent}}$", ha="center", va="top",
            fontsize=6.3, color=RED_GUARD, zorder=5)

    # Exact local entry counter bar at A's exit
    ax.plot([2.56, 2.56], [ry_bot - 0.06, ry_top + 0.06], color=BLUE, lw=2.0, zorder=6)

    # Unobserved mid-link region (ghost cars + clean callout)
    for gx, gy in [(4.15, lane_ys[2]), (4.95, lane_ys[1]), (4.55, lane_ys[0]), (5.65, lane_ys[1])]:
        draw_car(gx, gy, fc="#CBD5E1", ec="#64748B", alpha=0.75, ls="--", zorder=4)
    ax.text(4.86, 5.83, "Link $r = (A \\to B)$  [300–800 m, Capacity $K_r$]",
            ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=SLATE, zorder=5)
    ax.text(4.86, 4.78, "Unobserved mid-link vehicle count $N_r(t)$",
            ha="center", va="top", fontsize=6.4, color=MUTED, style="italic", zorder=5)
    # Subtle flow direction chevron in center lane
    ax.annotate("", xy=(3.82, ry_mid), xytext=(3.42, ry_mid),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.0), zorder=5)

    # Downstream 100 m detector zone before B
    ax.add_patch(Rectangle((6.34, ry_bot + 0.02), 0.94, ry_top - ry_bot - 0.04,
                           facecolor=TEAL_BG, edgecolor=TEAL, linewidth=0.8, linestyle="--", alpha=0.90, zorder=3.2))
    draw_car(7.10, lane_ys[2], fc=TEAL, ec="#115E59")
    draw_car(6.80, lane_ys[2], fc=TEAL, ec="#115E59")
    draw_car(7.10, lane_ys[0], fc=TEAL, ec="#115E59")
    ax.plot([7.28, 7.28], [ry_bot - 0.06, ry_top + 0.06], color=TEAL, lw=2.0, zorder=6)
    ax.text(6.81, 5.83, "100 m Det.", ha="center", va="bottom",
            fontsize=6.6, fontweight="bold", color=TEAL, zorder=5)
    ax.text(6.81, 4.78, "Queues $\\mathbf{q}_r^{\\mathrm{det}}(s)$", ha="center", va="top",
            fontsize=6.2, color=TEAL, zorder=5)

    # 1d. Downstream Intersection B box
    intB = FancyBboxPatch((7.30, 4.82), 0.86, 0.94,
                          boxstyle="round,pad=0.0,rounding_size=0.06",
                          facecolor="#CCFBF1", edgecolor=TEAL, linewidth=1.15, zorder=4)
    ax.add_patch(intB)
    draw_signal_icon(7.73, 5.29, active="amber", zorder=6)
    ax.text(7.73, 5.84, "Downstream B", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color=TEAL, zorder=5)
    ax.text(7.73, 4.75, "Sampled at $s$", ha="center", va="top",
            fontsize=6.3, fontweight="bold", color=TEAL, zorder=5)

    # 1e. Downstream compact report packet card
    pkt = FancyBboxPatch((8.38, 4.72), 1.92, 1.14,
                         boxstyle="round,pad=0.0,rounding_size=0.07",
                         facecolor="white", edgecolor=TEAL, linewidth=0.9, zorder=4)
    ax.add_patch(pkt)
    ax.text(9.34, 5.71, "Report Packet $M_r(s)$", ha="center", va="top",
            fontsize=7.0, fontweight="bold", color=TEAL, zorder=5)
    ax.text(9.34, 5.46,
            "Exit count $D_r(s)$\n"
            "Phase $p_B(s)$, time $\\ell_B(s)$\n"
            "100 m queues $\\mathbf{q}_r^{\\mathrm{det}}(s)$",
            ha="center", va="top", fontsize=6.4, color=SLATE, linespacing=1.32, zorder=5)
    ortho_arrow([(8.16, 5.29), (8.38, 5.29)], color=TEAL, lw=1.05, zorder=6)

    # =========================================================================
    # LAYER 2 (MIDDLE RIGHT): CAUSAL DELAY CHANNEL
    # =========================================================================
    draw_card(6.35, 2.26, 4.10, 1.76,
              "Layer 2: Causal Delay Channel",
              header_bg=AMBER, border_c=AMBER, body_bg=AMBER_BG)

    # Mini causal timeline inside Layer 2
    ty = 3.38
    ax.plot([6.65, 10.12], [ty, ty], color=AMBER, lw=1.1, zorder=4)
    ax.annotate("", xy=(10.22, ty), xytext=(10.05, ty),
                arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.1), zorder=4)
    for tx, tlbl in [(6.78, "$s$"), (7.65, "$u$"), (8.75, "$r_{\\mathrm{arr}}$"), (9.80, "$t$")]:
        ax.add_patch(Circle((tx, ty), 0.055, facecolor="white", edgecolor=AMBER, lw=1.1, zorder=5))
        ax.text(tx, ty + 0.10, tlbl, ha="center", va="bottom", fontsize=6.7, color="#78350F", zorder=5)
    # Age bracket between s and t
    ax.plot([6.78, 6.78, 9.80, 9.80], [ty - 0.10, ty - 0.17, ty - 0.17, ty - 0.10],
            color="#92400E", lw=0.8, zorder=4)
    ax.text(8.29, ty - 0.21, "Message Age $\\Delta = t - s$",
            ha="center", va="top", fontsize=6.4, fontweight="bold", color="#92400E", zorder=5)

    ax.text(8.40, 2.86,
            "• Fixed $D \\in \\{0, 5, 10, 30\\}$ s or random out-of-order $R_{0,10}$\n"
            "• Stale-overwrite guard: discard packet if $s < s_{\\mathrm{cached}}$",
            ha="center", va="top", fontsize=6.45, color=SLATE, linespacing=1.42, zorder=5)

    # Orthogonal arrow from Downstream Packet -> Layer 2
    ortho_arrow([(9.34, 4.72), (9.34, 4.02)], color=AMBER, lw=1.2)
    ax.text(9.45, 4.24, "Transmit $M_r$", ha="left", va="center",
            fontsize=6.4, color=AMBER, fontweight="bold")

    # =========================================================================
    # LAYER 3 (MIDDLE LEFT): SHARED CREST CONSERVATION ESTIMATOR
    # =========================================================================
    draw_card(0.88, 2.26, 4.78, 1.76,
              "Layer 3: Shared CReST Conservation Estimator",
              header_bg=INDIGO, border_c=INDIGO, body_bg=INDIGO_BG, lw=1.1)

    # Highlighted equation box inside Layer 3
    eq_box = FancyBboxPatch(
        (1.04, 3.16), 4.46, 0.46,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor="white", edgecolor="#818CF8", linewidth=0.8, zorder=4
    )
    ax.add_patch(eq_box)
    ax.text(3.27, 3.39,
            "$\\hat{N}_r(t) = \\mathrm{clip}(A_r(t) - D_r(s) - \\Delta\\hat{D}_{\\mathrm{GRU}}(s \\to t),\\ 0,\\ A_r(t) - D_r(s))$",
            ha="center", va="center", fontsize=6.7, color="#1E1B4B", zorder=5)

    # Two concise sub-badges inside Layer 3
    sub1 = FancyBboxPatch((1.04, 2.40), 2.16, 0.62,
                          boxstyle="round,pad=0.0,rounding_size=0.06",
                          facecolor="white", edgecolor="#C7D2FE", linewidth=0.75, zorder=4)
    ax.add_patch(sub1)
    ax.text(2.12, 2.86, "16-Unit Phase-Aware GRU", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=INDIGO, zorder=5)
    ax.text(2.12, 2.59, "1,937 params · Frozen NY weights", ha="center", va="center",
            fontsize=6.1, color=SLATE, zorder=5)

    sub2 = FancyBboxPatch((3.34, 2.40), 2.16, 0.62,
                          boxstyle="round,pad=0.0,rounding_size=0.06",
                          facecolor="white", edgecolor="#C7D2FE", linewidth=0.75, zorder=4)
    ax.add_patch(sub2)
    ax.text(4.42, 2.86, "Zero-Shot Cross-City Transfer", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=INDIGO, zorder=5)
    ax.text(4.42, 2.59, "300–800 m links · MAE $-$41% to $-$70%", ha="center", va="center",
            fontsize=6.1, color=SLATE, zorder=5)

    # Orthogonal arrow: Layer 2 -> Layer 3 (delayed message)
    ortho_arrow([(6.35, 3.14), (5.66, 3.14)], color=AMBER, lw=1.25)
    ax.text(6.005, 3.28, "Delayed", ha="center", va="bottom",
            fontsize=6.2, fontweight="bold", color=AMBER)
    ax.text(6.005, 3.02, "$D_r(s), \\Delta$", ha="center", va="top",
            fontsize=6.2, color=AMBER)

    # Orthogonal arrow: Exact A_r(t) from A's exit counter -> Layer 3
    ortho_arrow([(2.56, 4.82), (2.56, 4.02)], color=BLUE, lw=1.2)
    ax.text(2.68, 4.24, "Exact $A_r(t)$", ha="left", va="center",
            fontsize=6.5, fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=6)

    # =========================================================================
    # LAYER 4 (BOTTOM): DUAL-TRACK ZERO-RL DECISION LAYER
    # =========================================================================
    layer4_bg = FancyBboxPatch(
        (0.75, 0.08), 9.72, 1.72,
        boxstyle="round,pad=0.0,rounding_size=0.10",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.85, linestyle="--", zorder=0
    )
    ax.add_patch(layer4_bg)
    # Centered pill between the two vertical T-bus arrows so there is zero overlap
    ax.text(5.58, 1.72, "LAYER 4  Dual-Track Zero-RL Controllers ($H = 35$ s, CPU-only, Zero Seed Variance)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.16", fc="#E2E8F0", ec="#94A3B8", lw=0.6), zorder=6)

    # Track A card
    draw_card(0.88, 0.18, 4.62, 1.36,
              "Track A: Independent CReST v2",
              header_bg=TEAL, border_c=TEAL, body_bg="white")
    ax.text(1.04, 1.12,
            "• 35 s rollout: local $(q + q_{\\mathrm{run}})$ + future departure GRU $\\hat{d}_r$\n"
            "• Smooth occupancy discount: $\\max(0,\\ 1 - 1.5\\,\\hat{N}_r(h)/K_r)$\n"
            "• Local 20 m blocked-entrance guard ($0.1\\times$) + 120 s fairness",
            ha="left", va="top", fontsize=6.35, color=SLATE, linespacing=1.40, zorder=5)

    # Track B card
    draw_card(5.75, 0.18, 4.62, 1.36,
              "Track B: Plug-in Pressure",
              header_bg=NAVY, border_c=NAVY, body_bg="white")
    ax.text(5.91, 1.12,
            "• Plug-in upgrade to Advanced-MP: replaces queue by $26.67\\,\\hat{N}_r(t)/K_r$\n"
            "• Length-invariant across 300–800 m links without retuning\n"
            "• 100 m moving-platoon hold gated by 20 m blocked guard ($0.1\\times$)",
            ha="left", va="top", fontsize=6.35, color=SLATE, linespacing=1.40, zorder=5)

    # Orthogonal T-bus from Layer 3 -> Track A & Track B (clear of centered Layer 4 pill)
    bus_y = 2.00
    ax.plot([3.27, 3.27], [2.26, bus_y], color=INDIGO, lw=1.25, zorder=5)
    ax.plot([2.25, 8.95], [bus_y, bus_y], color=INDIGO, lw=1.25, zorder=5)
    ortho_arrow([(2.25, bus_y), (2.25, 1.54)], color=INDIGO, lw=1.25, zorder=5)
    ortho_arrow([(8.95, bus_y), (8.95, 1.54)], color=INDIGO, lw=1.25, zorder=5)
    ax.text(5.65, bus_y + 0.04, "Estimated occupancy $\\hat{N}_r(t)/K_r$  (+ 35 s $\\hat{d}_r$)",
            ha="center", va="bottom", fontsize=6.45, fontweight="bold", color=INDIGO,
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.95), zorder=6)

    # Left margin vertical zero-delay local bus: Layer 1 -> Layer 4 (feeds both tracks)
    bus_x = 0.42
    ax.add_patch(Circle((0.99, 4.46), 0.045, facecolor=BLUE, edgecolor="none", zorder=6))
    ax.plot([0.99, bus_x, bus_x], [4.46, 4.46, 0.86], color=BLUE, lw=1.15, ls="--", zorder=4)
    ortho_arrow([(bus_x, 0.86), (0.75, 0.86)], color=BLUE, lw=1.15, ls="--", zorder=5)
    ax.text(bus_x - 0.14, 2.75, "Local zero-delay ($q, q_{\\mathrm{run}}, b_r^{\\mathrm{ent}}$) $\\to$ Tracks A & B",
            ha="center", va="center", rotation=90, fontsize=6.25, fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92), zorder=6)

    fig.tight_layout(pad=0.08)
    fig.savefig(OUT_DIR / "fig1_framework.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_framework.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig2_harm_and_mae():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.55))

    # Panel (a): Exp 004 Counterfactual Harm Rate
    states = ["Growing\n($\\Delta q \\geq +2$)", "Stable\n($|\\Delta q| < 2$)", "Clearing\n($\\Delta q \\leq -2$)"]
    harm_rates = [14.86, 20.50, 69.71]
    ci_low = [14.86 - 5.56, 20.50 - 11.55, 69.71 - 58.19]
    ci_high = [24.16 - 14.86, 29.45 - 20.50, 81.22 - 69.71]
    colors = ["#64748b", "#3b82f6", "#dc2626"]

    x = np.arange(len(states))
    bars = ax1.bar(x, harm_rates, width=0.52, color=colors, edgecolor="#1e293b", linewidth=0.7,
                   yerr=[ci_low, ci_high], capsize=3.5, error_kw={"elinewidth": 0.9, "ecolor": "#1e293b"})
    for b, val in zip(bars, harm_rates):
        ax1.text(b.get_x() + b.get_width() / 2, val + 13.0, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(states)
    ax1.set_ylabel("Harmful Disagreement Rate (%)")
    ax1.set_ylim(0, 96)
    ax1.set_title("(a) Paired-Replay Harm by Downstream State")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Zero-Shot Cross-City Vehicle Count MAE
    cities = ["Jinan\n(400–800 m)", "Hangzhou\n(600–800 m)", "Synth. 4x4\n(300 m)", "NY_double\n(300 m)"]
    stale_mae = [0.955, 0.569, 0.548, 0.335]
    linear_mae = [0.844, 0.475, 0.404, 0.252]
    crest_mae = [0.406, 0.334, 0.178, 0.099]
    red_pct = [57, 41, 68, 70]

    x2 = np.arange(len(cities))
    w = 0.25
    b1 = ax2.bar(x2 - w, stale_mae, width=w, label="Stale Cache Baseline", color="#94a3b8", edgecolor="#1e293b", linewidth=0.7)
    b2 = ax2.bar(x2, linear_mae, width=w, label="Linear Conservation (No ML)", color="#38bdf8", edgecolor="#1e293b", linewidth=0.7)
    b3 = ax2.bar(x2 + w, crest_mae, width=w, label="CReST GRU (Zero-Shot)", color="#2563eb", edgecolor="#1e293b", linewidth=0.7)
    for i in range(len(cities)):
        ax2.text(x2[i] + w + 0.035, crest_mae[i] + 0.025, f"-{red_pct[i]}%",
                 ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1d4ed8")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cities)
    ax2.set_ylabel("Link Vehicle-Count MAE (vehicles)")
    ax2.set_ylim(0, 1.18)
    ax2.set_title("(b) Zero-Shot Cross-City Estimation Error")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", loc="upper right", fontsize=6.7)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.8)
    fig.savefig(OUT_DIR / "fig2_mae_and_harm.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_mae_and_harm.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def load_series(csv_path, city, method, delays):
    vals = {}
    sds = {}
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("city") == city and r.get("method") == method and r.get("delay") in delays:
                vals[r["delay"]] = float(r["completed"])
                sds[r["delay"]] = float(r.get("seed_sd", 0.0) or 0.0)
    return [vals[d] for d in delays], [sds[d] for d in delays]


def make_fig3_delay_robustness():
    delays = ["D0", "D5", "D10", "D30", "R0_10"]
    x_labels = ["D0", "D5", "D10", "D30", "R0_10"]
    x = np.arange(len(delays))

    p20 = MP_ROOT / "results/experiment_020/platoon_crest_v2/cross_city_10method_comparison.csv"
    p21 = MP_ROOT / "results/experiment_021/delay_aware_marl_v1/cross_city_comparison.csv"
    p22 = MP_ROOT / "results/experiment_022/cross_city_2024_comparison.csv"

    series_spec = [
        ("Track B (Plug-in, Ours)", p20, "crest_adv_mp_s2", "#dc2626", "o", "-", 2.0),
        ("Track A (CReST v2, Ours)", p20, "v2_platoon_b15", "#16a34a", "s", "-", 1.8),
        ("DA_AdvCoLight_Syn (35s MARL)", p21, "DA_AdvCoLight_Syn", "#2563eb", "^", "--", 1.5),
        ("Advanced-MP (ICML 2022)", p20, "advanced_mp", "#111827", "D", "-.", 1.5),
        ("DelayLight_NY (35s NY RL)", p21, "DelayLight_NY", "#d97706", "v", ":", 1.5),
        ("DA_DuaLight (AAMAS 2024 RL)", p22, "DA_DuaLight", "#7c3aed", "P", ":", 1.4),
        ("B2 (Local Only)", p20, "B2", "#64748b", "x", "--", 1.2),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), sharey=False)
    for ax, city, title in [
        (axes[0], "NY_double", "(a) NY_double (196 Intersections, 10,661 Trips)"),
        (axes[1], "NY_triple", "(b) NY_triple (196 Intersections, 15,841 Trips)"),
    ]:
        for label, path, method, color, marker, ls, lw in series_spec:
            ys, sds = load_series(path, city, method, delays)
            ax.plot(x, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=4.5)
            if any(s > 0 for s in sds):
                y_arr, sd_arr = np.array(ys), np.array(sds)
                ax.fill_between(x, y_arr - sd_arr, y_arr + sd_arr, color=color, alpha=0.10, linewidth=0)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Neighbor Communication Delay Condition")
        ax.set_ylabel("Completed Trips (1 h)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True,
               facecolor="white", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.14, 1, 1], pad=0.7)
    fig.savefig(OUT_DIR / "fig3_delay_robustness.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_delay_robustness.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_framework()
    make_fig2_harm_and_mae()
    make_fig3_delay_robustness()
    print("Generated all 3 vector PDF figures successfully in", OUT_DIR)
