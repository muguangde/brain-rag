"""
Chart generation for the information thermodynamics module.
Produces 5 publication-quality figures saved to charts/.

Chart 1 — Vitality decay curves          (forgetting mechanism)
Chart 2 — Gibbs free energy landscape    (G = H − T·S contour)
Chart 3 — Partition distribution          (before / after Brain-Pulse)
Chart 4 — Knowledge activity scatter     (visits × likes, colored by partition)
Chart 5 — Vitality score distribution    (violin plot by partition)
"""

import math
import os
import time
from typing import List

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# ── Font setup ─────────────────────────────────────────────────────────────────
matplotlib.rcParams["font.family"] = ["PingFang HK", "Arial Unicode MS", "sans-serif"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 150

CHART_DIR = os.path.join(os.path.dirname(__file__), "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
C_HOT   = "#E8524A"
C_WARM  = "#F5A623"
C_COLD  = "#4A90D9"
C_GRID  = "#E8E8E8"


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 1 — Vitality decay curves
# ═══════════════════════════════════════════════════════════════════════════════
def chart_decay_curves(config) -> str:
    """
    Shows how vitality_score decays over time for four representative
    knowledge profiles.  Illustrates the 'forgetting mechanism' (2.2.1.2):
        ΔG_forgetting = ΔH − T·ΔS,  ΔH < 0 dominates → ΔG < 0 (self-forgets)
    """
    days = np.linspace(0, 180, 500)
    DAY  = 86400
    now  = int(time.time())

    profiles = [
        ("重度活跃  (访问800, 点赞40)",  800, 40, 0,  C_HOT,  "-"),
        ("中等使用  (访问150, 点赞10)",  150, 10, 0,  C_WARM, "-"),
        ("轻度使用  (访问30,  点赞1)",    30,  1, 0,  C_COLD, "--"),
        ("历史档案  (访问5,   点赞0)",     5,  0, 0,  "#9B9B9B", ":"),
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    w_v, w_l = config.w_visit, config.w_like
    decay    = config.decay_factor
    T        = config.T
    scale    = config.normalization_scale

    for label, visits, likes, dislikes, color, ls in profiles:
        net_pos  = max(0, likes - dislikes)
        s_eff    = w_v * math.log1p(visits) + w_l * math.log1p(net_pos)
        scores   = [1.0 - math.exp(-T * s_eff * (decay ** d) / scale) for d in days]
        ax.plot(days, scores, color=color, linestyle=ls, linewidth=2.2, label=label)

    # Partition threshold bands
    ax.axhspan(0.72, 1.0,  alpha=0.08, color=C_HOT,  label="_hot region")
    ax.axhspan(0.20, 0.72, alpha=0.08, color=C_WARM, label="_warm region")
    ax.axhspan(0.0,  0.20, alpha=0.08, color=C_COLD, label="_cold region")

    ax.axhline(0.72, color=C_HOT,  linewidth=0.9, linestyle="--", alpha=0.7)
    ax.axhline(0.20, color=C_COLD, linewidth=0.9, linestyle="--", alpha=0.7)

    ax.text(183, 0.86, "HOT",  color=C_HOT,  fontsize=9, va="center")
    ax.text(183, 0.46, "WARM", color=C_WARM, fontsize=9, va="center")
    ax.text(183, 0.10, "COLD", color=C_COLD, fontsize=9, va="center")

    ax.set_xlabel("距最后访问天数 (days since last active)", fontsize=11)
    ax.set_ylabel("活力值 V_score", fontsize=11)
    ax.set_title("图1  活力值时间衰减曲线\n(遗忘机制: ΔG < 0, 焓减主导)", fontsize=12, pad=12)
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8)
    ax.set_facecolor("#FAFAFA")
    fig.tight_layout()

    path = os.path.join(CHART_DIR, "chart1_decay_curves.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 2 — Gibbs free energy landscape G = H − T·S
# ═══════════════════════════════════════════════════════════════════════════════
def chart_gibbs_landscape(config, chunks) -> str:
    """
    2-D contour of G = H − T·S plotted on the CORRECT axes:

        X-axis: S (信息熵 / disorder) — HIGH = raw messy data, LOW = structured knowledge.
                Patent: "原始数据信息熵值高; 抽象知识信息熵值低"
                Chunks plotted at S = S_max * exp(−order_proxy):
                  more visits/likes → higher order_proxy → lower S (more ordered).

        Y-axis: H (维持成本) — HIGH = expensive to maintain (stale, large index overhead).
                Proxy: H = H_base / time_decay  (H grows as knowledge ages without access).

    Thermodynamic regions:
        HOT  → bottom-left  (low S, manageable H) — well-organised, efficiently cached.
        COLD → bottom-right (low H via compression, high S/disorder after archiving).
        WARM → middle region, transitional state.

    Both HOT and COLD can have low G but via different mechanisms:
        HOT:  low H (efficient cache) + low S (ordered) → G = small − T·small
        COLD: very low H (compressed archive) + higher S → G = tiny − T·bigger → still low
    """
    T     = config.T
    scale = config.normalization_scale

    # Axis ranges:
    # S ∈ [0, S_max]: entropy/disorder.  S_max = 12 (raw unprocessed chunks).
    # H ∈ [0, H_max]: maintenance cost.  H_max = 8 (heavily stale knowledge).
    S_max, H_max = 12.0, 8.0
    s_vals = np.linspace(0, S_max, 300)
    h_vals = np.linspace(0, H_max, 300)
    Sg, Hg = np.meshgrid(s_vals, h_vals)

    G = Hg - T * Sg   # Gibbs free energy

    fig, ax = plt.subplots(figsize=(9, 6))

    cf   = ax.contourf(Sg, Hg, G, levels=40, cmap="RdYlBu_r", alpha=0.85)
    cs   = ax.contour( Sg, Hg, G, levels=15, colors="white", linewidths=0.4, alpha=0.5)
    cbar = fig.colorbar(cf, ax=ax, label="G = H − T·S  (蓝色=低G=稳定态)")
    ax.clabel(cs, fmt="%.1f", fontsize=7, colors="white")

    # Annotate the three thermodynamic regions
    ax.text(1.5,  1.0, "HOT\n(低熵·低成本\n知识被充分使用)",
            color="white", fontsize=8, ha="center", va="center",
            bbox=dict(boxstyle="round", facecolor=C_HOT, alpha=0.75))
    ax.text(10.0, 1.0, "COLD\n(高熵·低成本\n压缩归档)",
            color="white", fontsize=8, ha="center", va="center",
            bbox=dict(boxstyle="round", facecolor=C_COLD, alpha=0.75))
    ax.text(6.0,  6.5, "WARM\n(中等状态)",
            color="white", fontsize=8, ha="center", va="center",
            bbox=dict(boxstyle="round", facecolor=C_WARM, alpha=0.75))

    # Overlay actual chunks with CORRECT S and H:
    #   order_proxy = w_v·log1p(visits) + w_l·log1p(likes) - w_d·log1p(dislikes)
    #   S_chunk = S_max · exp(−order_proxy / scale)   [more ordered → lower S]
    #   H_chunk = H_max · (1 − time_decay)            [H grows with disuse]
    now = int(time.time())
    DAY = 86400
    colors_map = {"hot": C_HOT, "warm": C_WARM, "cold": C_COLD}
    plotted: dict = {"hot": False, "warm": False, "cold": False}

    for c in chunks:
        days_el     = max(0.0, (now - c.last_active_ts) / DAY)
        order_proxy = (
            config.w_visit   * math.log1p(c.visit_count)
            + config.w_like  * math.log1p(c.like_count)
            - config.w_dislike * math.log1p(c.dislike_count)
        )
        order_proxy = max(0.0, order_proxy)
        s_chunk = S_max * math.exp(-order_proxy / scale)        # low S = well-organised
        h_chunk = H_max * (1.0 - config.decay_factor ** days_el)  # H grows with age
        pname   = c.partition.value
        label   = pname.upper() if not plotted[pname] else "_"
        ax.scatter(s_chunk, h_chunk, color=colors_map[pname], s=45, zorder=5,
                   edgecolors="white", linewidths=0.6, label=label)
        plotted[pname] = True

    ax.set_xlabel("S  信息熵·无序度  (← 有序/结构化    无序/原始数据 →)", fontsize=10)
    ax.set_ylabel("H  维持成本  (↑ 久未访问·成本高)", fontsize=10)
    ax.set_title("图2  信息吉布斯自由能景观  G = H − T·S\n"
                 "专利定义：S=无序度(高=差)，H=维持成本；系统趋向低G稳定态",
                 fontsize=12, pad=12)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.set_facecolor("#FAFAFA")
    fig.tight_layout()

    path = os.path.join(CHART_DIR, "chart2_gibbs_landscape.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 3 — Partition distribution before / after Brain-Pulse
# ═══════════════════════════════════════════════════════════════════════════════
def chart_partition_comparison(before: dict, after: dict, migration: dict) -> str:
    """
    Grouped bar chart showing chunk counts per partition before and after
    Brain-Pulse, plus a migration summary annotation.
    """
    partitions = ["HOT", "WARM", "COLD"]
    b_vals = [before.get(p.lower(), 0) for p in partitions]
    a_vals = [after.get(p.lower(),  0) for p in partitions]

    x     = np.arange(len(partitions))
    width = 0.35
    colors_before = [C_HOT, C_WARM, C_COLD]
    colors_after  = [C_HOT, C_WARM, C_COLD]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_b = ax.bar(x - width/2, b_vals, width, color=colors_before, alpha=0.55,
                    edgecolor="white", linewidth=1.2, label="Brain-Pulse 前")
    bars_a = ax.bar(x + width/2, a_vals, width, color=colors_after,  alpha=0.95,
                    edgecolor="white", linewidth=1.2, label="Brain-Pulse 后")

    for bar in [*bars_b, *bars_a]:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.3, str(int(h)),
                ha="center", va="bottom", fontsize=10)

    # Migration annotation box
    ann = (f"迁移摘要:\n"
           f"↑ 晋升至 HOT: {migration.get('promoted', 0)} 个\n"
           f"↓ 降级至 WARM: {migration.get('demoted_to_warm', 0)} 个\n"
           f"↓ 降级至 COLD: {migration.get('demoted_to_cold', 0)} 个")
    ax.text(0.97, 0.97, ann, transform=ax.transAxes,
            fontsize=9, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF9E6", edgecolor="#F5A623", alpha=0.9))

    ax.set_xticks(x)
    ax.set_xticklabels(partitions, fontsize=12)
    ax.set_ylabel("知识分片数量 (chunks)", fontsize=11)
    ax.set_title("图3  Brain-Pulse 前后分区分布对比\n(记忆重组: 高活跃知识晋升, 低活跃知识降级)", fontsize=12, pad=12)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8)
    ax.set_facecolor("#FAFAFA")
    ax.set_ylim(0, max(max(b_vals), max(a_vals)) * 1.35)
    fig.tight_layout()

    path = os.path.join(CHART_DIR, "chart3_partition_comparison.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 4 — Knowledge activity scatter (visits × vitality, colored by partition)
# ═══════════════════════════════════════════════════════════════════════════════
def chart_activity_scatter(chunks) -> str:
    """
    Scatter plot: X = visit_count (log), Y = vitality_score, size = like_count.
    Colour encodes partition.  Reveals clustering by usage intensity.
    """
    colors_map = {"hot": C_HOT, "warm": C_WARM, "cold": C_COLD}
    fig, ax    = plt.subplots(figsize=(9, 6))

    for pname in ["cold", "warm", "hot"]:
        grp = [c for c in chunks if c.partition.value == pname]
        if not grp:
            continue
        xs   = [math.log1p(c.visit_count) for c in grp]
        ys   = [c.vitality_score for c in grp]
        sz   = [max(30, c.like_count * 6) for c in grp]
        ax.scatter(xs, ys,
                   s=sz, color=colors_map[pname], alpha=0.80,
                   edgecolors="white", linewidths=0.8,
                   label=pname.upper(), zorder={"hot":5,"warm":4,"cold":3}[pname])

    # Horizontal partition bands
    ax.axhspan(0.72, 1.0,  alpha=0.06, color=C_HOT)
    ax.axhspan(0.20, 0.72, alpha=0.06, color=C_WARM)
    ax.axhspan(0.0,  0.20, alpha=0.06, color=C_COLD)
    ax.axhline(0.72, color=C_HOT,  linewidth=1, linestyle="--", alpha=0.6)
    ax.axhline(0.20, color=C_COLD, linewidth=1, linestyle="--", alpha=0.6)

    # X-axis tick labels back to original scale
    xticks = [0, 1, 2, 3, 4, 5, 6, 7]
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(int(math.expm1(x))) for x in xticks], fontsize=9)

    ax.set_xlabel("累计访问次数 visit_count  (对数变换)", fontsize=11)
    ax.set_ylabel("活力值 V_score", fontsize=11)
    ax.set_title("图4  知识活跃度散点图\n(气泡大小 = 点赞数; 颜色 = 所在分区)", fontsize=12, pad=12)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.grid(color=C_GRID, linewidth=0.8)
    ax.set_facecolor("#FAFAFA")

    # Size legend
    for likes, label in [(5, "likes=5"), (15, "likes=15"), (40, "likes=40")]:
        ax.scatter([], [], s=likes*6, color="#888", alpha=0.7, label=label)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    path = os.path.join(CHART_DIR, "chart4_activity_scatter.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 5 — Vitality distribution + Shannon entropy proxy by partition
# ═══════════════════════════════════════════════════════════════════════════════
def chart_entropy_distribution(chunks) -> str:
    """
    Left panel:  violin plot of vitality_score per partition
    Right panel: bar chart of Shannon entropy proxy H_s = −Σ p·log(p)
                 where p is the normalised vitality distribution per partition.
    Shows how Brain-Pulse drives entropy reduction within each partition.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # --- Left: violin ---
    data_by_part = {}
    for p in ["hot", "warm", "cold"]:
        vals = [c.vitality_score for c in chunks if c.partition.value == p]
        data_by_part[p] = vals if vals else [0]

    parts  = ["hot", "warm", "cold"]
    colors = [C_HOT, C_WARM, C_COLD]
    labels = ["HOT", "WARM", "COLD"]
    vp = ax1.violinplot([data_by_part[p] for p in parts],
                        positions=[1, 2, 3], showmedians=True, showextrema=True)
    for i, (body, color) in enumerate(zip(vp["bodies"], colors)):
        body.set_facecolor(color)
        body.set_alpha(0.75)
    vp["cmedians"].set_color("white")
    vp["cmedians"].set_linewidth(2)
    for part_name in ["cbars", "cmins", "cmaxes"]:
        vp[part_name].set_color("#555")

    ax1.set_xticks([1, 2, 3])
    ax1.set_xticklabels(labels, fontsize=11)
    ax1.set_ylabel("活力值 V_score 分布", fontsize=11)
    ax1.set_title("活力值分布 (Brain-Pulse 后)\n中线 = 中位数", fontsize=11)
    ax1.axhline(0.72, color=C_HOT,  linewidth=1, linestyle="--", alpha=0.6)
    ax1.axhline(0.20, color=C_COLD, linewidth=1, linestyle="--", alpha=0.6)
    ax1.grid(axis="y", color=C_GRID, linewidth=0.8)
    ax1.set_facecolor("#FAFAFA")

    # --- Right: Shannon entropy proxy ---
    # H_s(partition) = -sum(p_i * log(p_i)) where p_i = v_i / sum(v)
    # Lower H_s → more concentrated (ordered) → entropy-reduced partition
    def shannon(vals):
        arr = np.array(vals, dtype=float)
        arr = arr[arr > 0]
        if len(arr) < 2:
            return 0.0
        arr = arr / arr.sum()
        return float(-np.sum(arr * np.log(arr + 1e-12)))

    entropies = [shannon(data_by_part[p]) for p in parts]
    bars = ax2.bar(labels, entropies, color=colors, alpha=0.85,
                   edgecolor="white", linewidth=1.5)
    for bar, h in zip(bars, entropies):
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=10)

    ax2.set_ylabel("香农熵 H_s = −Σ p·log(p)", fontsize=11)
    ax2.set_title("各分区活力值香农熵\n(熵越低 → 分区内知识有序度越高)", fontsize=11)
    ax2.grid(axis="y", color=C_GRID, linewidth=0.8)
    ax2.set_facecolor("#FAFAFA")

    fig.suptitle("图5  分区内信息有序度分析 (信息热力学熵减过程验证)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "chart5_entropy_distribution.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
