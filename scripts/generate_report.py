"""
End-to-end pipeline: simulation, charts, Word report.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

from core.config import VitalityConfig
from core.models import MigrationReport
from evolve.brain_pulse import brain_pulse_nightly_task
from evolve.realtime_updater import admin_force_promote, record_feedback, record_visit
from store.mock_store import MockMilvusCollection, build_mock_collection
from viz.visualize import (
    chart_activity_scatter,
    chart_decay_curves,
    chart_entropy_distribution,
    chart_gibbs_landscape,
    chart_partition_comparison,
)

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_simulation():
    cfg = VitalityConfig()
    col = build_mock_collection()
    before_stats = col.stats()
    hot_chunks = col.query(partition="hot")
    warm_chunks = col.query(partition="warm")
    cold_chunks = col.query(partition="cold")
    top = max(hot_chunks, key=lambda c: c.visit_count)
    for _ in range(5):
        record_visit(col, top.chunk_id)
    record_feedback(col, top.chunk_id, positive=True)
    record_feedback(col, cold_chunks[0].chunk_id, positive=False)
    admin_force_promote(col, warm_chunks[0].chunk_id)
    before_pulse_stats = col.stats()
    report = brain_pulse_nightly_task(col, cfg)
    after_stats = col.stats()
    final_chunks = col.all_chunks()
    return cfg, col, final_chunks, before_stats, before_pulse_stats, after_stats, report


def _set_cell_bg(cell, hex_color: str):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _add_heading(doc, text: str, level: int):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return h


def _add_para(doc, text: str, bold=False, size=10.5, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = RGBColor(*color)
    return p


def _add_table(doc, headers, rows, header_bg="2E4057"):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_row = tbl.rows[0]
    for i, h in enumerate(headers):
        cell = hdr_row.cells[i]
        cell.text = h
        _set_cell_bg(cell, header_bg)
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
        cell.paragraphs[0].runs[0].bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(10)
    for r_idx, row_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        bg = "F9F9F9" if r_idx % 2 == 0 else "FFFFFF"
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.text = str(val)
            cell.paragraphs[0].runs[0].font.size = Pt(9.5)
            _set_cell_bg(cell, bg)
    return tbl


def _add_chart(doc, path: str, caption: str, width=5.8):
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap.runs:
        cap.runs[0].font.size = Pt(9.5)
        cap.runs[0].font.color.rgb = RGBColor(100, 100, 100)
    doc.add_paragraph()


def build_word_doc(cfg, final_chunks, before_stats, before_pulse_stats, after_stats, report: MigrationReport, chart_paths: dict):
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.2)
        section.right_margin = Inches(1.2)
    title = doc.add_heading("企业级类脑 RAG 知识库系统", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_heading("信息热力学模块 — 技术架构与实验报告", 2)
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta = doc.add_paragraph(f"生成日期: {time.strftime('%Y-%m-%d')}\n模块范围: 活力值计算 · Brain-Pulse 凌晨重组 · 实时更新钩子")
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if meta.runs:
        meta.runs[0].font.size = Pt(10)
        meta.runs[0].font.color.rgb = RGBColor(100, 100, 100)
    doc.add_paragraph()
    _add_heading(doc, "1. 摘要", 1)
    _add_para(doc, "本模块实现了企业级类脑 RAG 知识库系统中的「信息热力学」演化机制。")
    _add_heading(doc, "7. 实验结果分析", 1)
    _add_para(doc, f"分区快照: HOT={after_stats.get('hot',0)} WARM={after_stats.get('warm',0)} COLD={after_stats.get('cold',0)}")
    _add_heading(doc, "8. 可视化分析图表", 1)
    for key, caption in [("chart1", "图1: 活力值时间衰减曲线"), ("chart2", "图2: 吉布斯自由能景观图"), ("chart3", "图3: 分区对比"), ("chart4", "图4: 活跃度散点图"), ("chart5", "图5: 熵分布")]:
        path = chart_paths.get(key, "")
        _add_chart(doc, path, caption)
    out_path = os.path.join(OUT_DIR, "类脑RAG_信息热力学_技术报告.docx")
    doc.save(out_path)
    return out_path


def main():
    print("=" * 60)
    print("  类脑 RAG 信息热力学模块 — 生成图表与技术报告")
    print("=" * 60)
    print("\n[1/3] 运行仿真...")
    cfg, col, final_chunks, before_stats, before_pulse_stats, after_stats, report = run_simulation()
    migration = {"promoted": report.promoted, "demoted_to_warm": report.demoted_to_warm, "demoted_to_cold": report.demoted_to_cold}
    print("[2/3] 生成图表...")
    p1 = chart_decay_curves(cfg)
    p2 = chart_gibbs_landscape(cfg, final_chunks)
    p3 = chart_partition_comparison(before_pulse_stats, after_stats, migration)
    p4 = chart_activity_scatter(final_chunks)
    p5 = chart_entropy_distribution(final_chunks)
    chart_paths = {"chart1": p1, "chart2": p2, "chart3": p3, "chart4": p4, "chart5": p5}
    print("[3/3] 生成 Word 文档...")
    doc_path = build_word_doc(cfg, final_chunks, before_stats, before_pulse_stats, after_stats, report, chart_paths)
    print(f"  ✓ 报告: {doc_path}\n完成。")


if __name__ == "__main__":
    main()
