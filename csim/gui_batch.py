"""폴더 일괄 시뮬레이터 GUI."""
import os
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from . import env_check, reporting, roster, verdict
from .ai.advisor import generate_ai_feedback
from .ai.html_reports import export_class_and_student_reports
from .engine import DEFAULT_TIMEOUT, PROJECT_DIR, BatchSimulationEngine
from .gui_ai import AIAnalysisWindow
from .gui_common import BackgroundTask
from .plagiarism import PlagiarismAnalyzer
from .plant import (
    PLANT_MODE_AUTO,
    PLANT_MODE_LABELS,
    InvertedPendulumPlant,
)
from .plotting import configure_matplotlib_fonts

LOG_DIR = os.path.join(PROJECT_DIR, "logs")


class PlagiarismReportWindow:
    """템플릿 제외 학생 수정부 복사·유사도 검사 결과 팝업 창"""

    FILTER_MODES = [
        ("부분 유사 이상(기본)", 1),
        ("복사 의심 이상", 2),
        ("전체 쌍 보기", 0),
    ]

    def __init__(self, parent, pairs, syntax_errors, analyzer, initial_dir=""):
        self.parent = parent
        self.all_pairs = list(pairs)
        self.syntax_errors = list(syntax_errors)
        self.analyzer = analyzer
        self.initial_dir = initial_dir or os.getcwd()
        self.visible_pairs = []

        self.win = tk.Toplevel(parent)
        self.win.title("🔍 제출 파일 복사·유사도 검사 리포트 (템플릿 제외 학생 수정 영역 비교)")
        self.win.geometry("1260x760")
        self.win.minsize(1050, 620)

        self.filter_var = tk.StringVar(value=self.FILTER_MODES[0][0])
        self._build_ui()
        self._refresh_table()

    def _build_ui(self):
        top = ttk.Frame(self.win, padding=(10, 8))
        top.pack(fill=tk.X)

        ttk.Label(top, text="표시 필터:").pack(side=tk.LEFT, padx=(0, 6))
        for label, _ in self.FILTER_MODES:
            ttk.Radiobutton(
                top, text=label, variable=self.filter_var, value=label,
                command=self._refresh_table,
            ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            top, text="💾 유사도 리포트 CSV 저장", bg="#2E7D32", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self._export_csv,
        ).pack(side=tk.RIGHT, padx=4)

        n_c3 = sum(1 for p in self.all_pairs if p["severity"] == 3)
        n_c2 = sum(1 for p in self.all_pairs if p["severity"] == 2)
        n_c1 = sum(1 for p in self.all_pairs if p["severity"] == 1)
        err_msg = f" | 문법오류 제외: {len(self.syntax_errors)}개" if self.syntax_errors else ""
        self.lbl_summary = ttk.Label(
            self.win,
            text=f"📊 전체 비교 쌍: {len(self.all_pairs)}쌍 | 복사 확정: {n_c3}쌍 | 복사 의심: {n_c2}쌍 | 부분 유사(참고): {n_c1}쌍{err_msg}",
            font=("맑은 고딕", 9, "bold"), foreground="#880E4F", padding=(10, 2),
        )
        self.lbl_summary.pack(anchor=tk.W)

        pane = ttk.PanedWindow(self.win, orient=tk.VERTICAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=(4, 10))

        tbl_frame = ttk.LabelFrame(pane, text="비교 쌍 목록 (행을 클릭하면 하단에 파라미터 대조 및 Diff를 표시합니다)", padding=6)
        pane.add(tbl_frame, weight=3)

        cols = ("verdict", "cat", "file_a", "file_b", "exact", "edit_sim", "params", "origin", "remarks")
        self.tree = ttk.Treeview(tbl_frame, columns=cols, show="headings", height=12)
        specs = [
            ("verdict", "판정", 125, tk.CENTER),
            ("cat", "유형", 85, tk.CENTER),
            ("file_a", "파일 A", 210, tk.W),
            ("file_b", "파일 B", 210, tk.W),
            ("exact", "본문일치", 70, tk.CENTER),
            ("edit_sim", "수정부유사도", 95, tk.CENTER),
            ("params", "파라미터일치", 95, tk.CENTER),
            ("origin", "원본참고", 185, tk.W),
            ("remarks", "비고", 230, tk.W),
        ]
        for cid, title, w, anchor in specs:
            self.tree.heading(cid, text=title)
            self.tree.column(cid, width=w, anchor=anchor)

        vsb = ttk.Scrollbar(tbl_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(tbl_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        tbl_frame.grid_rowconfigure(0, weight=1)
        tbl_frame.grid_columnconfigure(0, weight=1)

        self.tree.tag_configure("sev3", background="#FFCDD2")
        self.tree.tag_configure("sev2", background="#FFE0B2")
        self.tree.tag_configure("sev1", background="#FFF9C4")
        self.tree.tag_configure("sev0", background="#FFFFFF")
        self.tree.bind("<<TreeviewSelect>>", self._on_select_pair)

        diff_frame = ttk.LabelFrame(pane, text="상세 파라미터 대조 및 학번·성명 제외 Unified Diff", padding=6)
        pane.add(diff_frame, weight=2)

        self.txt_diff = tk.Text(diff_frame, font=("Consolas", 9), bg="#FAFAFA", relief=tk.SUNKEN)
        d_vsb = ttk.Scrollbar(diff_frame, orient="vertical", command=self.txt_diff.yview)
        self.txt_diff.configure(yscrollcommand=d_vsb.set)
        self.txt_diff.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        d_vsb.pack(side=tk.RIGHT, fill=tk.Y)

    def _refresh_table(self):
        min_sev = dict(self.FILTER_MODES).get(self.filter_var.get(), 1)
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.visible_pairs = [p for p in self.all_pairs if p["severity"] >= min_sev]

        for idx, p in enumerate(self.visible_pairs):
            exact_str = "100%" if p["exact_body"] else ("공백무시" if p["ws_norm_body"] else "-")
            self.tree.insert(
                "", tk.END, iid=str(idx),
                values=(
                    p["verdict"], p["category_label"], p["file_a"], p["file_b"],
                    exact_str, f"{p['edit_sim']:.1f}%", p["param_str"],
                    p["origin_hint"], p["remarks"],
                ),
                tags=(f"sev{p['severity']}",),
            )

        self.txt_diff.delete("1.0", tk.END)
        if self.visible_pairs:
            self.tree.selection_set("0")
            self.txt_diff.insert(tk.END, self.analyzer.build_pair_diff_text(self.visible_pairs[0]))
        else:
            msg = "해당 필터 조건에 일치하는 유사/복사 의심 쌍이 없습니다."
            if self.syntax_errors:
                msg += "\n\n[문법 오류로 비교에서 제외된 파일]\n" + "\n".join(
                    f" - {e['rel_path']}: {e['reason']}" for e in self.syntax_errors
                )
            self.txt_diff.insert(tk.END, msg)

    def _on_select_pair(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        pair = self.visible_pairs[int(sel[0])]
        self.txt_diff.delete("1.0", tk.END)
        self.txt_diff.insert(tk.END, self.analyzer.build_pair_diff_text(pair))

    def _export_csv(self):
        if not self.visible_pairs and not self.all_pairs:
            messagebox.showwarning("데이터 없음", "저장할 유사도 검사 결과가 없습니다.")
            return
        targets = self.visible_pairs if self.visible_pairs else self.all_pairs
        default_name = f"복사유사도검사_리포트_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        filepath = filedialog.asksaveasfilename(
            title="복사·유사도 검사 결과 CSV 저장",
            initialdir=self.initial_dir,
            initialfile=default_name,
            defaultextension=".csv",
            filetypes=[("Excel CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if not filepath:
            return
        self.analyzer.save_csv(targets, filepath)
        messagebox.showinfo("저장 완료", f"총 {len(targets)}쌍의 검사 결과가 저장되었습니다:\n{filepath}")


class FolderBatchSimulatorGUI:
    """지정 폴더 내 모든 제어기 파일을 읽어 일괄 시뮬레이션·비교·애니메이션 시연하는 GUI"""

    SCENARIO_LABELS = {
        "S1": "S1: 초기 각도 복원 (θ₀=+15°, x_ref=0m)",
        "S2": "S2: 스텝 위치 추종 (θ₀=0°, x_ref=+0.5m)",
        "S3": "S3: 충격 외란 제거 (t=2.0s, +12N)",
    }

    def __init__(self, root, initial_folder=""):
        self.root = root
        self.root.title("폴더 일괄 제어기 시뮬레이터 - 도립 진자 다중 파일 자동 검증 및 시각화")
        self.root.geometry("1520x920")
        self.root.minsize(1280, 800)

        default_folder = initial_folder
        if not default_folder:
            candidate = os.path.join(PROJECT_DIR, "student")
            if os.path.isdir(candidate):
                default_folder = candidate

        self.folder_var = tk.StringVar(value=default_folder)
        self.recursive_var = tk.BooleanVar(value=False)
        self.sign_rescue_var = tk.BooleanVar(value=True)
        self.suppress_plot_var = tk.BooleanVar(value=True)
        self.duration_var = tk.DoubleVar(value=8.0)
        self.timeout_var = tk.DoubleVar(value=DEFAULT_TIMEOUT)
        self.workers_var = tk.IntVar(value=1)
        self.roster_var = tk.StringVar(value="")
        self.plant_mode_label_var = tk.StringVar(value=PLANT_MODE_LABELS[PLANT_MODE_AUTO])
        self.batch_task = None
        self.log_dir = LOG_DIR
        self.last_log_path = ""

        self.scenario_key_var = tk.StringVar(value="S1")
        self.anim_speed_var = tk.IntVar(value=3)

        self.engine = BatchSimulationEngine(dt=0.01, sim_duration=8.0)
        self.plagiarism_analyzer = PlagiarismAnalyzer()
        self.records = []
        self.plagiarism_pairs = []
        self.plagiarism_errors = []
        self._analyzed_folder = ""

        self.anim_running = False
        self.anim_seq_mode = False
        self.anim_after_id = None
        self.anim_rec_idx = 0
        self.anim_scen_key = "S1"
        self.anim_frame_idx = 0
        self.anim_seq_queue = []
        self.anim_seq_pos = 0

        self._build_ui()
        self._init_plots()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -----------------------------------------------------------------
    # UI 구성
    # -----------------------------------------------------------------
    def _build_ui(self):
        top_frame = ttk.LabelFrame(self.root, text="1. 폴더 선택 및 일괄 시뮬레이션 제어", padding=8)
        top_frame.pack(fill=tk.X, padx=8, pady=(8, 4))

        row1 = ttk.Frame(top_frame)
        row1.pack(fill=tk.X, pady=2)

        ttk.Label(row1, text="대상 폴더:").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(row1, textvariable=self.folder_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        tk.Button(
            row1, text="📂 폴더 선택...", bg="#1976D2", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.select_folder
        ).pack(side=tk.LEFT, padx=3)

        ttk.Checkbutton(row1, text="하위 폴더 포함", variable=self.recursive_var).pack(side=tk.LEFT, padx=6)

        self.btn_run_batch = tk.Button(
            row1, text="🚀 폴더 전체 일괄 시뮬레이션", bg="#6A1B9A", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.run_batch_simulation
        )
        self.btn_run_batch.pack(side=tk.LEFT, padx=3)

        self.btn_seq_anim = tk.Button(
            row1, text="🎬 순차 애니메이션 재생", bg="#D84315", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.start_sequential_animation
        )
        self.btn_seq_anim.pack(side=tk.LEFT, padx=3)

        self.btn_stop_anim = tk.Button(
            row1, text="⏹ 중지", bg="#455A64", fg="white",
            font=("맑은 고딕", 9, "bold"), state=tk.DISABLED, command=self.stop_all
        )
        self.btn_stop_anim.pack(side=tk.LEFT, padx=3)

        tk.Button(
            row1, text="💾 CSV 저장", bg="#2E7D32", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.export_csv
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            row1, text="📝 보고서 저장", bg="#4E342E", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.export_report
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            row1, text="🖼️ 그래프 PNG 저장", bg="#00695C", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.export_png
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            row1, text="🔍 복사/유사도 검사", bg="#AD1457", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.open_plagiarism_window
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            row1, text="AI 진단·최적화", bg="#1A237E", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.open_ai_window
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            row1, text="대시보드·1:1리포트", bg="#00838F", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.export_html_dashboard
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            row1, text="환경점검", bg="#37474F", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.open_env_check
        ).pack(side=tk.LEFT, padx=3)

        row2 = ttk.Frame(top_frame)
        row2.pack(fill=tk.X, pady=(4, 0))

        ttk.Checkbutton(
            row2, text="각도(θ) 부호 반전 자동 보정 허용", variable=self.sign_rescue_var
        ).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(
            row2, text="학생 파일 내 plt.show() 차단", variable=self.suppress_plot_var
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(
            row2, text="보안 가드: 항상 적용", foreground="#1B5E20", font=("맑은 고딕", 8, "bold")
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(row2, text="워커:").pack(side=tk.LEFT, padx=(2, 2))
        ttk.Spinbox(
            row2, from_=1, to=8, increment=1, textvariable=self.workers_var, width=3
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(row2, text="시뮬레이션 시간(s):").pack(side=tk.LEFT, padx=(6, 4))
        ttk.Spinbox(
            row2, from_=3.0, to=20.0, increment=1.0, textvariable=self.duration_var, width=5
        ).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(row2, text="파일당 제한시간(s):").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Spinbox(
            row2, from_=5.0, to=600.0, increment=5.0, textvariable=self.timeout_var, width=5
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(row2, text="플랜트:").pack(side=tk.LEFT, padx=(0, 4))
        self.plant_mode_combo = ttk.Combobox(
            row2, textvariable=self.plant_mode_label_var,
            values=list(PLANT_MODE_LABELS.values()), state="readonly", width=16,
        )
        self.plant_mode_combo.pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            row2, text="명단 CSV...", bg="#546E7A", fg="white",
            font=("맑은 고딕", 8, "bold"), command=self.select_roster_csv
        ).pack(side=tk.LEFT, padx=(0, 4))
        self.lbl_roster = ttk.Label(row2, text="명단: 미선택", foreground="#546E7A", font=("맑은 고딕", 8))
        self.lbl_roster.pack(side=tk.LEFT, padx=(0, 8))

        self.progress_bar = ttk.Progressbar(row2, orient=tk.HORIZONTAL, mode="determinate", length=180)
        self.progress_bar.pack(side=tk.LEFT, padx=(6, 8))

        self.lbl_progress = ttk.Label(
            row2, text="대기 중: 폴더를 선택하고 일괄 시뮬레이션을 실행하세요.",
            foreground="#0D47A1", font=("맑은 고딕", 9, "bold")
        )
        self.lbl_progress.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 통계 바
        stat_frame = ttk.Frame(self.root, padding=(10, 2))
        stat_frame.pack(fill=tk.X)
        self.lbl_stats = ttk.Label(
            stat_frame, text="📊 통계 요약: 실행 전",
            font=("맑은 고딕", 9, "bold"), foreground="#333333"
        )
        self.lbl_stats.pack(side=tk.LEFT)

        # 메인 분할 창
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))

        left_pane = ttk.Frame(main_pane, width=680)
        right_pane = ttk.Frame(main_pane)
        main_pane.add(left_pane, weight=1)
        main_pane.add(right_pane, weight=1)

        self._build_left_panel(left_pane)
        self._build_right_panel(right_pane)

    def _build_left_panel(self, parent):
        tbl_frame = ttk.LabelFrame(
            parent,
            text="2. 폴더 내 전체 파일 시뮬레이션 결과 (클릭: 그래프 표시 | Ctrl/Shift+클릭: 다중 비교 | 더블클릭: 애니메이션)",
            padding=6,
        )
        tbl_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        columns = (
            "no", "filename", "status", "student_id", "student_name", "ctrl_type",
            "s1_score", "s1_ts", "s2_score", "s2_ts", "s3_score", "s3_ts",
            "pm_deg", "total_score", "grade", "remarks",
        )
        self.tree = ttk.Treeview(
            tbl_frame, columns=columns, show="headings", selectmode="extended", height=18
        )

        col_specs = [
            ("no", "No", 38, tk.CENTER),
            ("filename", "파일명", 175, tk.W),
            ("status", "상태", 70, tk.CENTER),
            ("student_id", "학번", 82, tk.CENTER),
            ("student_name", "성명", 70, tk.CENTER),
            ("ctrl_type", "제어기 유형", 145, tk.W),
            ("s1_score", "S1(35)", 56, tk.CENTER),
            ("s1_ts", "S1 Ts", 55, tk.CENTER),
            ("s2_score", "S2(35)", 56, tk.CENTER),
            ("s2_ts", "S2 Ts", 55, tk.CENTER),
            ("s3_score", "S3(30)", 56, tk.CENTER),
            ("s3_ts", "S3 Ts", 55, tk.CENTER),
            ("pm_deg", "PM", 58, tk.CENTER),
            ("total_score", "총점", 56, tk.CENTER),
            ("grade", "등급", 44, tk.CENTER),
            ("remarks", "판정 및 비고", 185, tk.W),
        ]
        for col_id, heading, width, anchor in col_specs:
            self.tree.heading(col_id, text=heading, command=lambda c=col_id: self.sort_tree_column(c, False))
            self.tree.column(col_id, width=width, anchor=anchor)

        vsb = ttk.Scrollbar(tbl_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(tbl_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        tbl_frame.grid_rowconfigure(0, weight=1)
        tbl_frame.grid_columnconfigure(0, weight=1)

        for status, color in verdict.ROW_COLORS.items():
            self.tree.tag_configure(status, background=color)

        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)
        self.tree.bind("<Double-1>", self.on_tree_double_click)

        detail_frame = ttk.LabelFrame(parent, text="3. 선택 항목 상세 진단 및 오류 리포트", padding=6)
        detail_frame.pack(fill=tk.BOTH, expand=False)

        self.txt_detail = tk.Text(
            detail_frame, height=11, font=("Consolas", 9), bg="#FAFAFA", relief=tk.SUNKEN
        )
        detail_vsb = ttk.Scrollbar(detail_frame, orient="vertical", command=self.txt_detail.yview)
        self.txt_detail.configure(yscrollcommand=detail_vsb.set)
        self.txt_detail.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        detail_vsb.pack(side=tk.RIGHT, fill=tk.Y)

    def _build_right_panel(self, parent):
        ctrl_bar = ttk.Frame(parent, padding=(4, 2))
        ctrl_bar.pack(fill=tk.X)

        ttk.Label(ctrl_bar, text="시나리오:").pack(side=tk.LEFT, padx=(0, 4))
        self.scen_combo = ttk.Combobox(
            ctrl_bar,
            values=list(self.SCENARIO_LABELS.values()),
            state="readonly",
            width=36,
        )
        self.scen_combo.current(0)
        self.scen_combo.pack(side=tk.LEFT, padx=(0, 6))
        self.scen_combo.bind("<<ComboboxSelected>>", self.on_scenario_changed)

        tk.Button(
            ctrl_bar, text="▶ 선택 애니메이션", bg="#2E7D32", fg="white",
            font=("맑은 고딕", 8, "bold"), command=self.start_selected_animation
        ).pack(side=tk.LEFT, padx=2)

        tk.Button(
            ctrl_bar, text="⏸ 일시정지", bg="#F57C00", fg="white",
            font=("맑은 고딕", 8, "bold"), command=self.pause_animation
        ).pack(side=tk.LEFT, padx=2)

        ttk.Label(ctrl_bar, text="배속:").pack(side=tk.LEFT, padx=(6, 2))
        for mult in (1, 3, 5):
            ttk.Radiobutton(ctrl_bar, text=f"{mult}x", variable=self.anim_speed_var, value=mult).pack(side=tk.LEFT)

        tk.Button(
            ctrl_bar, text="📈 선택 항목 다중 비교", bg="#1565C0", fg="white",
            font=("맑은 고딕", 8, "bold"), command=self.plot_multi_comparison
        ).pack(side=tk.RIGHT, padx=2)

        tk.Button(
            ctrl_bar, text="📊 근궤적/보드/나이퀴스트", bg="#00695C", fg="white",
            font=("맑은 고딕", 8, "bold"), command=self.open_classical_analysis_window
        ).pack(side=tk.RIGHT, padx=2)

        self.fig = plt.Figure(figsize=(8.6, 7.8), dpi=100)
        gs = self.fig.add_gridspec(
            3, 2, height_ratios=[1.28, 1.0, 1.0],
            left=0.09, right=0.97, top=0.95, bottom=0.07,
            hspace=0.46, wspace=0.44,
        )

        self.ax_anim = self.fig.add_subplot(gs[0, :])
        self.ax_x = self.fig.add_subplot(gs[1, 0])
        self.ax_theta = self.fig.add_subplot(gs[1, 1])
        self.ax_u = self.fig.add_subplot(gs[2, 0])
        self.ax_phase = self.fig.add_subplot(gs[2, 1])

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _init_plots(self):
        plant = self.engine.plant
        self.ax_anim.clear()
        self.ax_anim.set_xlim(-1.45, 1.45)
        self.ax_anim.set_ylim(-0.32, 0.85)
        self.ax_anim.set_aspect("equal")
        self.ax_anim.grid(True, linestyle=":", alpha=0.6)
        self.ax_anim.set_title("도립 진자(Cart-Pole) 동역학 시뮬레이션", fontsize=10.5, fontweight="bold")
        self.ax_anim.set_xlabel("트랙 위치 x (m)")

        self.ax_anim.axhline(0.0, color="#424242", lw=2.5)
        self.ax_anim.axvline(-plant.x_max, color="#D32F2F", ls="--", lw=1.4, label="트랙 한계 (±1.2m)")
        self.ax_anim.axvline(plant.x_max, color="#D32F2F", ls="--", lw=1.4)
        self.target_line = self.ax_anim.axvline(0.0, color="#2E7D32", ls="-.", lw=1.6, label="목표 위치")

        self.cart_w, self.cart_h = 0.30, 0.14
        self.cart_patch = patches.FancyBboxPatch(
            (-self.cart_w / 2, 0.03), self.cart_w, self.cart_h,
            boxstyle="round,pad=0.01", fc="#1E88E5", ec="#0D47A1", lw=2, zorder=3
        )
        self.ax_anim.add_patch(self.cart_patch)
        self.wheel_l = patches.Circle((-0.09, 0.03), 0.03, fc="#424242", ec="black", zorder=4)
        self.wheel_r = patches.Circle((0.09, 0.03), 0.03, fc="#424242", ec="black", zorder=4)
        self.ax_anim.add_patch(self.wheel_l)
        self.ax_anim.add_patch(self.wheel_r)

        self.rod_line, = self.ax_anim.plot([], [], color="#D84315", lw=5, solid_capstyle="round", zorder=5)
        self.bob_patch = patches.Circle((0.0, 0.63), 0.045, fc="#BF360C", ec="black", lw=1.5, zorder=6)
        self.ax_anim.add_patch(self.bob_patch)
        self.force_line, = self.ax_anim.plot([], [], color="#1565C0", lw=3, zorder=7, label="제어 입력 F")
        self.dist_line, = self.ax_anim.plot([], [], color="#C62828", lw=3, zorder=7, label="외란 F_dist")

        self.status_text = self.ax_anim.text(
            -1.38, 0.63, "폴더 일괄 시뮬레이션 후 행을 선택하세요.",
            fontsize=8.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFDE7", ec="#FBC02D"),
        )
        self.ax_anim.legend(loc="upper right", fontsize=8)

        self._reset_4_subplots()
        self.canvas.draw_idle()

    def _reset_4_subplots(self):
        plant = self.engine.plant
        for ax in (self.ax_x, self.ax_theta, self.ax_u, self.ax_phase):
            ax.clear()

        self.ax_x.set_title("카트 위치 응답 x(t)", fontsize=9.5, fontweight="bold")
        self.ax_x.set_ylabel("위치 (m)")
        self.ax_x.grid(True, ls=":", alpha=0.6)

        self.ax_theta.set_title("진자 각도 응답 θ(t) [선형 허용: ±20°]", fontsize=9.5, fontweight="bold")
        self.ax_theta.set_ylabel("각도 (deg)")
        self.ax_theta.axhline(20.0, color="r", ls=":", lw=1.0)
        self.ax_theta.axhline(-20.0, color="r", ls=":", lw=1.0)
        self.ax_theta.axhline(0.0, color="k", ls="--", lw=0.8)
        self.ax_theta.grid(True, ls=":", alpha=0.6)

        self.ax_u.set_title("제어 입력 힘 u(t) [포화 한계: ±20N]", fontsize=9.5, fontweight="bold")
        self.ax_u.set_xlabel("시간 (s)")
        self.ax_u.set_ylabel("힘 (N)")
        self.ax_u.axhline(plant.u_max, color="r", ls=":", lw=1.0)
        self.ax_u.axhline(-plant.u_max, color="r", ls=":", lw=1.0)
        self.ax_u.grid(True, ls=":", alpha=0.6)

        self.ax_phase.set_title("위상 궤적 (θ vs dθ/dt)", fontsize=9.5, fontweight="bold")
        self.ax_phase.set_xlabel("각도 θ (deg)", fontsize=8.5)
        self.ax_phase.set_ylabel("각속도 dθ/dt (deg/s)", fontsize=8.5, labelpad=2)
        self.ax_phase.grid(True, ls=":", alpha=0.6)

    # -----------------------------------------------------------------
    # 폴더 선택 및 일괄 시뮬레이션
    # -----------------------------------------------------------------
    def select_folder(self):
        folder = filedialog.askdirectory(
            title="시뮬레이션할 제어기 파일(.py) 폴더 선택",
            initialdir=self.folder_var.get() or os.getcwd(),
        )
        if folder:
            self.folder_var.set(folder)

    def select_roster_csv(self):
        path = filedialog.askopenfilename(
            title="수강생 명단 CSV 선택 (취소 시 해제)",
            initialdir=self.folder_var.get() or os.getcwd(),
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if path:
            self.roster_var.set(path)
            self.lbl_roster.config(text=f"명단: {os.path.basename(path)}", foreground="#1B5E20")
        else:
            self.roster_var.set("")
            self.lbl_roster.config(text="명단: 미선택", foreground="#546E7A")

    def is_batch_running(self):
        return self.batch_task is not None and not self.batch_task.finished

    def stop_all(self):
        """'중지' 버튼: 일괄 실행 중이면 취소하고, 아니면 애니메이션을 멈춥니다."""
        if self.is_batch_running():
            self.batch_task.cancel.set()
            self.lbl_progress.config(text="⏹ 중지 요청: 실행 중인 작업 프로세스를 종료합니다...")
        else:
            self.stop_animation()

    def run_batch_simulation(self):
        if self.is_batch_running():
            return
        self.stop_animation()
        folder = self.folder_var.get().strip()
        if not folder or not os.path.isdir(folder):
            messagebox.showwarning("유효하지 않은 폴더", "존재하는 폴더 경로를 선택해 주세요.")
            return

        try:
            duration = float(self.duration_var.get())
            if duration <= 0.5:
                raise ValueError("시뮬레이션 시간은 0.5초보다 커야 합니다.")
            timeout = float(self.timeout_var.get())
            if not timeout > 0:
                raise ValueError("제한시간은 0보다 커야 합니다.")
        except Exception as e:
            messagebox.showwarning("설정 오류", f"시뮬레이션 시간/제한시간 값이 올바르지 않습니다: {e}")
            return

        self.engine = BatchSimulationEngine(
            dt=0.01,
            sim_duration=duration,
            timeout=timeout,
            plant_mode=self._current_plant_mode(),
            safe_mode=True,
            max_workers=max(1, int(self.workers_var.get())),
            roster_path=self.roster_var.get().strip(),
        )
        files = self.engine.scan_python_files(folder, recursive=self.recursive_var.get())
        if not files:
            messagebox.showinfo("파일 없음", "선택한 폴더에 시뮬레이션할 파이썬(.py) 파일이 없습니다.")
            return

        for item in self.tree.get_children():
            self.tree.delete(item)
        self.records.clear()
        self.plagiarism_pairs, self.plagiarism_errors = [], []
        self._analyzed_folder = ""

        self.progress_bar["maximum"] = len(files)
        self.progress_bar["value"] = 0
        self.btn_run_batch.config(state=tk.DISABLED)
        self.btn_seq_anim.config(state=tk.DISABLED)
        self.btn_stop_anim.config(state=tk.NORMAL)

        engine = self.engine
        allow_sign_rescue = self.sign_rescue_var.get()
        suppress_plots = self.suppress_plot_var.get()
        log_dir = self.log_dir
        self.last_log_path = ""

        def work(post, cancel):
            try:
                logger = reporting.RunLogger(log_dir)
            except OSError:
                logger = None
            try:
                engine.run_folder(
                    folder, files=files, allow_sign_rescue=allow_sign_rescue,
                    suppress_plots=suppress_plots, cancel=cancel, logger=logger,
                    progress_cb=lambda i, n, f: post(("progress", i, n, f)),
                    record_cb=lambda rec: post(("record", rec)),
                )
            finally:
                if logger is not None:
                    logger.close()
            return logger.path if logger is not None else ""

        self.batch_task = BackgroundTask(
            self.root, work,
            on_item=self._on_batch_item,
            on_done=lambda log_path, error: self._on_batch_done(folder, files, log_path, error),
        )

    def _on_batch_item(self, item):
        if item[0] == "progress":
            _, idx, total, fpath = item
            self.lbl_progress.config(
                text=f"시뮬레이션 진행 중 ({idx}/{total}): {os.path.basename(fpath)} ..."
            )
            return
        rec = item[1]
        iid = str(len(self.records))
        self.records.append(rec)
        self.tree.insert(
            "",
            tk.END,
            iid=iid,
            values=(
                rec["no"], rec["filename"], rec["status"],
                rec["student_id"], rec["student_name"], rec["ctrl_type"],
                rec["s1_score"], rec["s1_ts"],
                rec["s2_score"], rec["s2_ts"],
                rec["s3_score"], rec["s3_ts"],
                rec["pm_deg"], rec["total_score"], rec["grade"], rec["remarks"],
            ),
            tags=(rec["status"],),
        )
        self.progress_bar["value"] = len(self.records)

    def _on_batch_done(self, folder, files, log_path, error):
        self.btn_run_batch.config(state=tk.NORMAL)
        self.btn_seq_anim.config(state=tk.NORMAL)
        self.btn_stop_anim.config(state=tk.DISABLED)
        self.last_log_path = log_path or ""

        if error is not None:
            self.lbl_progress.config(text=f"❌ 일괄 실행 중단: {type(error).__name__}: {error}")
            messagebox.showerror("일괄 실행 오류", f"{type(error).__name__}: {error}")
        elif len(self.records) < len(files):
            self.lbl_progress.config(text=f"⏹ 사용자 중지: {len(self.records)}/{len(files)}개만 처리됨")
        else:
            self.lbl_progress.config(text=f"✅ 일괄 시뮬레이션 완료: 총 {len(self.records)}개 파일 처리됨")

        # 배치 내 동일 학번·상이 성명 도용 탐지 결과를 테이블에 즉시 반영
        conflicts = roster.detect_duplicate_id_different_names(self.records)
        if conflicts:
            for idx, rec in enumerate(self.records):
                iid = str(idx)
                if self.tree.exists(iid):
                    self.tree.item(
                        iid,
                        values=(
                            rec["no"], rec["filename"], rec["status"],
                            rec["student_id"], rec["student_name"], rec["ctrl_type"],
                            rec["s1_score"], rec["s1_ts"],
                            rec["s2_score"], rec["s2_ts"],
                            rec["s3_score"], rec["s3_ts"],
                            rec["pm_deg"], rec["total_score"], rec["grade"], rec["remarks"],
                        ),
                        tags=(rec["status"],),
                    )

        if error is None and len(self.records) == len(files):
            try:
                self.plagiarism_pairs, self.plagiarism_errors = self.plagiarism_analyzer.analyze_files(files, folder)
                self._analyzed_folder = folder
            except Exception as e:
                messagebox.showwarning("유사도 검사 실패", f"{type(e).__name__}: {e}")
        self._update_summary_stats()

        # 첫 번째 정상 항목 자동 선택
        if self.records:
            first_valid = next((i for i, r in enumerate(self.records) if r["trajectories"]), 0)
            iid = str(first_valid)
            self.tree.selection_set(iid)
            self.tree.focus(iid)
            self.tree.see(iid)
            self.display_record(first_valid)

    def _update_summary_stats(self):
        if not self.records:
            self.lbl_stats.config(text="📊 통계 요약: 실행 전")
            return
        n_total = len(self.records)
        scores = np.array([r["total_score"] for r in self.records], dtype=float)
        n_c3 = sum(1 for p in self.plagiarism_pairs if p["severity"] == 3)
        n_c2 = sum(1 for p in self.plagiarism_pairs if p["severity"] == 2)
        self.lbl_stats.config(
            text=(
                f"📊 전체: {n_total}개 | {verdict.format_counts(self.records)} | "
                f"평균: {np.mean(scores):.1f}점 "
                f"(σ={np.std(scores):.1f}) | 최고: {np.max(scores):.1f}점 | 최저: {np.min(scores):.1f}점"
                f" | ⚠️ 복사확정: {n_c3}쌍, 의심: {n_c2}쌍"
            )
        )

    def open_plagiarism_window(self):
        if self.is_batch_running():
            messagebox.showinfo("실행 중", "일괄 실행이 끝난 뒤에 유사도 검사를 열어 주세요.")
            return
        folder = self.folder_var.get().strip()
        if not folder or not os.path.isdir(folder):
            messagebox.showwarning("유효하지 않은 폴더", "존재하는 폴더 경로를 먼저 선택해 주세요.")
            return
        if not self.plagiarism_pairs or self._analyzed_folder != folder:
            files = self.engine.scan_python_files(folder, recursive=self.recursive_var.get())
            if not files:
                messagebox.showinfo("파일 없음", "선택한 폴더에 검사할 파이썬(.py) 파일이 없습니다.")
                return
            self.plagiarism_pairs, self.plagiarism_errors = self.plagiarism_analyzer.analyze_files(files, folder)
            self._analyzed_folder = folder
            if self.records:
                self._update_summary_stats()
        PlagiarismReportWindow(
            self.root, self.plagiarism_pairs, self.plagiarism_errors,
            self.plagiarism_analyzer, initial_dir=folder,
        )

    def open_ai_window(self):
        if self.is_batch_running():
            messagebox.showinfo("실행 중", "일괄 실행이 끝난 뒤에 AI 진단·최적화 창을 열어 주세요.")
            return
        AIAnalysisWindow(self.root, self.records, initial_dir=self.folder_var.get().strip() or os.getcwd())

    def export_html_dashboard(self):
        if self.is_batch_running():
            messagebox.showinfo("실행 중", "일괄 실행이 끝난 뒤에 리포트를 생성해 주세요.")
            return
        if not self.records:
            messagebox.showwarning("데이터 없음", "먼저 일괄 시뮬레이션을 실행해 주세요.")
            return
        out_dir = filedialog.askdirectory(
            title="수업 대시보드 및 학생별 1:1 AI 피드백 리포트를 저장할 폴더 선택",
            initialdir=self.folder_var.get().strip() or os.getcwd(),
        )
        if not out_dir:
            return
        records_copy = list(self.records)
        pairs_copy = list(self.plagiarism_pairs)
        self.lbl_progress.config(text=f"HTML 대시보드 및 1:1 피드백 생성 중 ({len(records_copy)}명)...")

        def work(post, cancel):
            return export_class_and_student_reports(records_copy, out_dir, plagiarism_pairs=pairs_copy)

        def on_done(res, err):
            if err is not None:
                self.lbl_progress.config(text=f"리포트 생성 실패: {err}")
                messagebox.showerror("리포트 생성 오류", str(err))
                return
            self.lbl_progress.config(text=f"완료: 대시보드 + 학생 1:1 리포트 {res['student_report_count']}개 생성")
            if messagebox.askyesno(
                "생성 완료",
                f"수업 종합 대시보드 및 학생별 1:1 AI 피드백 {res['student_report_count']}개가 생성되었습니다.\n"
                f"경로: {res['dashboard_html']}\n\n지금 브라우저에서 대시보드를 열까요?",
            ):
                import webbrowser
                webbrowser.open(f"file:///{res['dashboard_html'].replace(os.sep, '/')}")

        BackgroundTask(self.root, work, on_done=on_done)

    def open_env_check(self):
        rep = env_check.check_environment()
        text = env_check.format_env_report(rep)
        win = tk.Toplevel(self.root)
        win.title("실행 환경 자동 점검 결과")
        win.geometry("760x420")
        txt = tk.Text(win, font=("Consolas", 9), bg="#FAFAFA")
        txt.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        txt.insert(tk.END, text)
        txt.config(state=tk.DISABLED)

    # -----------------------------------------------------------------
    # 테이블 이벤트 및 상세 리포트 / 정적 그래프 표시
    # -----------------------------------------------------------------
    def _current_plant_mode(self):
        sel_text = self.plant_mode_label_var.get()
        for mode, label in PLANT_MODE_LABELS.items():
            if label == sel_text:
                return mode
        return PLANT_MODE_AUTO

    def _current_scenario_key(self):
        sel_text = self.scen_combo.get()
        for k, label in self.SCENARIO_LABELS.items():
            if label == sel_text:
                return k
        return "S1"

    def on_scenario_changed(self, event=None):
        self.stop_animation()
        sel = self.tree.selection()
        if len(sel) == 1:
            self.display_record(int(sel[0]))
        elif len(sel) > 1:
            self.plot_multi_comparison()

    def on_tree_select(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        if not self.anim_running:
            idx = int(sel[0])
            self.display_record(idx)

    def on_tree_double_click(self, event=None):
        self.start_selected_animation()

    def sort_tree_column(self, col, reverse):
        data = [(self.tree.set(k, col), k) for k in self.tree.get_children("")]
        try:
            data.sort(key=lambda t: float("-1" if t[0] == "-" else t[0].replace("°", "").replace("Inf", "999")), reverse=reverse)
        except ValueError:
            data.sort(key=lambda t: t[0], reverse=reverse)
        for index, (_, k) in enumerate(data):
            self.tree.move(k, "", index)
        self.tree.heading(col, command=lambda: self.sort_tree_column(col, not reverse))

    def display_record(self, idx):
        rec = self.records[idx]
        self._update_detail_text(rec)

        scen_key = self._current_scenario_key()
        if scen_key not in rec["trajectories"]:
            self._reset_4_subplots()
            self.status_text.set_text(
                f"[{rec['filename']}] {rec['status']}\n{rec['remarks']}"
            )
            self.canvas.draw_idle()
            return

        traj = rec["trajectories"][scen_key]
        self._plot_single_trajectory(rec, scen_key, traj)
        self._draw_cart_pole_frame(rec, scen_key, traj, len(traj["t"]) - 1)
        self.canvas.draw_idle()

    def _update_detail_text(self, rec):
        self.txt_detail.delete("1.0", tk.END)
        if not rec["trajectories"]:
            txt = (
                f"======================================================\n"
                f" [{rec['status']} 파일 진단] {rec['rel_path']}\n"
                f"======================================================\n"
                f" • 상태      : {rec['status']} ({rec['remarks']})\n"
                f" • 파일 경로 : {rec['filepath']}\n"
                f"------------------------------------------------------\n"
                f"{rec['error_detail']}\n"
            )
            self.txt_detail.insert(tk.END, txt)
            return

        m1, m2, m3 = rec["metrics"]["S1"], rec["metrics"]["S2"], rec["metrics"]["S3"]
        plant_info = InvertedPendulumPlant.from_params(rec.get("plant_params")).summary_str()
        lines = [
            "======================================================",
            f" [{rec['no']:02d}] {rec['student_id']} {rec['student_name']} | {rec['ctrl_type']}",
            f" 파일: {rec['rel_path']} | 각도부호보정: {'Y' if rec['invert_sign'] else 'N'}",
            f" 플랜트: {plant_info}",
            "======================================================",
            f" • S1(초기15°): {rec['s1_score']:4.1f}/35 | Ts={rec['s1_ts']}s | |θ|max={rec['s1_max_th']} | e_x={rec['s1_ss_err']}m | E={m1['energy']:.1f}",
            f" • S2(스텝0.5): {rec['s2_score']:4.1f}/35 | Ts={rec['s2_ts']}s | |θ|max={rec['s2_max_th']} | e_x={rec['s2_ss_err']}m | E={m2['energy']:.1f}",
            f" • S3(외란12N): {rec['s3_score']:4.1f}/30 | Ts={rec['s3_ts']}s | |θ|max={rec['s3_max_th']} | e_x={rec['s3_ss_err']}m | E={m3['energy']:.1f}",
            "------------------------------------------------------",
            f" ★ 총점: {rec['total_score']:.1f} / 100.0점 ({rec['grade']}) | w_gc={rec['w_gc']}, PM={rec['pm_deg']}",
            f" ▶ 판정: {rec['status']} ({verdict.LABELS[rec['status']]}) | 비고: {rec['remarks']}",
        ]
        if rec.get("token_warning"):
            lines.append(f" ⚠️ 토큰 검증 경고: {rec['token_warning']}")
        try:
            fb = generate_ai_feedback(rec)
            anom = fb["anomaly"]
            lines += [
                "------------------------------------------------------",
                f" [AI 진단] {anom['anomaly_label']} (위험도 {anom['risk_score']:.0f}/100) | {fb['summary']}",
            ]
            if fb["recommendations"]:
                lines.append(f" [AI 제안] {fb['recommendations'][0]}")
        except Exception:
            pass
        if rec["error_detail"]:
            lines += ["------------------------------------------------------", rec["error_detail"]]
        self.txt_detail.insert(tk.END, "\n".join(lines))

    def _plot_single_trajectory(self, rec, scen_key, traj):
        self._reset_4_subplots()
        t = traj["t"]
        x = traj["x"]
        xref = traj["xref"]
        th = traj["theta_deg"]
        u = traj["u"]
        th_dot = traj["theta_dot_deg"]

        self.ax_x.plot(t, xref, "g--", lw=1.2, label="x_ref")
        self.ax_x.plot(t, x, "b-", lw=1.8, label=f"{rec['student_name']} x(t)")
        self.ax_x.set_xlim(0.0, max(2.0, float(t[-1]) + 0.2))
        self.ax_x.set_ylim(-1.3, 1.3)
        self.ax_x.legend(loc="upper right", fontsize=8)

        self.ax_theta.plot(t, th, color="#D84315", lw=1.8, label="θ(t)")
        self.ax_theta.set_xlim(0.0, max(2.0, float(t[-1]) + 0.2))
        max_th = max(25.0, float(np.max(np.abs(th))) + 5.0)
        self.ax_theta.set_ylim(-max_th, max_th)

        self.ax_u.plot(t, u, color="#6A1B9A", lw=1.5)
        self.ax_u.set_xlim(0.0, max(2.0, float(t[-1]) + 0.2))
        self.ax_u.set_ylim(-self.engine.plant.u_max - 3.0, self.engine.plant.u_max + 3.0)

        self.ax_phase.plot(th, th_dot, color="#00838F", lw=1.4)
        self.ax_phase.plot([th[-1]], [th_dot[-1]], "ro", markersize=5)

    def _draw_cart_pole_frame(self, rec, scen_key, traj, f_idx):
        plant = self.engine.plant
        f_idx = max(0, min(f_idx, len(traj["t"]) - 1))

        t_val = float(traj["t"][f_idx])
        x_val = float(traj["x"][f_idx])
        xref_val = float(traj["xref"][f_idx])
        th_deg = float(traj["theta_deg"][f_idx])
        th_rad = np.deg2rad(th_deg)
        u_val = float(traj["u"][f_idx])
        u_dist = 12.0 if (traj["dist_at_2s"] and 2.0 <= t_val <= 2.1) else 0.0

        self.cart_patch.set_x(x_val - self.cart_w / 2.0)
        self.wheel_l.center = (x_val - 0.09, 0.03)
        self.wheel_r.center = (x_val + 0.09, 0.03)

        rec_l = rec.get("plant_params", {}).get("l", plant.l)
        full_len = 2.0 * rec_l
        pivot_y = 0.03 + self.cart_h
        tip_x = x_val + full_len * np.sin(th_rad)
        tip_y = pivot_y + full_len * np.cos(th_rad)

        self.rod_line.set_data([x_val, tip_x], [pivot_y, tip_y])
        self.bob_patch.center = (tip_x, tip_y)
        self.target_line.set_xdata([xref_val, xref_val])

        f_scale = 0.015
        self.force_line.set_data([x_val, x_val + u_val * f_scale], [0.10, 0.10])
        if abs(u_dist) > 0.1:
            self.dist_line.set_data([x_val, x_val + u_dist * f_scale], [0.15, 0.15])
        else:
            self.dist_line.set_data([], [])

        m_info = rec["metrics"][scen_key]
        status_str = (
            f"[{rec['no']:02d}] {rec['student_id']} {rec['student_name']} ({rec['total_score']}점/{rec['grade']}) | {scen_key}\n"
            f"t = {t_val:.2f}s | x = {x_val:+.3f}m (목표:{xref_val:+.2f}m) | θ = {th_deg:+.2f}° | u = {u_val:+.2f}N"
        )
        if m_info["failed_reason"] and f_idx == len(traj["t"]) - 1:
            status_str += f"\n[실패 판정] {m_info['failed_reason']}"
        self.status_text.set_text(status_str)

    # -----------------------------------------------------------------
    # 다중 비교 플롯
    # -----------------------------------------------------------------
    def plot_multi_comparison(self):
        self.stop_animation()
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("항목 미선택", "비교할 항목을 표에서 1개 이상(Ctrl/Shift+클릭으로 다중 선택) 선택해 주세요.")
            return

        indices = [int(s) for s in sel[:8]]
        valid = [self.records[i] for i in indices if self.records[i]["trajectories"]]
        if not valid:
            messagebox.showwarning("비교 불가", "선택된 항목 중 정상 실행된 제어기가 없습니다.")
            return

        scen_key = self._current_scenario_key()
        self._reset_4_subplots()

        cmap = plt.get_cmap("tab10")
        max_t = 2.0
        max_th = 25.0

        for c_idx, rec in enumerate(valid):
            traj = rec["trajectories"][scen_key]
            t = traj["t"]
            color = cmap(c_idx % 10)
            label = f"{rec['student_name']} ({rec['total_score']}점)"

            if c_idx == 0:
                self.ax_x.plot(t, traj["xref"], "k--", lw=1.2, label="x_ref")
            self.ax_x.plot(t, traj["x"], color=color, lw=1.6, label=label)
            self.ax_theta.plot(t, traj["theta_deg"], color=color, lw=1.6, label=label)
            self.ax_u.plot(t, traj["u"], color=color, lw=1.4, label=label)
            self.ax_phase.plot(traj["theta_deg"], traj["theta_dot_deg"], color=color, lw=1.3, label=label)

            max_t = max(max_t, float(t[-1]) + 0.2)
            max_th = max(max_th, float(np.max(np.abs(traj["theta_deg"]))) + 5.0)

        self.ax_x.set_xlim(0.0, max_t)
        self.ax_x.set_ylim(-1.3, 1.3)
        self.ax_x.legend(loc="upper right", fontsize=7.5)

        self.ax_theta.set_xlim(0.0, max_t)
        self.ax_theta.set_ylim(-max_th, max_th)
        self.ax_theta.legend(loc="upper right", fontsize=7.5)

        self.ax_u.set_xlim(0.0, max_t)
        self.ax_u.set_ylim(-self.engine.plant.u_max - 3.0, self.engine.plant.u_max + 3.0)

        self.status_text.set_text(
            f"[다중 비교 모드 - {scen_key}] 선택 제어기 {len(valid)}개 응답 비교 중"
        )
        self.canvas.draw_idle()

    # -----------------------------------------------------------------
    # 애니메이션 재생 (단일 선택 / 전체 순차 재생)
    # -----------------------------------------------------------------
    def start_selected_animation(self):
        if not self.records:
            return
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("항목 미선택", "애니메이션을 재생할 행을 선택해 주세요.")
            return
        idx = int(sel[0])
        if not self.records[idx]["trajectories"]:
            messagebox.showwarning("재생 불가", "시뮬레이션을 끝내지 못한 파일(ERROR/TIMEOUT)은 재생할 수 없습니다.")
            return

        self.stop_animation()
        self.anim_seq_mode = False
        self.anim_rec_idx = idx
        self.anim_scen_key = self._current_scenario_key()
        self.anim_frame_idx = 0
        self.anim_running = True
        self.btn_stop_anim.config(state=tk.NORMAL)
        self._prepare_anim_axes(idx, self.anim_scen_key)
        self._animate_step()

    def start_sequential_animation(self):
        if not self.records:
            messagebox.showinfo("데이터 없음", "먼저 [폴더 전체 일괄 시뮬레이션]을 실행하세요.")
            return
        if self.is_batch_running():
            return
        scen_keys = tuple(self.SCENARIO_LABELS.keys())
        queue = [
            (i, sk)
            for i, r in enumerate(self.records)
            if r["trajectories"]
            for sk in scen_keys
            if sk in r["trajectories"]
        ]
        if not queue:
            messagebox.showwarning("재생 불가", "정상 실행된 제어기 파일이 없습니다.")
            return

        self.stop_animation()
        self.anim_seq_mode = True
        self.anim_seq_queue = queue
        self.anim_seq_pos = 0
        self.anim_running = True
        self.btn_seq_anim.config(state=tk.DISABLED)
        self.btn_stop_anim.config(state=tk.NORMAL)
        self._start_next_seq_anim()

    def _start_next_seq_anim(self):
        if not self.anim_running:
            return
        if self.anim_seq_pos >= len(self.anim_seq_queue):
            self.stop_animation()
            self.lbl_progress.config(text="✅ 폴더 내 모든 정상 제어기(S1~S3) 순차 애니메이션 재생 완료")
            return

        idx, scen_key = self.anim_seq_queue[self.anim_seq_pos]
        rec = self.records[idx]
        self.anim_rec_idx = idx
        self.anim_scen_key = scen_key
        self.anim_frame_idx = 0
        self.scen_combo.set(self.SCENARIO_LABELS[scen_key])
        iid = str(idx)
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        self.tree.see(iid)
        self._update_detail_text(rec)
        total_steps = len(self.anim_seq_queue)
        self.lbl_progress.config(
            text=(
                f"🎬 순차 애니메이션 재생 중 ({self.anim_seq_pos + 1}/{total_steps}): "
                f"[{rec['no']:02d}] {rec['student_name']} - {scen_key}"
            )
        )
        self._prepare_anim_axes(idx, scen_key)
        self._animate_step()

    def _prepare_anim_axes(self, idx, scen_key=None):
        rec = self.records[idx]
        if scen_key is None:
            scen_key = self._current_scenario_key()
        traj = rec["trajectories"][scen_key]

        self._reset_4_subplots()
        t_end = max(2.0, float(traj["t"][-1]) + 0.2)
        max_th = max(25.0, float(np.max(np.abs(traj["theta_deg"]))) + 5.0)

        self.anim_line_xref, = self.ax_x.plot([], [], "g--", lw=1.2, label="x_ref")
        self.anim_line_x, = self.ax_x.plot([], [], "b-", lw=1.8, label="x(t)")
        self.ax_x.set_xlim(0.0, t_end)
        self.ax_x.set_ylim(-1.3, 1.3)
        self.ax_x.legend(loc="upper right", fontsize=8)

        self.anim_line_th, = self.ax_theta.plot([], [], color="#D84315", lw=1.8)
        self.ax_theta.set_xlim(0.0, t_end)
        self.ax_theta.set_ylim(-max_th, max_th)

        self.anim_line_u, = self.ax_u.plot([], [], color="#6A1B9A", lw=1.5)
        self.ax_u.set_xlim(0.0, t_end)
        self.ax_u.set_ylim(-self.engine.plant.u_max - 3.0, self.engine.plant.u_max + 3.0)

        self.anim_line_ph, = self.ax_phase.plot([], [], color="#00838F", lw=1.4)
        self.anim_pt_ph, = self.ax_phase.plot([], [], "ro", markersize=5)
        self.ax_phase.set_xlim(-max_th, max_th)
        max_dot = max(30.0, float(np.max(np.abs(traj["theta_dot_deg"]))) + 10.0)
        self.ax_phase.set_ylim(-max_dot, max_dot)

    def _animate_step(self):
        if not self.anim_running:
            return

        rec = self.records[self.anim_rec_idx]
        scen_key = self.anim_scen_key
        traj = rec["trajectories"][scen_key]
        n_frames = len(traj["t"])

        step_stride = 3 * int(self.anim_speed_var.get())
        self.anim_frame_idx = min(n_frames - 1, self.anim_frame_idx + step_stride)
        k = self.anim_frame_idx

        sl = slice(0, k + 1)
        self.anim_line_xref.set_data(traj["t"][sl], traj["xref"][sl])
        self.anim_line_x.set_data(traj["t"][sl], traj["x"][sl])
        self.anim_line_th.set_data(traj["t"][sl], traj["theta_deg"][sl])
        self.anim_line_u.set_data(traj["t"][sl], traj["u"][sl])
        self.anim_line_ph.set_data(traj["theta_deg"][sl], traj["theta_dot_deg"][sl])
        self.anim_pt_ph.set_data([traj["theta_deg"][k]], [traj["theta_dot_deg"][k]])

        self._draw_cart_pole_frame(rec, scen_key, traj, k)
        self.canvas.draw_idle()

        if k < n_frames - 1:
            self.anim_after_id = self.root.after(25, self._animate_step)
        else:
            if self.anim_seq_mode:
                prev_idx = self.anim_rec_idx
                self.anim_seq_pos += 1
                if self.anim_seq_pos < len(self.anim_seq_queue):
                    next_idx = self.anim_seq_queue[self.anim_seq_pos][0]
                    delay_ms = 500 if next_idx == prev_idx else 800
                else:
                    delay_ms = 500
                self.anim_after_id = self.root.after(delay_ms, self._start_next_seq_anim)
            else:
                self.stop_animation()

    def pause_animation(self):
        self.stop_animation()

    def stop_animation(self):
        self.anim_running = False
        self.anim_seq_mode = False
        if self.anim_after_id is not None:
            try:
                self.root.after_cancel(self.anim_after_id)
            except tk.TclError:
                pass
            self.anim_after_id = None
        self.btn_seq_anim.config(state=tk.NORMAL)
        self.btn_stop_anim.config(state=tk.DISABLED)

    # -----------------------------------------------------------------
    # 근궤적 / 보드 / 나이퀴스트 선도 팝업 분석 창
    # -----------------------------------------------------------------
    def open_classical_analysis_window(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("항목 미선택", "선도를 분석할 학생 행을 먼저 선택하세요.")
            return
        rec = self.records[int(sel[0])]
        tf_info = rec.get("tf_info")
        if tf_info is None:
            messagebox.showinfo(
                "고전제어 전달함수 없음",
                f"선택한 [{rec['filename']}]은 상태공간 제어기이거나 오류 파일이므로 "
                "전달함수 기반 근궤적/보드/나이퀴스트 선도를 추출할 수 없습니다.",
            )
            return

        win = tk.Toplevel(self.root)
        win.title(f"근궤적·보드·나이퀴스트 설계 검증 - {tf_info['title']}")
        win.geometry("1300x600")

        fig_an = plt.Figure(figsize=(12.8, 5.5), dpi=100)
        gs = fig_an.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 1.0], hspace=0.42, wspace=0.38)
        ax_rl = fig_an.add_subplot(gs[:, 0])
        ax_mag = fig_an.add_subplot(gs[0, 1])
        ax_pha = fig_an.add_subplot(gs[1, 1], sharex=ax_mag)
        ax_nyq = fig_an.add_subplot(gs[:, 2])

        plant = InvertedPendulumPlant.from_params(rec.get("plant_params")) if rec.get("plant_params") else self.engine.plant
        num_3rd, den_3rd, num_2nd, den_2nd = plant.get_pendulum_tf_polys()
        b_th, a_th = tf_info["b_th"], tf_info["a_th"]
        b_th_unit, K_theta = tf_info["b_th_unit"], tf_info["K_theta"]

        B_L = np.convolve(num_3rd, b_th_unit)
        A_L = np.convolve(den_3rd, a_th)
        n_order = len(A_L) - 1
        pad_B = np.zeros(n_order + 1)
        pad_B[n_order + 1 - len(B_L):] = B_L

        k_max = max(2000.0, K_theta * 2.5)
        k_vals = np.concatenate([
            np.linspace(0.0, k_max * 0.1, 200),
            np.linspace(k_max * 0.1 + 0.5, k_max, 400),
        ])
        locus_roots = np.zeros((len(k_vals), n_order), dtype=complex)
        for idx, k in enumerate(k_vals):
            r = np.roots(A_L + k * pad_B)
            if idx > 0:
                prev = locus_roots[idx - 1]
                used = set()
                sorted_r = np.zeros(n_order, dtype=complex)
                for j in range(n_order):
                    dists = [abs(prev[j] - r[m_i]) if m_i not in used else 1e9 for m_i in range(n_order)]
                    best_m = int(np.argmin(dists))
                    sorted_r[j] = r[best_m]
                    used.add(best_m)
                locus_roots[idx] = sorted_r
            else:
                locus_roots[idx] = r

        for j in range(n_order):
            ax_rl.plot(locus_roots[:, j].real, locus_roots[:, j].imag, lw=1.8)
        ol_poles = np.roots(A_L)
        ol_zeros = np.roots(B_L)
        cl_poles = np.roots(A_L + K_theta * pad_B)
        ax_rl.plot(ol_poles.real, ol_poles.imag, "rx", ms=9, mew=2, label="개루프 극점 (×)")
        ax_rl.plot(ol_zeros.real, ol_zeros.imag, "bo", ms=7, mfc="none", mew=2, label="개루프 영점 (○)")
        ax_rl.plot(cl_poles.real, cl_poles.imag, "ks", ms=7, label=f"폐루프 극점 (K={K_theta:.1f})")
        ax_rl.axvline(0.0, color="k", lw=1.1)
        ax_rl.axvline(-0.8, color="g", ls="--", lw=1.1, label="Ts≤5s (Re=-0.8)")
        ax_rl.set_xlim(-20.0, 8.0)
        ax_rl.set_ylim(-16.0, 16.0)
        ax_rl.grid(True, ls=":", alpha=0.6)
        ax_rl.set_title("1. 내부 루프 근궤적", fontweight="bold")
        ax_rl.set_xlabel("Real (s⁻¹)")
        ax_rl.set_ylabel("Imag (s⁻¹)")
        ax_rl.legend(loc="upper left", fontsize=8)

        w = np.logspace(-1, 2.7, 1500)
        s = 1j * w
        G_jw = np.polyval(num_2nd, s) / np.polyval(den_2nd, s)
        C_jw = np.polyval(b_th, s) / np.polyval(a_th, s)
        L_jw = C_jw * G_jw

        mag_G_db = 20.0 * np.log10(np.abs(G_jw))
        pha_G_deg = np.rad2deg(np.unwrap(np.angle(G_jw)))
        mag_L_db = 20.0 * np.log10(np.abs(L_jw))
        pha_L_deg = np.rad2deg(np.unwrap(np.angle(L_jw)))

        gc_idx = int(np.argmin(np.abs(mag_L_db)))
        w_gc = float(w[gc_idx])
        pm_deg = float(180.0 + pha_L_deg[gc_idx])

        ax_mag.semilogx(w, mag_G_db, "k--", lw=1.2, label="보상 전 G(jω)")
        ax_mag.semilogx(w, mag_L_db, "b-", lw=1.8, label="보상 후 L(jω)")
        ax_mag.axhline(0.0, color="r", ls=":", lw=1.0)
        ax_mag.plot(w_gc, 0.0, "ro", ms=6, label=f"ω_gc={w_gc:.2f} rad/s")
        ax_mag.set_title("2. 보드 선도", fontweight="bold")
        ax_mag.set_ylabel("크기 (dB)")
        ax_mag.grid(True, which="both", ls=":", alpha=0.6)
        ax_mag.legend(loc="upper right", fontsize=8)

        ax_pha.semilogx(w, pha_G_deg, "k--", lw=1.2)
        ax_pha.semilogx(w, pha_L_deg, "b-", lw=1.8)
        ax_pha.axhline(-180.0, color="r", ls=":", lw=1.0)
        ax_pha.plot([w_gc, w_gc], [-180.0, pha_L_deg[gc_idx]], "r-", lw=2.2, label=f"PM={pm_deg:.1f}°")
        ax_pha.set_xlabel("주파수 ω (rad/s)")
        ax_pha.set_ylabel("위상 (deg)")
        ax_pha.grid(True, which="both", ls=":", alpha=0.6)
        ax_pha.legend(loc="lower right", fontsize=8)

        ax_nyq.plot(L_jw.real, L_jw.imag, "b-", lw=1.8, label="L(jω), ω>0")
        ax_nyq.plot(L_jw.real, -L_jw.imag, "c--", lw=1.3, label="L(-jω), ω<0")
        ax_nyq.plot(-1.0, 0.0, "r+", ms=13, mew=2.5, label="(-1, j0)")
        th_c = np.linspace(0, 2 * np.pi, 180)
        ax_nyq.plot(np.cos(th_c), np.sin(th_c), "k:", lw=1.0, alpha=0.6)
        ax_nyq.set_xlim(-3.5, 1.5)
        ax_nyq.set_ylim(-2.5, 2.5)
        ax_nyq.set_aspect("equal")
        ax_nyq.axhline(0.0, color="k", lw=0.8)
        ax_nyq.axvline(0.0, color="k", lw=0.8)
        ax_nyq.grid(True, ls=":", alpha=0.6)
        ax_nyq.set_title("3. 나이퀴스트 선도", fontweight="bold")
        ax_nyq.set_xlabel("Re{L(jω)}")
        ax_nyq.set_ylabel("Im{L(jω)}")
        ax_nyq.legend(loc="lower left", fontsize=8)

        fig_an.suptitle(
            f"[{tf_info['title']}]  ω_gc = {w_gc:.2f} rad/s | PM = {pm_deg:.1f}° | {plant.summary_str()}",
            fontsize=11, fontweight="bold",
        )
        canvas_an = FigureCanvasTkAgg(fig_an, master=win)
        canvas_an.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        canvas_an.draw()

    # -----------------------------------------------------------------
    # 내보내기 및 종료 처리
    # -----------------------------------------------------------------
    def _export_records(self, title, default_name, ext, filetypes, writer):
        if self.is_batch_running():
            messagebox.showinfo("실행 중", "일괄 실행이 끝난 뒤에 저장해 주세요.")
            return
        if not self.records:
            messagebox.showwarning("데이터 없음", "저장할 시뮬레이션 결과가 없습니다.")
            return
        filepath = filedialog.asksaveasfilename(
            title=title,
            initialdir=self.folder_var.get() or os.getcwd(),
            initialfile=default_name,
            defaultextension=ext,
            filetypes=filetypes,
        )
        if not filepath:
            return
        try:
            writer(filepath)
        except OSError as e:
            messagebox.showerror("저장 실패", f"파일을 저장할 수 없습니다 (다른 프로그램에서 열려 있는지 확인):\n{e}")
            return
        messagebox.showinfo("저장 완료", f"총 {len(self.records)}건의 결과가 저장되었습니다:\n{filepath}")

    def export_csv(self):
        self._export_records(
            "일괄 시뮬레이션 결과 CSV 저장",
            f"폴더일괄시뮬레이션_결과_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            ".csv", [("Excel CSV Files", "*.csv"), ("All Files", "*.*")],
            lambda path: self.engine.save_csv(self.records, path),
        )

    def export_report(self):
        self._export_records(
            "일괄 시뮬레이션 보고서 저장",
            f"시뮬레이션_보고서_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
            ".md", [("Markdown", "*.md"), ("All Files", "*.*")],
            lambda path: reporting.write_report(
                self.records, path, folder=self.folder_var.get(),
                settings={
                    "파일당 제한시간(s)": self.engine.timeout,
                    "시뮬레이션 시간(s)": self.engine.sim_duration,
                    "플랜트 모드": PLANT_MODE_LABELS.get(self.engine.plant_mode, self.engine.plant_mode),
                },
            ),
        )

    def export_png(self):
        if not self.records:
            messagebox.showwarning("데이터 없음", "저장할 그래프가 없습니다.")
            return
        default_name = f"시뮬레이션_그래프_{datetime.now().strftime('%Y%m%d_%H%M')}.png"
        filepath = filedialog.asksaveasfilename(
            title="현재 그래프 PNG 이미지 저장",
            initialdir=self.folder_var.get() or os.getcwd(),
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
        )
        if not filepath:
            return
        try:
            self.fig.savefig(filepath, dpi=150, bbox_inches="tight")
        except OSError as e:
            messagebox.showerror("저장 실패", f"파일을 저장할 수 없습니다 (다른 프로그램에서 열려 있는지 확인):\n{e}")
            return
        messagebox.showinfo("저장 완료", f"그래프 이미지가 저장되었습니다:\n{filepath}")

    def _on_close(self):
        if self.is_batch_running():
            self.batch_task.abort()
        self.stop_animation()
        self.root.destroy()


def run_gui(initial_folder=""):
    configure_matplotlib_fonts()
    root = tk.Tk()
    FolderBatchSimulatorGUI(root, initial_folder)
    root.mainloop()
