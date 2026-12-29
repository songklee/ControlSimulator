"""제어기 1개를 실시간으로 검증하는 GUI (개별 실행). 학생 코드는 격리 프로세스에서만 실행합니다."""
import os
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from . import reporting, verdict
from .builtin import BuiltinControllers
from .engine import DEFAULT_TIMEOUT, PROJECT_DIR, BatchSimulationEngine
from .gui_common import BackgroundTask
from .plant import (
    PLANT_MODE_AUTO,
    PLANT_MODE_LABELS,
    InvertedPendulumPlant,
    resolve_plant_params,
)
from .plotting import configure_matplotlib_fonts
from .runner import ControllerError, RemoteStudentController

LOG_DIR = os.path.join(PROJECT_DIR, "logs")


class BatchGradingWindow:
    def __init__(self, parent_gui, initial_folder="", preloaded_results=None):
        self.parent_gui = parent_gui
        self.win = tk.Toplevel(parent_gui.root)
        self.win.title("📁 폴더 내 학생 제어기(.py) 일괄 채점 결과 일람표 및 엑셀 저장")
        self.win.geometry("1380x720")
        self.win.minsize(1150, 600)

        self.folder_path = tk.StringVar(value=initial_folder)
        self.auto_sign_rescue_var = tk.BooleanVar(value=True)
        self.suppress_popup_var = tk.BooleanVar(value=True)
        self.batch_results = []
        self.batch_task = None
        self.win.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()

        if preloaded_results:
            self.populate_from_records(preloaded_results)

    def _build_ui(self):
        top_frame = ttk.LabelFrame(self.win, text="1. 제출 폴더 선택 및 채점 옵션 설정", padding=8)
        top_frame.pack(fill=tk.X, padx=10, pady=6)

        row1 = ttk.Frame(top_frame)
        row1.pack(fill=tk.X, pady=2)

        ttk.Label(row1, text="학생 제출 폴더 경로:").pack(side=tk.LEFT, padx=(0, 6))
        ent_folder = ttk.Entry(row1, textvariable=self.folder_path, width=65)
        ent_folder.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        tk.Button(
            row1, text="📂 폴더 찾아보기...", bg="#1976D2", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.select_folder
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            row1, text="🚀 폴더 내 전체 .py 고속 일괄 채점", bg="#6A1B9A", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.run_batch_evaluation
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            row1, text="💾 상세 성적표 엑셀(CSV) 저장", bg="#2E7D32", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.export_batch_csv
        ).pack(side=tk.LEFT, padx=4)

        row2 = ttk.Frame(top_frame)
        row2.pack(fill=tk.X, pady=(6, 2))

        ttk.Checkbutton(
            row2,
            text="진자 각도(θ) 반시계방향(+) 설계자 자동 감지 및 부호 반전 구제 채점 허용 (비고란에 자동 기록)",
            variable=self.auto_sign_rescue_var
        ).pack(side=tk.LEFT, padx=(0, 20))

        ttk.Checkbutton(
            row2,
            text="학생 파일 내 plt.show() 그래프 창 팝업 자동 차단 (무중단 고속 채점)",
            variable=self.suppress_popup_var
        ).pack(side=tk.LEFT)

        prog_frame = ttk.Frame(self.win, padding=(10, 2))
        prog_frame.pack(fill=tk.X)

        self.lbl_progress = ttk.Label(
            prog_frame, text="대기 중: 채점할 학생 .py 파일들이 들어있는 폴더를 선택하세요.",
            font=("맑은 고딕", 9, "bold"), foreground="#0D47A1"
        )
        self.lbl_progress.pack(anchor=tk.W)

        self.progress_bar = ttk.Progressbar(prog_frame, orient=tk.HORIZONTAL, mode="determinate")
        self.progress_bar.pack(fill=tk.X, pady=3)

        table_frame = ttk.LabelFrame(
            self.win,
            text="2. 일괄 채점 결과 일람표 (💡 행을 더블클릭하면 메인 시뮬레이터로 해당 학생 제어기를 즉시 불러와 애니메이션을 시연합니다)",
            padding=6
        )
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)

        columns = (
            "no", "filename", "status", "student_id", "student_name", "ctrl_type",
            "s1_score", "s1_ts", "s1_max_th",
            "s2_score", "s2_ts", "s2_max_th",
            "s3_score", "s3_ts", "s3_max_th",
            "pm_deg", "total_score", "grade", "remarks"
        )
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=18)

        col_specs = [
            ("no", "연번", 42, tk.CENTER),
            ("filename", "파일명", 145, tk.W),
            ("status", "상태", 70, tk.CENTER),
            ("student_id", "학번", 85, tk.CENTER),
            ("student_name", "성명", 75, tk.CENTER),
            ("ctrl_type", "제어기 유형", 150, tk.W),
            ("s1_score", "S1점수(35)", 72, tk.CENTER),
            ("s1_ts", "S1 Ts(s)", 65, tk.CENTER),
            ("s1_max_th", "S1 |θ|max", 72, tk.CENTER),
            ("s2_score", "S2점수(35)", 72, tk.CENTER),
            ("s2_ts", "S2 Ts(s)", 65, tk.CENTER),
            ("s2_max_th", "S2 |θ|max", 72, tk.CENTER),
            ("s3_score", "S3점수(30)", 72, tk.CENTER),
            ("s3_ts", "S3 Ts(s)", 65, tk.CENTER),
            ("s3_max_th", "S3 |θ|max", 72, tk.CENTER),
            ("pm_deg", "위상여유(PM)", 82, tk.CENTER),
            ("total_score", "총점(100)", 75, tk.CENTER),
            ("grade", "등급", 50, tk.CENTER),
            ("remarks", "판정 및 비고", 180, tk.W)
        ]

        for col_id, heading, width, anchor in col_specs:
            self.tree.heading(col_id, text=heading, command=lambda c=col_id: self.sort_tree_column(c, False))
            self.tree.column(col_id, width=width, anchor=anchor)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)

        for status, color in verdict.ROW_COLORS.items():
            self.tree.tag_configure(status, background=color)

        self.tree.bind("<Double-1>", self.on_row_double_click)

        bot_frame = ttk.Frame(self.win, padding=(10, 6))
        bot_frame.pack(fill=tk.X)

        self.lbl_stats = ttk.Label(
            bot_frame, text="통계 요약: 채점 전",
            font=("맑은 고딕", 9, "bold"), foreground="#333333"
        )
        self.lbl_stats.pack(side=tk.LEFT)

        tk.Button(
            bot_frame,
            text="🔍 선택한 학생 제어기를 메인 시뮬레이터로 불러와 애니메이션 보기",
            bg="#00695C", fg="white", font=("맑은 고딕", 9, "bold"),
            command=self.load_selected_to_main_simulator
        ).pack(side=tk.RIGHT, padx=4)

    def select_folder(self):
        folder = filedialog.askdirectory(title="학생 제어기(.py) 제출 폴더 선택")
        if folder:
            self.folder_path.set(folder)

    def _insert_record(self, rec):
        iid = str(len(self.batch_results))
        self.batch_results.append(rec)
        self.tree.insert(
            "", tk.END, iid=iid,
            values=(
                rec["no"], rec["filename"], rec["status"], rec["student_id"], rec["student_name"],
                rec["ctrl_type"],
                rec["s1_score"], rec["s1_ts"], rec["s1_max_th"],
                rec["s2_score"], rec["s2_ts"], rec["s2_max_th"],
                rec["s3_score"], rec["s3_ts"], rec["s3_max_th"],
                rec["pm_deg"], rec["total_score"], rec["grade"], rec["remarks"]
            ),
            tags=(rec["status"],)
        )
        self.progress_bar["value"] = len(self.batch_results)

    def _clear_records(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.batch_results = []

    def populate_from_records(self, records):
        self._clear_records()
        self.progress_bar["maximum"] = max(1, len(records))
        for rec in records:
            self._insert_record(rec)
        self._update_summary_statistics()
        self.lbl_progress.config(
            text=f"✅ 총 {len(self.batch_results)}개 학생 파일 채점 결과 로드 완료! (행 더블클릭 시 메인 화면 시연)"
        )

    def is_running(self):
        return self.batch_task is not None and not self.batch_task.finished

    def run_batch_evaluation(self):
        if self.is_running():
            return
        folder = self.folder_path.get().strip()
        if not folder or not os.path.isdir(folder):
            messagebox.showwarning("폴더 미선택", "유효한 학생 제출 폴더를 먼저 선택해 주세요.")
            return
        engine = self.parent_gui.make_engine()
        if engine is None:
            return

        files = engine.scan_python_files(folder)
        if not files:
            messagebox.showinfo("파일 없음", "선택한 폴더 내에 채점할 파이썬(.py) 파일이 없습니다.")
            return

        self._clear_records()
        self.progress_bar["maximum"] = len(files)
        self.progress_bar["value"] = 0

        allow_sign_rescue = self.auto_sign_rescue_var.get()
        suppress_plots = self.suppress_popup_var.get()
        log_dir = self.parent_gui.log_dir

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

        def on_item(item):
            if item[0] == "progress":
                self.lbl_progress.config(
                    text=f"채점 진행 중 ({item[1]}/{item[2]}): {os.path.basename(item[3])} ..."
                )
            else:
                self._insert_record(item[1])

        def on_done(_result, error):
            self._update_summary_statistics()
            if error is not None:
                self.lbl_progress.config(text=f"❌ 일괄 채점 중단: {type(error).__name__}: {error}")
            else:
                self.lbl_progress.config(
                    text=f"✅ 일괄 채점 완료: 총 {len(self.batch_results)}개 파일 평가 완료! (행 더블클릭 시 시뮬레이터 로드)"
                )

        self.batch_task = BackgroundTask(self.win, work, on_done=on_done, on_item=on_item)

    def _on_close(self):
        if self.is_running():
            self.batch_task.abort()
        self.win.destroy()

    def _update_summary_statistics(self):
        if not self.batch_results:
            return
        scores = np.array([r["total_score"] for r in self.batch_results], dtype=float)
        self.lbl_stats.config(
            text=f"📊 전체: {len(scores)}명 | {verdict.format_counts(self.batch_results)} | "
                 f"평균: {np.mean(scores):.1f}점 (표준편차: {np.std(scores):.1f}) | "
                 f"최고: {np.max(scores):.1f}점 | 최저: {np.min(scores):.1f}점"
        )

    def sort_tree_column(self, col, reverse):
        data = [(self.tree.set(k, col), k) for k in self.tree.get_children("")]
        try:
            data.sort(key=lambda t: float("-1" if t[0] == "-" else t[0].replace("°", "").replace("Inf", "999")), reverse=reverse)
        except ValueError:
            data.sort(key=lambda t: t[0], reverse=reverse)

        for index, (val, k) in enumerate(data):
            self.tree.move(k, "", index)
        self.tree.heading(col, command=lambda: self.sort_tree_column(col, not reverse))

    def on_row_double_click(self, event=None):
        self.load_selected_to_main_simulator()

    def load_selected_to_main_simulator(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showwarning("학생 미선택", "표에서 시뮬레이터로 불러올 학생 행을 먼저 선택해 주세요.")
            return
        rec = self.batch_results[int(sel[0])]
        if not rec["trajectories"]:
            messagebox.showwarning(
                "시뮬레이터 로드 불가",
                f"이 파일의 상태는 {rec['status']} 입니다.\n{rec['remarks']}"
            )
            return

        def on_loaded():
            gui = self.parent_gui
            gui.ctrl_mode_var.set(BuiltinControllers.MODE_STUDENT)
            gui.invert_theta_var.set(rec["invert_sign"])
            gui._sync_active_plant()
            gui.lbl_student_info.config(
                text=f"로드된 파일: {rec['filename']}\n"
                     f"학번: {rec['student_id']} | 성명: {rec['student_name']}\n"
                     f"제어기 유형: {rec['ctrl_type']} (총점: {rec['total_score']}점 / {rec['grade']} / {rec['status']})",
                foreground="#0D47A1"
            )
            gui.reset_simulation()
            gui.root.lift()
            gui.start_simulation()

        self.parent_gui.stop_sequential_batch_run()
        self.parent_gui.load_student_async(rec["filepath"], on_loaded)

    def export_batch_csv(self):
        if self.is_running():
            messagebox.showinfo("실행 중", "일괄 채점이 끝난 뒤에 저장해 주세요.")
            return
        if not self.batch_results:
            messagebox.showwarning("채점 데이터 없음", "저장할 채점 데이터가 없습니다.")
            return

        default_name = f"제어공학_도립진자_일괄채점성적표_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        filepath = filedialog.asksaveasfilename(
            title="상세 일괄 채점 성적표 엑셀(CSV) 저장",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("Excel CSV Files", "*.csv"), ("All Files", "*.*")]
        )
        if not filepath:
            return

        try:
            self.parent_gui.save_records_to_csv_file(self.batch_results, filepath)
        except OSError as e:
            messagebox.showerror("저장 실패", f"파일을 저장할 수 없습니다 (다른 프로그램에서 열려 있는지 확인):\n{e}")
            return
        messagebox.showinfo(
            "엑셀(CSV) 저장 완료",
            f"총 {len(self.batch_results)}명의 상세 채점 성적표가 저장되었습니다.\n\n저장 경로: {filepath}"
        )


# =====================================================================
# 6. 메인 GUI 시뮬레이터 클래스
# =====================================================================
class InvertedPendulumEvaluatorGUI:
    SEQ_SCENARIOS = [
        ("S1", "시나리오 1: 초기 각도 복원 (θ₀ = +15°, x_ref = 0m)", 15.0, 0.0),
        ("S2", "시나리오 2: 카트 스텝 위치 추종 (θ₀ = 0°, x_ref = +0.5m)", 0.0, 0.5),
        ("S3", "시나리오 3: 충격 외란 제거 (t = 2.0초에 +12N 외란 0.1초 인가)", 0.0, 0.0),
    ]

    def __init__(self, root):
        self.root = root
        self.root.title("제어공학 텀 프로젝트 - 도립 진자 제어기 통합 검증 및 순차 애니메이션 자동 채점 시뮬레이터 v3.1")
        self.root.geometry("1470x930")
        self.root.minsize(1280, 830)

        self.dt = 0.01          # 10ms (100Hz)
        self.sim_duration = 8.0 # 기본 시뮬레이션 종료 시간 (s)
        self.plant = InvertedPendulumPlant()
        self.builtin_ctrl = BuiltinControllers(dt=self.dt)
        self.student_ctrl = RemoteStudentController()
        self.load_task = None
        self.seq_task = None
        self.log_dir = LOG_DIR
        self.seq_logger = None
        self.run_failure = None   # 실행 중 제어기 오류/시간 초과의 판정(ERROR/TIMEOUT)

        self.is_running = False
        self.after_id = None

        self.seq_batch_active = False
        self.seq_folder_path = ""
        self.seq_file_list = []
        self.seq_current_idx = 0
        self.seq_scen_idx = 0
        self.seq_batch_records = []
        self.seq_transition_after_id = None

        self.t = 0.0
        self.state = np.array([0.0, 0.0, np.deg2rad(15.0), 0.0])
        self.x_ref = 0.0
        self.u_current = 0.0
        self.u_dist = 0.0
        self.curr_dist = 0.0
        self.dist_timer = 0.0
        self.failed_reason = None

        self.hist_t = []
        self.hist_x = []
        self.hist_xref = []
        self.hist_theta_deg = []
        self.hist_u = []

        self.grading_records = []

        self.timeout_var = tk.DoubleVar(value=DEFAULT_TIMEOUT)
        self.plant_mode_label_var = tk.StringVar(value=PLANT_MODE_LABELS[PLANT_MODE_AUTO])
        self.plant_token_warning = ""

        self._build_ui()
        self.reset_simulation()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        left_frame = ttk.Frame(main_pane, width=465)
        main_pane.add(left_frame, weight=0)

        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=1)

        self._build_left_panel(left_frame)
        self._build_right_panel(right_frame)

    def _build_left_panel(self, parent):
        sec1 = ttk.LabelFrame(parent, text="1. 제어기 선택 (근궤적·주파수·현대제어) 및 개별 파일 로드", padding=7)
        sec1.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(sec1, text="검증 제어기 모드 선택:").pack(anchor=tk.W)
        self.ctrl_mode_var = tk.StringVar(value=BuiltinControllers.MODE_RL)
        self.mode_combo = ttk.Combobox(
            sec1, textvariable=self.ctrl_mode_var,
            values=BuiltinControllers.ALL_MODES, state="readonly"
        )
        self.mode_combo.pack(fill=tk.X, pady=2)
        self.mode_combo.bind("<<ComboboxSelected>>", lambda e: (self._sync_active_plant(), self.reset_simulation()))

        btn_upload = tk.Button(
            sec1, text="📂 개별 학생 제어기 파이썬 파일(.py) 불러오기",
            bg="#1976D2", fg="white", font=("맑은 고딕", 9, "bold"),
            command=self.upload_student_file
        )
        btn_upload.pack(fill=tk.X, pady=2)

        btn_analyze_tf = tk.Button(
            sec1, text="📊 현재 제어기 근궤적 / 보드·나이퀴스트 선도 분석 창 열기",
            bg="#00695C", fg="white", font=("맑은 고딕", 9, "bold"),
            command=self.open_classical_analysis_window
        )
        btn_analyze_tf.pack(fill=tk.X, pady=2)

        self.lbl_student_info = ttk.Label(
            sec1,
            text="로드된 학생 파일: 없음 (내장 제어기 선택 중)\n학번/성명: - | 제어기 유형: -",
            foreground="#333333", justify=tk.LEFT
        )
        self.lbl_student_info.pack(anchor=tk.W, pady=2)

        self.invert_theta_var = tk.BooleanVar(value=False)
        chk_sign = ttk.Checkbutton(
            sec1,
            text="학생 제어기 각도(θ) 부호 반전 적용 (반시계방향을 +로 설계한 경우)",
            variable=self.invert_theta_var
        )
        chk_sign.pack(anchor=tk.W, pady=(2, 0))

        sec2 = ttk.LabelFrame(parent, text="2. 시험 시나리오 및 외란 설정", padding=7)
        sec2.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(sec2, text="표준 평가 시나리오 프리셋:").pack(anchor=tk.W)
        self.scenario_var = tk.StringVar(value="시나리오 1: 초기 각도 복원 (θ₀ = +15°, x_ref = 0m)")
        scenarios = [
            "시나리오 1: 초기 각도 복원 (θ₀ = +15°, x_ref = 0m)",
            "시나리오 2: 카트 스텝 위치 추종 (θ₀ = 0°, x_ref = +0.5m)",
            "시나리오 3: 충격 외란 제거 (t = 2.0초에 +12N 외란 0.1초 인가)",
            "사용자 직접 설정 (아래 슬라이더 값 사용)"
        ]
        self.scenario_combo = ttk.Combobox(
            sec2, textvariable=self.scenario_var, values=scenarios, state="readonly"
        )
        self.scenario_combo.pack(fill=tk.X, pady=2)
        self.scenario_combo.bind("<<ComboboxSelected>>", self.on_scenario_change)

        grid_f = ttk.Frame(sec2)
        grid_f.pack(fill=tk.X, pady=2)

        ttk.Label(grid_f, text="초기 각도 θ₀ (°):").grid(row=0, column=0, sticky=tk.W)
        self.init_theta_var = tk.DoubleVar(value=15.0)
        sc_theta = tk.Scale(
            grid_f, from_=-35.0, to=35.0, resolution=1.0, orient=tk.HORIZONTAL,
            variable=self.init_theta_var, length=185
        )
        sc_theta.grid(row=0, column=1, sticky=tk.EW, padx=4)

        ttk.Label(grid_f, text="목표 위치 x_ref (m):").grid(row=1, column=0, sticky=tk.W)
        self.xref_var = tk.DoubleVar(value=0.0)
        sc_xref = tk.Scale(
            grid_f, from_=-0.8, to=0.8, resolution=0.05, orient=tk.HORIZONTAL,
            variable=self.xref_var, length=185, command=self.on_xref_slider
        )
        sc_xref.grid(row=1, column=1, sticky=tk.EW, padx=4)

        dist_f = ttk.Frame(sec2)
        dist_f.pack(fill=tk.X, pady=(3, 0))
        tk.Button(
            dist_f, text="⚡ 좌측 충격 외란 (-12N)", bg="#FFF3E0",
            command=lambda: self.apply_manual_disturbance(-12.0)
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 2))
        tk.Button(
            dist_f, text="⚡ 우측 충격 외란 (+12N)", bg="#FFF3E0",
            command=lambda: self.apply_manual_disturbance(12.0)
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 0))

        sec3 = ttk.LabelFrame(parent, text="3. 시뮬레이션 제어 및 폴더 전체 자동 실행·채점", padding=7)
        sec3.pack(fill=tk.X, pady=(0, 5))

        ctrl_btn_f = ttk.Frame(sec3)
        ctrl_btn_f.pack(fill=tk.X, pady=2)

        tk.Button(
            ctrl_btn_f, text="▶ 시작 / 재개", bg="#2E7D32", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.start_simulation
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        tk.Button(
            ctrl_btn_f, text="⏸ 일시정지", bg="#F57C00", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.pause_simulation
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        tk.Button(
            ctrl_btn_f, text="↺ 초기화", bg="#616161", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self.reset_simulation
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        seq_frame = ttk.Frame(sec3)
        seq_frame.pack(fill=tk.X, pady=(5, 2))

        self.btn_seq_run = tk.Button(
            seq_frame,
            text="🎬 폴더 선택 ➔ 전 학생 순차 애니메이션 실행 및 자동 채점",
            bg="#D84315", fg="white", font=("맑은 고딕", 9, "bold"),
            command=self.start_sequential_folder_run
        )
        self.btn_seq_run.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))

        self.btn_seq_stop = tk.Button(
            seq_frame, text="⏹ 순차실행 중지", bg="#455A64", fg="white",
            font=("맑은 고딕", 9, "bold"), state=tk.DISABLED,
            command=self.stop_sequential_batch_run
        )
        self.btn_seq_stop.pack(side=tk.RIGHT)

        speed_f = ttk.Frame(sec3)
        speed_f.pack(fill=tk.X, pady=2)
        ttk.Label(speed_f, text="애니메이션 배속:").pack(side=tk.LEFT)
        self.anim_speed_var = tk.IntVar(value=3)
        ttk.Radiobutton(speed_f, text="1x", variable=self.anim_speed_var, value=1).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(speed_f, text="3x", variable=self.anim_speed_var, value=3).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(speed_f, text="5x", variable=self.anim_speed_var, value=5).pack(side=tk.LEFT, padx=4)

        self.lbl_seq_status = ttk.Label(
            sec3, text="순차 채점 상태: 대기 중", foreground="#BF360C", font=("맑은 고딕", 8, "bold")
        )
        self.lbl_seq_status.pack(anchor=tk.W, pady=(1, 3))

        tk.Button(
            sec3, text="📁 폴더 일괄 채점 성적표 대시보드 열기 (고속 스캔 / CSV 저장)",
            bg="#C62828", fg="white", font=("맑은 고딕", 9, "bold"),
            command=self.open_batch_grading_dashboard
        ).pack(fill=tk.X, pady=2)

        tk.Button(
            sec3, text="🏆 현재 로드된 제어기 3대 시나리오 즉시 채점 (100점 만점)",
            bg="#6A1B9A", fg="white", font=("맑은 고딕", 9, "bold"),
            command=self.run_full_auto_grading
        ).pack(fill=tk.X, pady=2)

        safety_f = ttk.Frame(sec3)
        safety_f.pack(fill=tk.X, pady=2)
        ttk.Label(safety_f, text="제한시간(s):").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Spinbox(
            safety_f, from_=5.0, to=600.0, increment=5.0, textvariable=self.timeout_var, width=5
        ).pack(side=tk.LEFT)

        plant_f = ttk.Frame(sec3)
        plant_f.pack(fill=tk.X, pady=(2, 0))
        ttk.Label(plant_f, text="플랜트 모드:").pack(side=tk.LEFT, padx=(0, 6))
        self.plant_mode_combo = ttk.Combobox(
            plant_f, textvariable=self.plant_mode_label_var,
            values=list(PLANT_MODE_LABELS.values()), state="readonly", width=18,
        )
        self.plant_mode_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.plant_mode_combo.bind("<<ComboboxSelected>>", self.on_plant_mode_change)

        sec4 = ttk.LabelFrame(parent, text="4. 실시간 성능 지표 및 순차 채점 누적 리포트", padding=6)
        sec4.pack(fill=tk.BOTH, expand=True)

        self.txt_report = tk.Text(
            sec4, height=11, width=46, font=("Consolas", 9),
            bg="#FAFAFA", relief=tk.SUNKEN
        )
        self.txt_report.pack(fill=tk.BOTH, expand=True)

    def _build_right_panel(self, parent):
        self.fig = plt.Figure(figsize=(9.6, 8.3), dpi=100)
        gs = self.fig.add_gridspec(
            3, 2, height_ratios=[1.35, 1.0, 1.0],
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

        self._init_plots()

    def _init_plots(self):
        self.ax_anim.clear()
        self.ax_anim.set_xlim(-1.45, 1.45)
        self.ax_anim.set_ylim(-0.35, 0.85)
        self.ax_anim.set_aspect("equal")
        self.ax_anim.grid(True, linestyle=":", alpha=0.6)
        self.ax_anim.set_title("도립 진자(Cart-Pole) 실시간 동역학 시뮬레이션", fontsize=11, fontweight="bold")
        self.ax_anim.set_xlabel("트랙 위치 x (m)")

        self.ax_anim.axhline(0.0, color="#424242", lw=2.5)
        self.ax_anim.axvline(-self.plant.x_max, color="#D32F2F", ls="--", lw=1.5, label="트랙 한계 (±1.2m)")
        self.ax_anim.axvline(self.plant.x_max, color="#D32F2F", ls="--", lw=1.5)

        self.target_line = self.ax_anim.axvline(0.0, color="#2E7D32", ls="-.", lw=1.8, label="목표 위치 (x_ref)")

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
        self.bob_patch = patches.Circle((0.0, 0.6), 0.045, fc="#BF360C", ec="black", lw=1.5, zorder=6)
        self.ax_anim.add_patch(self.bob_patch)

        self.force_line, = self.ax_anim.plot([], [], color="#1565C0", lw=3, zorder=7, label="제어 입력 F")
        self.dist_line, = self.ax_anim.plot([], [], color="#C62828", lw=3, zorder=7, label="외란 F_dist")

        self.status_text = self.ax_anim.text(
            -1.38, 0.66, "", fontsize=9.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFDE7", ec="#FBC02D")
        )
        self.ax_anim.legend(loc="upper right", fontsize=8)

        self.ax_x.clear()
        self.ax_x.set_title("카트 위치 응답 x(t)", fontsize=9.5, fontweight="bold")
        self.ax_x.set_ylabel("위치 (m)")
        self.ax_x.grid(True, ls=":", alpha=0.6)
        self.line_xref, = self.ax_x.plot([], [], "g--", lw=1.2, label="x_ref")
        self.line_x, = self.ax_x.plot([], [], "b-", lw=1.8, label="x(t)")
        self.ax_x.legend(loc="upper right", fontsize=8)

        self.ax_theta.clear()
        self.ax_theta.set_title("진자 각도 응답 θ(t) [선형 허용: ±20°]", fontsize=9.5, fontweight="bold")
        self.ax_theta.set_ylabel("각도 (deg)")
        self.ax_theta.axhline(20.0, color="r", ls=":", lw=1.0)
        self.ax_theta.axhline(-20.0, color="r", ls=":", lw=1.0)
        self.ax_theta.axhline(0.0, color="k", ls="--", lw=0.8)
        self.ax_theta.grid(True, ls=":", alpha=0.6)
        self.line_theta, = self.ax_theta.plot([], [], color="#D84315", lw=1.8, label="θ(t)")

        self.ax_u.clear()
        self.ax_u.set_title("제어 입력 힘 u(t) [포화 한계: ±20N]", fontsize=9.5, fontweight="bold")
        self.ax_u.set_xlabel("시간 (s)")
        self.ax_u.set_ylabel("힘 (N)")
        self.ax_u.axhline(self.plant.u_max, color="r", ls=":", lw=1.0)
        self.ax_u.axhline(-self.plant.u_max, color="r", ls=":", lw=1.0)
        self.ax_u.grid(True, ls=":", alpha=0.6)
        self.line_u, = self.ax_u.plot([], [], color="#6A1B9A", lw=1.5)

        self.ax_phase.clear()
        self.ax_phase.set_title("위상 궤적 (θ vs dθ/dt)", fontsize=9.5, fontweight="bold")
        self.ax_phase.set_xlabel("각도 θ (deg)")
        self.ax_phase.set_ylabel("각속도 dθ/dt (deg/s)")
        self.ax_phase.grid(True, ls=":", alpha=0.6)
        self.line_phase, = self.ax_phase.plot([], [], color="#00838F", lw=1.5)
        self.pt_phase, = self.ax_phase.plot([], [], "ro", markersize=5)

    def start_sequential_folder_run(self):
        self.stop_sequential_batch_run()
        folder = filedialog.askdirectory(title="순차 애니메이션 실행 및 채점할 학생 제출 폴더 선택")
        if not folder:
            return

        py_files = [os.path.basename(p) for p in BatchSimulationEngine.scan_python_files(folder)]
        if not py_files:
            messagebox.showinfo("파일 없음", "선택한 폴더에 실행할 학생 파이썬(.py) 파일이 없습니다.")
            return

        self.seq_folder_path = folder
        self.seq_file_list = py_files
        self.seq_current_idx = 0
        self.seq_scen_idx = 0
        self.seq_batch_records = []
        self.seq_batch_active = True
        self.seq_logger = self._open_logger(f"START 순차 채점 folder={folder!r} files={len(py_files)}")

        self.btn_seq_run.config(state=tk.DISABLED)
        self.btn_seq_stop.config(state=tk.NORMAL)

        _, init_label, init_theta, init_xref = self.SEQ_SCENARIOS[0]
        self.scenario_var.set(init_label)
        self.init_theta_var.set(init_theta)
        self.xref_var.set(init_xref)

        self.txt_report.delete("1.0", tk.END)
        self.txt_report.insert(
            tk.END,
            f"🎬 [순차 애니메이션 자동 채점 시작] 총 {len(py_files)}개 파일\n"
            f"==================================================\n"
        )

        self._run_next_student_in_sequence()

    # -----------------------------------------------------------------
    # 실행 로그 (일괄 실행과 같은 형식)
    # -----------------------------------------------------------------
    def _open_logger(self, header):
        try:
            logger = reporting.RunLogger(self.log_dir)
        except OSError:
            return None
        logger.write(header)
        return logger

    def _log_once(self, header, rec):
        logger = self._open_logger(header)
        if logger is not None:
            logger.record(rec)
            logger.close()

    def _close_seq_logger(self):
        if self.seq_logger is not None:
            done = len(self.seq_batch_records)
            self.seq_logger.write(f"END 순차 채점 {done}/{len(self.seq_file_list)} {verdict.format_counts(self.seq_batch_records)}")
            self.seq_logger.close()
            self.seq_logger = None

    def stop_sequential_batch_run(self):
        self._close_seq_logger()
        self.seq_batch_active = False
        self.seq_scen_idx = 0
        if self.seq_task is not None and not self.seq_task.finished:
            self.seq_task.abort()
        self.pause_simulation()
        if self.seq_transition_after_id is not None:
            self.root.after_cancel(self.seq_transition_after_id)
            self.seq_transition_after_id = None
        self.btn_seq_run.config(state=tk.NORMAL)
        self.btn_seq_stop.config(state=tk.DISABLED)
        self.lbl_seq_status.config(text="순차 채점 상태: 대기 중")

    def _run_next_student_in_sequence(self):
        if not self.seq_batch_active:
            return
        self.seq_scen_idx = 0

        if self.seq_current_idx >= len(self.seq_file_list):
            self._close_seq_logger()
            self.seq_batch_active = False
            self.btn_seq_run.config(state=tk.NORMAL)
            self.btn_seq_stop.config(state=tk.DISABLED)
            self.lbl_seq_status.config(
                text=f"✅ 순차 실행 완료! (총 {len(self.seq_batch_records)}명 채점 완료)"
            )
            self._finish_sequential_batch_run()
            return

        fname = self.seq_file_list[self.seq_current_idx]
        fpath = os.path.join(self.seq_folder_path, fname)
        no = self.seq_current_idx + 1
        total_cnt = len(self.seq_file_list)

        self.lbl_seq_status.config(
            text=f"🎬 순차 실행 중 ({no}/{total_cnt}): {fname} 애니메이션 시연 및 채점 중..."
        )

        engine = self.make_engine()
        if engine is None:
            self.stop_sequential_batch_run()
            return
        self.seq_task = BackgroundTask(
            self.root,
            lambda post, cancel: engine.evaluate_file(no, fpath, self.seq_folder_path, cancel=cancel),
            on_done=lambda rec, error: self._on_seq_record(no, total_cnt, fname, fpath, rec, error),
        )

    def _on_seq_record(self, no, total_cnt, fname, fpath, rec, error):
        if not self.seq_batch_active:
            return
        if error is not None or rec is None:
            self.stop_sequential_batch_run()
            if error is not None:
                messagebox.showerror("순차 실행 오류", f"{type(error).__name__}: {error}")
            return
        self.seq_batch_records.append(rec)
        if self.seq_logger is not None:
            self.seq_logger.record(rec)

        if not rec["trajectories"]:
            self.lbl_student_info.config(
                text=f"[{no}/{total_cnt}] 파일명: {fname}\n"
                     f"❌ {rec['status']} ({rec['remarks']})",
                foreground="#C62828"
            )
            self._append_seq_log_line(rec)
            self.seq_current_idx += 1
            self.seq_transition_after_id = self.root.after(900, self._run_next_student_in_sequence)
            return

        def on_loaded():
            if not self.seq_batch_active:
                return
            self.ctrl_mode_var.set(BuiltinControllers.MODE_STUDENT)
            self.invert_theta_var.set(rec["invert_sign"])
            self._sync_active_plant()
            self.lbl_student_info.config(
                text=f"🎬 [{no}/{total_cnt}] 파일: {fname}\n"
                     f"학번: {rec['student_id']} | 성명: {rec['student_name']}\n"
                     f"예상 총점: {rec['total_score']}점 ({rec['grade']}) | {rec['status']} | {rec['remarks']}",
                foreground="#0D47A1"
            )
            self._append_seq_log_line(rec)
            self.seq_scen_idx = 0
            self._start_seq_scenario()

        def on_error(_error):
            if not self.seq_batch_active:
                return
            self._append_seq_log_line(rec)
            self.seq_current_idx += 1
            self.seq_transition_after_id = self.root.after(700, self._run_next_student_in_sequence)

        self.load_student_async(fpath, on_loaded, on_error)

    def _start_seq_scenario(self):
        if not self.seq_batch_active:
            return
        scen_key, scen_label, theta0, xref = self.SEQ_SCENARIOS[self.seq_scen_idx]
        self.scenario_var.set(scen_label)
        self.init_theta_var.set(theta0)
        self.xref_var.set(xref)

        no = self.seq_current_idx + 1
        total_cnt = len(self.seq_file_list)
        fname = self.seq_file_list[self.seq_current_idx]
        self.lbl_seq_status.config(
            text=(
                f"🎬 순차 실행 중 ({no}/{total_cnt}): {fname} "
                f"[{scen_key} ({self.seq_scen_idx + 1}/{len(self.SEQ_SCENARIOS)})] 애니메이션 시연 중..."
            )
        )
        self.reset_simulation(keep_report=True)
        self.is_running = True
        self._sim_loop()

    def _append_seq_log_line(self, rec):
        line = (
            f"[{rec['no']:02d}] {rec['student_id']} {rec['student_name']:<6} | "
            f"S1:{rec['s1_score']:4.1f}(Ts:{rec['s1_ts']}s) "
            f"S2:{rec['s2_score']:4.1f} S3:{rec['s3_score']:4.1f} | "
            f"총점: {rec['total_score']:5.1f}점 ({rec['grade']}) {rec['status']} [{rec['remarks']}]\n"
        )
        self.txt_report.insert(tk.END, line)
        self.txt_report.see(tk.END)

    def _finish_sequential_batch_run(self):
        BatchGradingWindow(
            self,
            initial_folder=self.seq_folder_path,
            preloaded_results=self.seq_batch_records
        )
        if messagebox.askyesno(
            "순차 애니메이션 실행 및 채점 완료",
            f"폴더 내 총 {len(self.seq_batch_records)}명의 학생 제어기 애니메이션 검증과\n"
            f"3대 시나리오 자동 채점이 모두 완료되었습니다!\n\n"
            f"채점 성적표를 엑셀(CSV) 파일로 지금 바로 저장하시겠습니까?"
        ):
            default_name = f"제어공학_도립진자_순차채점성적표_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
            save_path = filedialog.asksaveasfilename(
                title="채점 성적표 엑셀(CSV) 저장",
                initialdir=self.seq_folder_path,
                initialfile=default_name,
                defaultextension=".csv",
                filetypes=[("Excel CSV Files", "*.csv")]
            )
            if save_path:
                self.save_records_to_csv_file(self.seq_batch_records, save_path)
                messagebox.showinfo("저장 완료", f"성적표가 성공적으로 저장되었습니다:\n{save_path}")

    def _current_plant_mode(self):
        sel_text = self.plant_mode_label_var.get()
        for mode, label in PLANT_MODE_LABELS.items():
            if label == sel_text:
                return mode
        return PLANT_MODE_AUTO

    def _sync_active_plant(self):
        mode = self.ctrl_mode_var.get()
        if mode == BuiltinControllers.MODE_STUDENT and self.student_ctrl.is_loaded:
            params, warn = resolve_plant_params(
                self._current_plant_mode(),
                filename_student_id=self.student_ctrl.filename_student_id,
                code_student_id=self.student_ctrl.student_id,
                plant_token=self.student_ctrl.plant_token,
            )
            self.plant = InvertedPendulumPlant.from_params(params)
            self.plant_token_warning = warn
        else:
            self.plant = InvertedPendulumPlant()
            self.plant_token_warning = ""

    def on_plant_mode_change(self, event=None):
        self._sync_active_plant()
        self.reset_simulation()

    def make_engine(self):
        """현재 화면 설정으로 채점 엔진 생성. 설정값이 잘못되면 None."""
        try:
            return BatchSimulationEngine(
                dt=self.dt, sim_duration=self.sim_duration,
                timeout=float(self.timeout_var.get()),
                plant_mode=self._current_plant_mode(),
            )
        except (tk.TclError, ValueError) as e:
            messagebox.showwarning("설정 오류", f"제한시간 값이 올바르지 않습니다: {e}")
            return None

    def is_loading(self):
        return self.load_task is not None and not self.load_task.finished

    def load_student_async(self, filepath, on_loaded, on_error=None):
        """학생 제어기를 격리 프로세스에 로드. 화면은 멈추지 않습니다."""
        if self.is_loading():
            return
        engine = self.make_engine()
        if engine is None:
            return
        self.pause_simulation()
        self.student_ctrl.timeout = engine.timeout
        self.lbl_student_info.config(text=f"로드 중: {os.path.basename(filepath)} ...", foreground="#0D47A1")

        def done(_result, error):
            if error is None:
                on_loaded()
                return
            status = getattr(error, "status", verdict.ERROR)
            self.lbl_student_info.config(
                text=f"❌ {status}: {os.path.basename(filepath)}\n{str(error)[:80]}", foreground="#C62828"
            )
            if on_error is not None:
                on_error(error)
            else:
                trace = getattr(error, "trace", "")
                self._log_once("개별 파일 로드 실패", engine.failure_record(
                    1, filepath, os.path.dirname(filepath), status, str(error), "로드 실패", detail=trace,
                ))
                messagebox.showerror(
                    "제어기 파일 로드 오류",
                    f"판정: {status}\n학생 제어기 파일을 불러오지 못했습니다:\n\n{error}\n\n{trace[-800:]}"
                )

        self.load_task = BackgroundTask(
            self.root,
            lambda post, cancel: self.student_ctrl.load_from_file(filepath, suppress_plots=True),
            on_done=done,
        )

    @staticmethod
    def save_records_to_csv_file(records, filepath):
        reporting.write_csv(records, filepath)

    def open_batch_grading_dashboard(self):
        self.stop_sequential_batch_run()
        BatchGradingWindow(self)

    def open_classical_analysis_window(self):
        mode = self.ctrl_mode_var.get()
        tf_info = None

        if mode == BuiltinControllers.MODE_STUDENT:
            if not self.student_ctrl.is_loaded:
                messagebox.showwarning(
                    "파일 미로드",
                    "먼저 학생 제어기(.py) 파일을 업로드하거나 내장 근궤적/주파수 제어기를 선택하세요."
                )
                return
            try:
                tf_info = self.student_ctrl.extract_student_classical_tf()
            except ControllerError as e:
                messagebox.showerror("제어기 실행 오류", f"판정: {e.status}\n{e}")
                return
            if tf_info is None:
                messagebox.showinfo(
                    "전달함수 파라미터 안내",
                    "업로드된 학생 파일에서 근궤적(RootLocusDesignParams) 또는 주파수 응답(FrequencyDesignParams) "
                    "전달함수 구조를 찾을 수 없어 내장 근궤적 제어기 기준으로 선도를 표시합니다."
                )
                tf_info = self.builtin_ctrl.get_classical_tf_polys(BuiltinControllers.MODE_RL)
        elif mode in (BuiltinControllers.MODE_RL, BuiltinControllers.MODE_FREQ):
            tf_info = self.builtin_ctrl.get_classical_tf_polys(mode)
        else:
            tf_info = self.builtin_ctrl.get_classical_tf_polys(BuiltinControllers.MODE_RL)

        win = tk.Toplevel(self.root)
        win.title(f"근궤적(Root Locus) 및 주파수 응답(Bode·Nyquist) 설계 검증 - {tf_info['title']}")
        win.geometry("1320x620")

        fig_an = plt.Figure(figsize=(13.0, 5.6), dpi=100)
        gs = fig_an.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 1.0], hspace=0.42, wspace=0.38)

        ax_rl = fig_an.add_subplot(gs[:, 0])
        ax_mag = fig_an.add_subplot(gs[0, 1])
        ax_pha = fig_an.add_subplot(gs[1, 1], sharex=ax_mag)
        ax_nyq = fig_an.add_subplot(gs[:, 2])

        num_3rd, den_3rd, num_2nd, den_2nd = self.plant.get_pendulum_tf_polys()
        b_th = tf_info["b_th"]
        a_th = tf_info["a_th"]
        b_th_unit = tf_info["b_th_unit"]
        K_theta = tf_info["K_theta"]

        B_L = np.convolve(num_3rd, b_th_unit)
        A_L = np.convolve(den_3rd, a_th)
        n_order = len(A_L) - 1
        pad_B = np.zeros(n_order + 1)
        pad_B[n_order + 1 - len(B_L):] = B_L

        k_max = max(2000.0, K_theta * 2.5)
        k_vals = np.concatenate([
            np.linspace(0.0, k_max * 0.1, 250),
            np.linspace(k_max * 0.1 + 0.5, k_max, 500)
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

        ol_poles = np.roots(A_L)
        ol_zeros = np.roots(B_L)
        cl_poles = np.roots(A_L + K_theta * pad_B)

        for j in range(n_order):
            ax_rl.plot(locus_roots[:, j].real, locus_roots[:, j].imag, lw=1.8)
        ax_rl.plot(ol_poles.real, ol_poles.imag, "rx", ms=9, mew=2, label="개루프 극점 (×)")
        ax_rl.plot(ol_zeros.real, ol_zeros.imag, "bo", ms=7, mfc="none", mew=2, label="개루프 영점 (○)")
        ax_rl.plot(cl_poles.real, cl_poles.imag, "ks", ms=7, label=f"설계 폐루프 극점 (K={K_theta:.0f})")
        ax_rl.axvline(0.0, color="k", lw=1.1)
        ax_rl.axvline(-0.8, color="g", ls="--", lw=1.1, label="Ts ≤ 5s 경계 (Re=-0.8)")
        ax_rl.set_xlim(-20.0, 8.0)
        ax_rl.set_ylim(-16.0, 16.0)
        ax_rl.grid(True, ls=":", alpha=0.6)
        ax_rl.set_title("1. 내부 루프 근궤적 (Root Locus)", fontweight="bold")
        ax_rl.set_xlabel("Real (s⁻¹)")
        ax_rl.set_ylabel("Imag (s⁻¹)")
        ax_rl.legend(loc="upper left", fontsize=8)

        w = np.logspace(-1, 2.7, 1800)
        s = 1j * w
        G_jw = np.polyval(num_2nd, s) / np.polyval(den_2nd, s)
        C_jw = np.polyval(b_th, s) / np.polyval(a_th, s)
        L_jw = C_jw * G_jw

        mag_G_db = 20.0 * np.log10(np.abs(G_jw))
        pha_G_deg = np.rad2deg(np.unwrap(np.angle(G_jw)))
        mag_L_db = 20.0 * np.log10(np.abs(L_jw))
        pha_L_deg = np.rad2deg(np.unwrap(np.angle(L_jw)))

        gc_idx = int(np.argmin(np.abs(mag_L_db)))
        w_gc = w[gc_idx]
        pm_deg = 180.0 + pha_L_deg[gc_idx]

        ax_mag.semilogx(w, mag_G_db, "k--", lw=1.2, label="보상 전 G(jω)")
        ax_mag.semilogx(w, mag_L_db, "b-", lw=1.8, label="보상 후 L(jω)=C(jω)G(jω)")
        ax_mag.axhline(0.0, color="r", ls=":", lw=1.0)
        ax_mag.plot(w_gc, 0.0, "ro", ms=6, label=f"ω_gc = {w_gc:.2f} rad/s")
        ax_mag.set_title("2. 보드 선도 (Bode Plot)", fontweight="bold")
        ax_mag.set_ylabel("크기 (dB)")
        ax_mag.grid(True, which="both", ls=":", alpha=0.6)
        ax_mag.legend(loc="upper right", fontsize=8)

        ax_pha.semilogx(w, pha_G_deg, "k--", lw=1.2)
        ax_pha.semilogx(w, pha_L_deg, "b-", lw=1.8)
        ax_pha.axhline(-180.0, color="r", ls=":", lw=1.0)
        ax_pha.plot([w_gc, w_gc], [-180.0, pha_L_deg[gc_idx]], "r-", lw=2.2, label=f"PM = {pm_deg:.1f}°")
        ax_pha.plot(w_gc, pha_L_deg[gc_idx], "ro", ms=6)
        ax_pha.set_xlabel("주파수 ω (rad/s)")
        ax_pha.set_ylabel("위상 (deg)")
        ax_pha.set_ylim(-210.0, -85.0)
        ax_pha.grid(True, which="both", ls=":", alpha=0.6)
        ax_pha.legend(loc="lower right", fontsize=8)

        ax_nyq.plot(L_jw.real, L_jw.imag, "b-", lw=1.8, label="L(jω), ω > 0")
        ax_nyq.plot(L_jw.real, -L_jw.imag, "c--", lw=1.3, label="L(-jω), ω < 0")
        ax_nyq.plot(-1.0, 0.0, "r+", ms=13, mew=2.5, label="임계점 (-1, j0)")
        th_c = np.linspace(0, 2 * np.pi, 180)
        ax_nyq.plot(np.cos(th_c), np.sin(th_c), "k:", lw=1.0, alpha=0.6, label="단위원 (|L|=1)")
        ax_nyq.set_xlim(-3.5, 1.5)
        ax_nyq.set_ylim(-2.5, 2.5)
        ax_nyq.set_aspect("equal")
        ax_nyq.axhline(0.0, color="k", lw=0.8)
        ax_nyq.axvline(0.0, color="k", lw=0.8)
        ax_nyq.grid(True, ls=":", alpha=0.6)
        ax_nyq.set_title("3. 나이퀴스트 선도 (P=1, N=-1 검증)", fontweight="bold")
        ax_nyq.set_xlabel("Re{L(jω)}")
        ax_nyq.set_ylabel("Im{L(jω)}")
        ax_nyq.legend(loc="lower left", fontsize=8)

        fig_an.suptitle(
            f"[{tf_info['title']}]  이득교차주파수 ω_gc = {w_gc:.2f} rad/s | 위상여유 PM = {pm_deg:.1f}°",
            fontsize=11, fontweight="bold"
        )

        canvas_an = FigureCanvasTkAgg(fig_an, master=win)
        canvas_an.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        canvas_an.draw()

    def upload_student_file(self):
        self.stop_sequential_batch_run()
        filepath = filedialog.askopenfilename(
            title="학생 제어기 파이썬 파일(.py) 선택",
            filetypes=[("Python Files", "*.py"), ("All Files", "*.*")]
        )
        if not filepath:
            return

        def on_loaded():
            self.ctrl_mode_var.set(BuiltinControllers.MODE_STUDENT)
            self._sync_active_plant()
            warn_line = f"\n⚠️ {self.plant_token_warning}" if self.plant_token_warning else ""
            self.lbl_student_info.config(
                text=f"로드된 파일: {os.path.basename(filepath)}\n"
                     f"학번: {self.student_ctrl.student_id} | 성명: {self.student_ctrl.student_name}\n"
                     f"제어기 유형: {self.student_ctrl.controller_type}{warn_line}",
                foreground="#0D47A1"
            )
            self.reset_simulation()
            messagebox.showinfo(
                "학생 제어기 로드 완료",
                f"학생 제어기가 정상적으로 로드되었습니다.\n\n"
                f"• 학번: {self.student_ctrl.student_id}\n"
                f"• 성명: {self.student_ctrl.student_name}\n"
                f"• 제어기 유형: {self.student_ctrl.controller_type}\n"
                f"• 적용 플랜트: {self.plant.summary_str()}"
                + (f"\n• 경고: {self.plant_token_warning}" if self.plant_token_warning else "")
            )

        self.load_student_async(filepath, on_loaded)

    def on_scenario_change(self, event=None):
        scen = self.scenario_var.get()
        if scen.startswith("시나리오 1"):
            self.init_theta_var.set(15.0)
            self.xref_var.set(0.0)
        elif scen.startswith("시나리오 2"):
            self.init_theta_var.set(0.0)
            self.xref_var.set(0.5)
        elif scen.startswith("시나리오 3"):
            self.init_theta_var.set(0.0)
            self.xref_var.set(0.0)
        self.reset_simulation()

    def on_xref_slider(self, val):
        self.x_ref = float(val)
        self.target_line.set_xdata([self.x_ref, self.x_ref])
        if not self.is_running:
            self.canvas.draw_idle()

    def apply_manual_disturbance(self, force_val):
        self.u_dist = force_val
        self.dist_timer = 0.12

    def compute_active_controller(self, t, state, x_ref, dt, override_mode=None):
        state_for_ctrl = state.copy()
        if self.invert_theta_var.get():
            state_for_ctrl[2] = -state_for_ctrl[2]
            state_for_ctrl[3] = -state_for_ctrl[3]

        mode = override_mode if override_mode is not None else self.ctrl_mode_var.get()
        if mode == BuiltinControllers.MODE_STUDENT:
            if not self.student_ctrl.is_loaded:
                raise RuntimeError("먼저 [학생 제어기 파이썬 파일 불러오기] 버튼으로 .py 파일을 업로드하세요.")
            return self.student_ctrl.compute(t, state_for_ctrl, x_ref, dt)
        else:
            return self.builtin_ctrl.compute(mode, t, state_for_ctrl, x_ref, dt)

    def reset_simulation(self, keep_report=False):
        self.pause_simulation()
        self.t = 0.0
        theta0_rad = np.deg2rad(self.init_theta_var.get())
        self.state = np.array([0.0, 0.0, theta0_rad, 0.0], dtype=float)
        self.x_ref = float(self.xref_var.get())
        self.u_current = 0.0
        self.u_dist = 0.0
        self.curr_dist = 0.0
        self.dist_timer = 0.0
        self.failed_reason = None
        self.run_failure = None

        self.builtin_ctrl.reset()
        if not self.is_loading():
            try:
                self.student_ctrl.reset()
            except ControllerError as e:
                self.failed_reason = f"제어기 초기화 오류: {e}"
                self.run_failure = e.status

        self.hist_t.clear()
        self.hist_x.clear()
        self.hist_xref.clear()
        self.hist_theta_deg.clear()
        self.hist_u.clear()

        self._record_step()
        self._update_graphics()
        if not keep_report:
            self._update_live_report()

    def start_simulation(self):
        if self.is_running or self.is_loading():
            return
        if self.t >= self.sim_duration or self.failed_reason is not None:
            self.reset_simulation()
        self.is_running = True
        self._sim_loop()

    def pause_simulation(self):
        self.is_running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def _sim_loop(self):
        if not self.is_running:
            return

        speed_mult = int(self.anim_speed_var.get())
        steps_per_frame = 3 * speed_mult
        active_duration = 4.5 if self.seq_batch_active else self.sim_duration

        for _ in range(steps_per_frame):
            if self.t >= active_duration or self.failed_reason is not None:
                self.is_running = False
                break

            scen = self.scenario_var.get()
            if scen.startswith("시나리오 3") and 2.0 <= self.t <= 2.1:
                curr_dist = 12.0
            elif self.dist_timer > 0.0:
                curr_dist = self.u_dist
                self.dist_timer = max(0.0, self.dist_timer - self.dt)
                if self.dist_timer == 0.0:
                    self.u_dist = 0.0
            else:
                curr_dist = 0.0
            self.curr_dist = curr_dist

            try:
                u_raw = self.compute_active_controller(self.t, self.state, self.x_ref, self.dt)
                if not np.isfinite(u_raw):
                    raise ValueError(f"제어기 출력이 유한하지 않습니다 (u = {u_raw})")
            except Exception as e:
                self.run_failure = getattr(e, "status", verdict.ERROR)
                label = "시간 초과" if self.run_failure == verdict.TIMEOUT else "런타임 오류"
                self.failed_reason = f"제어기 {label}: {e}"
                self.is_running = False
                if not self.seq_batch_active:
                    messagebox.showerror("제어기 실행 오류", f"판정: {self.run_failure}\n{e}")
                break

            self.state, self.u_current = self.plant.step_rk4(self.state, u_raw, curr_dist, self.dt)
            self.t += self.dt
            self._record_step()

            if abs(self.state[2]) > self.plant.fail_angle:
                self.failed_reason = f"진자 전도 발생 (|θ| > 65°, t={self.t:.2f}s)"
                self.is_running = False
                break
            if abs(self.state[0]) > self.plant.x_max:
                self.failed_reason = f"카트 트랙 이탈 (|x| > {self.plant.x_max}m, t={self.t:.2f}s)"
                self.is_running = False
                break

        self._update_graphics()
        if not self.seq_batch_active:
            self._update_live_report()

        if self.is_running:
            self.after_id = self.root.after(25, self._sim_loop)
        else:
            if self.seq_batch_active:
                if self.run_failure is None and self.seq_scen_idx + 1 < len(self.SEQ_SCENARIOS):
                    self.seq_scen_idx += 1
                    self.seq_transition_after_id = self.root.after(500, self._start_seq_scenario)
                else:
                    self.seq_scen_idx = 0
                    self.seq_current_idx += 1
                    self.seq_transition_after_id = self.root.after(800, self._run_next_student_in_sequence)

    def _record_step(self):
        self.hist_t.append(self.t)
        self.hist_x.append(self.state[0])
        self.hist_xref.append(self.x_ref)
        self.hist_theta_deg.append(np.rad2deg(self.state[2]))
        self.hist_u.append(self.u_current)

    def _update_graphics(self):
        x, x_dot, theta, theta_dot = self.state
        full_len = 2.0 * self.plant.l

        self.cart_patch.set_x(x - self.cart_w / 2.0)
        self.wheel_l.center = (x - 0.09, 0.03)
        self.wheel_r.center = (x + 0.09, 0.03)

        pivot_y = 0.03 + self.cart_h
        tip_x = x + full_len * np.sin(theta)
        tip_y = pivot_y + full_len * np.cos(theta)

        self.rod_line.set_data([x, tip_x], [pivot_y, tip_y])
        self.bob_patch.center = (tip_x, tip_y)
        self.target_line.set_xdata([self.x_ref, self.x_ref])

        f_scale = 0.015
        self.force_line.set_data([x, x + self.u_current * f_scale], [0.10, 0.10])
        if abs(self.curr_dist) > 0.1:
            self.dist_line.set_data([x, x + self.curr_dist * f_scale], [0.15, 0.15])
        else:
            self.dist_line.set_data([], [])

        if self.seq_batch_active and self.seq_Batch_has_current():
            cur_rec = self.seq_batch_records[-1]
            scen_key = self.SEQ_SCENARIOS[self.seq_scen_idx][0]
            head_lbl = (
                f"🎬 순차시연 [{cur_rec['no']}/{len(self.seq_file_list)}] "
                f"{cur_rec['student_id']} {cur_rec['student_name']} "
                f"({cur_rec['total_score']}점/{cur_rec['grade']}) | {scen_key}"
            )
        else:
            head_lbl = self.ctrl_mode_var.get().split("(")[0].strip()

        status_str = (
            f"[{head_lbl}]  t = {self.t:.2f} s | 카트 x = {x:+.3f} m (목표: {self.x_ref:+.2f} m)\n"
            f"진자 각도 θ = {np.rad2deg(theta):+.2f}° | 제어 입력 힘 u = {self.u_current:+.2f} N"
        )
        if self.failed_reason:
            status_str += f"\n[실패 판정] {self.failed_reason}"
        self.status_text.set_text(status_str)

        self.line_xref.set_data(self.hist_t, self.hist_xref)
        self.line_x.set_data(self.hist_t, self.hist_x)
        self.ax_x.set_xlim(0.0, max(2.0, self.t + 0.2))
        self.ax_x.set_ylim(-1.3, 1.3)

        self.line_theta.set_data(self.hist_t, self.hist_theta_deg)
        self.ax_theta.set_xlim(0.0, max(2.0, self.t + 0.2))
        max_th = max(25.0, np.max(np.abs(self.hist_theta_deg)) + 5.0)
        self.ax_theta.set_ylim(-max_th, max_th)

        self.line_u.set_data(self.hist_t, self.hist_u)
        self.ax_u.set_xlim(0.0, max(2.0, self.t + 0.2))
        self.ax_u.set_ylim(-self.plant.u_max - 3.0, self.plant.u_max + 3.0)

        if len(self.hist_t) > 1:
            theta_vel_deg = np.gradient(self.hist_theta_deg, self.dt)
            self.line_phase.set_data(self.hist_theta_deg, theta_vel_deg)
            self.pt_phase.set_data([self.hist_theta_deg[-1]], [theta_vel_deg[-1]])
            self.ax_phase.relim()
            self.ax_phase.autoscale_view()

        self.canvas.draw_idle()

    def seq_Batch_has_current(self):
        return len(self.seq_batch_records) > 0


    def evaluate_metrics(self, t_arr, x_arr, xref_arr, theta_deg_arr, u_arr, failed_reason, settle_start_t=0.0):
        engine = BatchSimulationEngine(
            dt=self.dt, sim_duration=self.sim_duration
        )
        return engine.evaluate_metrics(
            t_arr, x_arr, xref_arr, theta_deg_arr, u_arr, failed_reason, settle_start_t
        )

    def live_judgement(self, metrics):
        """실시간 실행의 판정. 아직 끝나지 않았으면 None."""
        if self.run_failure is not None:
            return verdict.Judgement(self.run_failure, (self.failed_reason,))
        if self.failed_reason is None and self.t < self.sim_duration - self.dt / 2:
            return None
        return verdict.judge_single_run(dict(metrics, failed_reason=self.failed_reason))

    def _update_live_report(self):
        m = self.evaluate_metrics(
            self.hist_t, self.hist_x, self.hist_xref,
            self.hist_theta_deg, self.hist_u, self.failed_reason
        )
        ts_str = f"{m['Ts']:.2f} s" if np.isfinite(m["Ts"]) else "미수렴 (>8s)"
        judgement = self.live_judgement(m)
        if judgement is None:
            verdict_text = "판정 전 (실행 중/일시정지)"
        elif judgement.status == verdict.PASS:
            verdict_text = "PASS (기준 충족)"
        else:
            verdict_text = f"{judgement.status} ({', '.join(judgement.reasons)})"

        plant_line = f" • 적용 플랜트     : {self.plant.summary_str()}\n"
        if self.plant_token_warning:
            plant_line += f" • ⚠️ 토큰 경고    : {self.plant_token_warning}\n"

        report = (
            f"============================================\n"
            f" [실시간 제어 성능 분석 리포트]\n"
            f"============================================\n"
            f" • 선택 제어기     : {self.ctrl_mode_var.get()[:24]}\n"
            f"{plant_line}"
            f" • 진행 시간       : {self.t:.2f} / {self.sim_duration:.1f} s\n"
            f" • 정착 시간 (Ts)  : {ts_str} (목표: ≤ 6.50 s)\n"
            f" • 최대 진자 각도  : {m['max_theta_deg']:.2f}° (선형한계: ≤ 20.0°)\n"
            f" • 최대 카트 변위  : {m['max_x']:.3f} m (트랙한계: ≤ 1.20 m)\n"
            f" • 위치 정상오차   : {m['ss_err_x']:.4f} m (목표: ≤ 0.02 m)\n"
            f" • 각도 정상오차   : {m['ss_err_theta']:.3f}° (목표: ≤ 1.00°)\n"
            f" • 제어 에너지(∫u²): {m['energy']:.1f} N²·s\n"
            f"--------------------------------------------\n"
            f" ▶ 현재 판정: {verdict_text}\n"
            f"============================================\n"
        )
        self.txt_report.delete("1.0", tk.END)
        self.txt_report.insert(tk.END, report)

    def run_full_auto_grading(self):
        self.stop_sequential_batch_run()
        engine = self.make_engine()
        if engine is None:
            return

        mode = self.ctrl_mode_var.get()
        invert = self.invert_theta_var.get()
        if mode == BuiltinControllers.MODE_STUDENT:
            if not self.student_ctrl.is_loaded:
                messagebox.showerror(
                    "자동 채점 오류", "먼저 [학생 제어기 파이썬 파일 불러오기] 버튼으로 .py 파일을 업로드하세요."
                )
                return
            path = self.student_ctrl.filepath
            self.txt_report.delete("1.0", tk.END)
            self.txt_report.insert(tk.END, "자동 채점 중...\n")

            def done(rec, error):
                if error is not None:
                    messagebox.showerror("자동 채점 오류", f"{type(error).__name__}: {error}")
                    return
                if rec is not None:
                    self._show_grading_result(rec)

            self.seq_task = BackgroundTask(
                self.root,
                lambda post, cancel: engine.evaluate_file(
                    1, path, os.path.dirname(path), allow_sign_rescue=False,
                    cancel=cancel, force_invert=invert,
                ),
                on_done=done,
            )
            return

        builtin = self.builtin_ctrl

        class _Builtin:
            def reset(self):
                builtin.reset()

            def compute(self, t, state, x_ref, dt):
                return builtin.compute(mode, t, state, x_ref, dt)

        result = engine.evaluate_loaded(_Builtin(), allow_sign_rescue=False, force_invert=invert)
        rec = engine.build_record(
            1, mode, "", "BENCHMARK", mode.split("(")[0].strip(), "내장 표준 제어기", result
        )
        self._show_grading_result(rec)

    def _show_grading_result(self, rec):
        status, remarks = rec["status"], rec["remarks"]
        # "PASS - PASS (정상)" 처럼 상태가 두 번 나오지 않게 함
        verdict_line = f"{status} {remarks[len(status):].strip()}" if remarks.startswith(status) else f"{status} - {remarks}"
        summary = (
            f"================ [자동 채점 성적표] ================\n"
            f"• 평가 대상 : {rec['student_id']} ({rec['student_name']})\n"
            f"• 제어기법  : {rec['ctrl_type']}\n"
            f"----------------------------------------------------\n"
            f"1. 초기 각도 복원 (θ₀=15°)   : {rec['s1_score']:4.1f} / 35.0점 (Ts={rec['s1_ts']}s, |θ|max={rec['s1_max_th']})\n"
            f"2. 스텝 위치 추종 (x_ref=0.5m): {rec['s2_score']:4.1f} / 35.0점 (Ts={rec['s2_ts']}s, |θ|max={rec['s2_max_th']})\n"
            f"3. 임펄스 외란 제거 (+12N)    : {rec['s3_score']:4.1f} / 30.0점 (Ts={rec['s3_ts']}s, |θ|max={rec['s3_max_th']})\n"
            f"----------------------------------------------------\n"
            f"★ 총점 : {rec['total_score']:.1f} / 100.0 점  ({rec['grade']})\n"
            f"★ 판정 : {verdict_line}\n"
            f"====================================================\n"
        )
        self.grading_records.append(rec)
        self._log_once("개별 즉시 채점", rec)
        self.txt_report.delete("1.0", tk.END)
        self.txt_report.insert(tk.END, summary)
        messagebox.showinfo("3대 시나리오 자동 채점 완료", summary)

    def _on_close(self):
        self.stop_sequential_batch_run()
        if self.is_loading():
            self.load_task.abort(timeout=2.0)
        self.student_ctrl.close()
        self.root.destroy()


def run_gui():
    configure_matplotlib_fonts()
    root = tk.Tk()
    InvertedPendulumEvaluatorGUI(root)
    root.mainloop()
