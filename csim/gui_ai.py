"""AI 진단 · 이상탐지 · 파라미터 최적화 · 강화학습 비교 전용 GUI 창."""
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import numpy as np

from .ai.advisor import generate_batch_ai_summary
from .ai.llm_coach import request_llm_code_review
from .ai.optimizer import BayesianControllerOptimizer, _ParamAdapter
from .ai.rl_controller import ResidualRLTrainer
from .builtin import BuiltinControllers
from .engine import BatchSimulationEngine
from .gui_common import BackgroundTask
from .plant import InvertedPendulumPlant


class AIAnalysisWindow:
    """일괄 시뮬레이션 결과의 AI 분석, BO 최적화, Residual RL 비교를 제공하는 팝업 창."""

    def __init__(self, parent, records, initial_dir=""):
        self.parent = parent
        self.records = list(records or [])
        self.initial_dir = initial_dir or os.getcwd()
        self.bg_task = None
        self.last_rl_controller = None

        self.win = tk.Toplevel(parent)
        self.win.title("AI 제어기 진단 · 이상탐지 · 자동 최적화 · 강화학습 비교")
        self.win.geometry("1260x780")
        self.win.minsize(1040, 640)
        self.win.protocol("WM_DELETE_WINDOW", self._on_close)

        self.nb = ttk.Notebook(self.win)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self._build_tab_diagnosis()
        self._build_tab_optimizer()
        self._build_tab_rl()

        if self.records:
            self._populate_diagnosis()

    def _on_close(self):
        if self.bg_task is not None and not self.bg_task.finished:
            self.bg_task.abort(timeout=2.0)
        self.win.destroy()

    # -----------------------------------------------------------------
    # 탭 1: AI 이상탐지 & 자연어 진단
    # -----------------------------------------------------------------
    def _build_tab_diagnosis(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="1. AI 이상탐지 및 자연어 진단")

        self.lbl_ai_summary = ttk.Label(
            tab, text="일괄 시뮬레이션을 먼저 실행하면 AI 이상탐지 및 자연어 진단이 표시됩니다.",
            font=("맑은 고딕", 9, "bold"), foreground="#1A237E",
        )
        self.lbl_ai_summary.pack(anchor=tk.W, pady=(0, 6))

        pane = ttk.PanedWindow(tab, orient=tk.VERTICAL)
        pane.pack(fill=tk.BOTH, expand=True)

        top = ttk.LabelFrame(pane, text="제어기별 AI 이상탐지 결과 (행 클릭 시 하단에 자연어 진단 및 개선 제안 표시)", padding=6)
        pane.add(top, weight=3)

        cols = ("file", "status", "score", "anom", "risk", "chatter", "sat", "os_th")
        self.diag_tree = ttk.Treeview(top, columns=cols, show="headings", height=11)
        specs = [
            ("file", "파일명", 220, tk.W),
            ("status", "판정", 70, tk.CENTER),
            ("score", "점수", 65, tk.CENTER),
            ("anom", "AI 이상 유형", 175, tk.CENTER),
            ("risk", "위험도(0-100)", 95, tk.CENTER),
            ("chatter", "채터링지수", 85, tk.CENTER),
            ("sat", "포화율(%)", 80, tk.CENTER),
            ("os_th", "최대각도(°)", 85, tk.CENTER),
        ]
        for cid, title, w, anc in specs:
            self.diag_tree.heading(cid, text=title)
            self.diag_tree.column(cid, width=w, anchor=anc)
        self.diag_tree.tag_configure("high", background="#FFCDD2")
        self.diag_tree.tag_configure("med", background="#FFF9C4")
        self.diag_tree.tag_configure("ok", background="#E8F5E9")
        self.diag_tree.bind("<<TreeviewSelect>>", self._on_diag_select)

        vsb = ttk.Scrollbar(top, orient="vertical", command=self.diag_tree.yview)
        self.diag_tree.configure(yscrollcommand=vsb.set)
        self.diag_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        bot = ttk.LabelFrame(pane, text="AI 자연어 종합 해석 및 맞춤형 개선 제안 (선택: Gemini API 심화 코드 첨삭)", padding=6)
        pane.add(bot, weight=2)

        llm_bar = ttk.Frame(bot)
        llm_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(llm_bar, text="Gemini API Key (선택):").pack(side=tk.LEFT, padx=(0, 4))
        self.gemini_key_var = tk.StringVar(value=os.environ.get("GEMINI_API_KEY", ""))
        ttk.Entry(llm_bar, textvariable=self.gemini_key_var, show="*", width=28).pack(side=tk.LEFT, padx=(0, 6))
        self.btn_llm_review = tk.Button(
            llm_bar, text="생성형 AI 1:1 코드 첨삭", bg="#1565C0", fg="white",
            font=("맑은 고딕", 8, "bold"), command=self._run_llm_review,
        )
        self.btn_llm_review.pack(side=tk.LEFT, padx=4)
        self.llm_consent_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            llm_bar, text="코드·채점결과의 Google 전송에 동의 (학번·성명은 가명 처리)", variable=self.llm_consent_var,
        ).pack(side=tk.LEFT, padx=4)
        self.lbl_llm_status = ttk.Label(llm_bar, text="키 미입력 시 로컬 오프라인 AI 진단 엔진 사용", foreground="#546E7A", font=("맑은 고딕", 8))
        self.lbl_llm_status.pack(side=tk.LEFT, padx=8)

        txt_box = ttk.Frame(bot)
        txt_box.pack(fill=tk.BOTH, expand=True)
        self.txt_ai_feedback = tk.Text(txt_box, font=("맑은 고딕", 9), bg="#FAFAFA", wrap=tk.WORD)
        f_vsb = ttk.Scrollbar(txt_box, orient="vertical", command=self.txt_ai_feedback.yview)
        self.txt_ai_feedback.configure(yscrollcommand=f_vsb.set)
        self.txt_ai_feedback.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        f_vsb.pack(side=tk.RIGHT, fill=tk.Y)

        self._diag_items = []

    def _populate_diagnosis(self):
        summary = generate_batch_ai_summary(self.records)
        self._diag_items = summary["per_file"]
        self.lbl_ai_summary.config(
            text=(
                f"전체 {summary['n_total']}개 | PASS {summary['n_pass']}개 | "
                f"평균 {summary['avg_score']:.1f}점 | AI 이상/주의 감지: {summary['n_anomaly']}개"
            )
        )
        for item in self.diag_tree.get_children():
            self.diag_tree.delete(item)
        for idx, it in enumerate(self._diag_items):
            feat = it["features"]
            tag = "high" if it["risk_score"] >= 60 else ("med" if it["risk_score"] >= 35 else "ok")
            self.diag_tree.insert(
                "", tk.END, iid=str(idx),
                values=(
                    it["filename"], it["status"], f"{it['total_score']:.1f}",
                    it["anomaly_label"], f"{it['risk_score']:.1f}",
                    f"{feat['chattering_index']:.3f}", f"{feat['saturation_ratio']*100:.1f}",
                    f"{feat['max_overshoot_theta']:.1f}",
                ),
                tags=(tag,),
            )
        if self._diag_items:
            self.diag_tree.selection_set("0")
            self._on_diag_select()

    def _on_diag_select(self, event=None):
        sel = self.diag_tree.selection()
        if not sel:
            return
        it = self._diag_items[int(sel[0])]
        self.txt_ai_feedback.delete("1.0", tk.END)
        self.txt_ai_feedback.insert(tk.END, it["feedback_text"])

    def _run_llm_review(self):
        sel = self.diag_tree.selection()
        if not sel:
            messagebox.showinfo("선택 필요", "코드 첨삭을 실행할 학생 행을 먼저 선택하세요.")
            return
        idx = int(sel[0])
        rec = self.records[idx]
        key = self.gemini_key_var.get().strip()
        consent = bool(self.llm_consent_var.get())
        self.btn_llm_review.config(state=tk.DISABLED)
        self.lbl_llm_status.config(text="생성형 AI 1:1 코드 첨삭 요청 중...")

        def work(post, cancel):
            return request_llm_code_review(rec, api_key=key, consent=consent)

        def on_done(res, err):
            self.btn_llm_review.config(state=tk.NORMAL)
            if err is not None:
                self.lbl_llm_status.config(text=f"오류: {err}")
                return
            self.lbl_llm_status.config(text=res["note"])
            self.txt_ai_feedback.delete("1.0", tk.END)
            self.txt_ai_feedback.insert(tk.END, f"[{res['note']}]\n\n{res['text']}")

        self.bg_task = BackgroundTask(self.win, work, on_done=on_done)

    # -----------------------------------------------------------------
    # 탭 2: AI Bayesian Optimization 파라미터 자동 최적화
    # -----------------------------------------------------------------
    def _build_tab_optimizer(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="2. AI 파라미터 자동 최적화 (Bayesian Opt)")

        ctrl = ttk.Frame(tab)
        ctrl.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(ctrl, text="최적화 대상 제어기:").pack(side=tk.LEFT, padx=(0, 6))
        self.opt_type_var = tk.StringVar(value="pid")
        ttk.Combobox(
            ctrl, textvariable=self.opt_type_var,
            values=["pid", "state_space", "root_locus"], state="readonly", width=15,
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(ctrl, text="BO 반복 횟수:").pack(side=tk.LEFT, padx=(0, 4))
        self.opt_iter_var = tk.IntVar(value=18)
        ttk.Spinbox(ctrl, from_=6, to=60, increment=4, textvariable=self.opt_iter_var, width=5).pack(side=tk.LEFT, padx=(0, 10))

        self.btn_run_opt = tk.Button(
            ctrl, text="AI 자동 최적화 실행 (GP-EI)", bg="#6A1B9A", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self._run_bo_optimization,
        )
        self.btn_run_opt.pack(side=tk.LEFT, padx=4)

        self.lbl_opt_status = ttk.Label(ctrl, text="대기 중: 기존 제어기 vs AI 최적화 전후 성능을 비교합니다.", foreground="#0D47A1")
        self.lbl_opt_status.pack(side=tk.LEFT, padx=10)

        self.opt_fig = plt.Figure(figsize=(10.5, 5.8), dpi=96)
        self.opt_ax_conv = self.opt_fig.add_subplot(1, 3, 1)
        self.opt_ax_x = self.opt_fig.add_subplot(1, 3, 2)
        self.opt_ax_th = self.opt_fig.add_subplot(1, 3, 3)
        self.opt_canvas = FigureCanvasTkAgg(self.opt_fig, master=tab)
        self.opt_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.txt_opt_res = tk.Text(tab, height=5, font=("Consolas", 9), bg="#FAFAFA")
        self.txt_opt_res.pack(fill=tk.X, pady=(6, 0))

    def _run_bo_optimization(self):
        if self.bg_task is not None and not self.bg_task.finished:
            messagebox.showinfo("실행 중", "다른 AI 작업이 진행 중입니다.")
            return
        ctype = self.opt_type_var.get()
        n_iter = int(self.opt_iter_var.get())
        self.btn_run_opt.config(state=tk.DISABLED)
        self.lbl_opt_status.config(text=f"Bayesian Optimization 진행 중 ({ctype})...")

        def work(post, cancel):
            opt = BayesianControllerOptimizer(seed=42)
            res = opt.optimize(
                ctype, n_init=8, n_iter=n_iter,
                progress_cb=lambda cur, tot, best: post((cur, tot, best)),
            )
            # 전후 궤적 비교용 S2 시뮬레이션
            eng = BatchSimulationEngine(dt=0.01, sim_duration=8.0)
            init_vec = np.array(opt.PARAM_SPECS[ctype]["default_init"], dtype=float)
            best_vec = np.array([res.best_params[k] for k in opt.PARAM_SPECS[ctype]["names"]], dtype=float)
            _, _, tr_before, _ = eng.run_scenarios(_ParamAdapter(ctype, init_vec))
            _, _, tr_after, _ = eng.run_scenarios(_ParamAdapter(ctype, best_vec))
            return res, tr_before, tr_after

        def on_item(item):
            cur, tot, best = item
            self.lbl_opt_status.config(text=f"최적화 평가 중 ({cur}/{tot}) | 현재 최고 점수: {best:.1f}")

        def on_done(payload, err):
            self.btn_run_opt.config(state=tk.NORMAL)
            if err is not None:
                self.lbl_opt_status.config(text=f"오류: {err}")
                messagebox.showerror("최적화 오류", str(err))
                return
            res, tr_b, tr_a = payload
            self.lbl_opt_status.config(
                text=f"완료: {res.initial_score:.1f}점 -> {res.best_score:.1f}점 ({res.elapsed_s:.2f}s)"
            )
            for ax in (self.opt_ax_conv, self.opt_ax_x, self.opt_ax_th):
                ax.clear()
            self.opt_ax_conv.plot(res.history_scores, marker="o", ms=3, color="#6A1B9A")
            self.opt_ax_conv.set_title("BO 수렴 곡선 (최고 점수)")
            self.opt_ax_conv.set_xlabel("평가 횟수")
            self.opt_ax_conv.set_ylabel("3대 시나리오 총점")
            self.opt_ax_conv.grid(True, ls=":", alpha=0.6)

            self.opt_ax_x.plot(tr_b["S2"]["t"], tr_b["S2"]["x"], ls="--", color="#D32F2F", label=f"기존 ({res.initial_score:.1f}점)")
            self.opt_ax_x.plot(tr_a["S2"]["t"], tr_a["S2"]["x"], color="#2E7D32", lw=2, label=f"AI BO ({res.best_score:.1f}점)")
            self.opt_ax_x.axhline(0.5, color="k", ls=":", lw=1)
            self.opt_ax_x.set_title("S2 위치 추종 비교 x(t)")
            self.opt_ax_x.set_xlabel("시간 (s)")
            self.opt_ax_x.legend(fontsize=8)
            self.opt_ax_x.grid(True, ls=":", alpha=0.6)

            self.opt_ax_th.plot(tr_b["S2"]["t"], tr_b["S2"]["theta_deg"], ls="--", color="#D32F2F", label="기존")
            self.opt_ax_th.plot(tr_a["S2"]["t"], tr_a["S2"]["theta_deg"], color="#2E7D32", lw=2, label="AI BO")
            self.opt_ax_th.set_title("S2 진자 각도 비교 θ(t)")
            self.opt_ax_th.set_xlabel("시간 (s)")
            self.opt_ax_th.legend(fontsize=8)
            self.opt_ax_th.grid(True, ls=":", alpha=0.6)

            self.opt_fig.tight_layout()
            self.opt_canvas.draw_idle()

            self.txt_opt_res.delete("1.0", tk.END)
            self.txt_opt_res.insert(
                tk.END,
                f"[Bayesian Optimization 결과] 유형={res.controller_type} | 초기={res.initial_score:.1f}점 -> 최적={res.best_score:.1f}점 (+{res.best_score - res.initial_score:.1f}점)\n"
                f"최적 파라미터: {res.best_params}\n",
            )

        self.bg_task = BackgroundTask(self.win, work, on_done=on_done, on_item=on_item)

    # -----------------------------------------------------------------
    # 탭 3: 강화학습(ARS-Residual RL) 설계 및 기존 LQR 비교
    # -----------------------------------------------------------------
    def _build_tab_rl(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="3. 강화학습 제어기 설계 (ARS-Residual RL)")

        ctrl = ttk.Frame(tab)
        ctrl.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(ctrl, text="학습 반복 수:").pack(side=tk.LEFT, padx=(0, 4))
        self.rl_iter_var = tk.IntVar(value=20)
        ttk.Spinbox(ctrl, from_=5, to=60, increment=5, textvariable=self.rl_iter_var, width=5).pack(side=tk.LEFT, padx=(0, 10))

        self.btn_run_rl = tk.Button(
            ctrl, text="ARS-Residual RL 학습 및 LQR 비교", bg="#00695C", fg="white",
            font=("맑은 고딕", 9, "bold"), command=self._run_rl_training,
        )
        self.btn_run_rl.pack(side=tk.LEFT, padx=4)

        self.btn_export_rl = tk.Button(
            ctrl, text="학습된 RL 제어기 .py 내보내기", bg="#1565C0", fg="white",
            font=("맑은 고딕", 9, "bold"), state=tk.DISABLED, command=self._export_rl_file,
        )
        self.btn_export_rl.pack(side=tk.LEFT, padx=4)

        self.lbl_rl_status = ttk.Label(ctrl, text="대기 중: 대각도·강외란·섭동 환경에서 Residual RL 정책을 학습합니다.", foreground="#004D40")
        self.lbl_rl_status.pack(side=tk.LEFT, padx=10)

        self.rl_fig = plt.Figure(figsize=(10.5, 5.8), dpi=96)
        self.rl_ax_rew = self.rl_fig.add_subplot(1, 3, 1)
        self.rl_ax_th = self.rl_fig.add_subplot(1, 3, 2)
        self.rl_ax_x = self.rl_fig.add_subplot(1, 3, 3)
        self.rl_canvas = FigureCanvasTkAgg(self.rl_fig, master=tab)
        self.rl_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _run_rl_training(self):
        if self.bg_task is not None and not self.bg_task.finished:
            messagebox.showinfo("실행 중", "다른 AI 작업이 진행 중입니다.")
            return
        iters = int(self.rl_iter_var.get())
        self.btn_run_rl.config(state=tk.DISABLED)
        self.lbl_rl_status.config(text="ARS-Residual RL 학습 중...")

        def work(post, cancel):
            trainer = ResidualRLTrainer(seed=42)
            res = trainer.train(
                iterations=iters, n_directions=10, n_elites=5,
                progress_cb=lambda it, tot, r: post((it, tot, r)),
            )
            # 가혹 평가 조건(초기각도 28°, 외란 18N, +12% 섭동)에서 기존 LQR vs Residual RL 비교
            plant = InvertedPendulumPlant(M=0.56, m=0.224, b=0.09, l=0.33, I=0.007)
            bc = BuiltinControllers(dt=0.01)

            def sim(ctrl_fn):
                s = np.array([0.0, 0.0, np.deg2rad(28.0), 0.0], dtype=float)
                ts, xs, ths = [], [], []
                for step in range(600):
                    t = step * 0.01
                    ts.append(t)
                    xs.append(s[0])
                    ths.append(np.rad2deg(s[2]))
                    u_dist = 18.0 if 2.0 <= t <= 2.1 else 0.0
                    u = ctrl_fn(t, s, 0.0, 0.01)
                    s, _ = plant.step_rk4(s, u, u_dist, 0.01)
                    if abs(s[2]) > plant.fail_angle or abs(s[0]) > plant.x_max:
                        break
                return np.array(ts), np.array(xs), np.array(ths)

            lqr_traj = sim(lambda t, s, xr, dt: bc.compute(BuiltinControllers.MODE_LQR, t, s, xr, dt))
            rl_traj = sim(res.controller.compute)
            return res, lqr_traj, rl_traj

        def on_item(item):
            it, tot, r = item
            self.lbl_rl_status.config(text=f"RL 학습 진행 ({it}/{tot}) | 최고 보상: {r:.2f}")

        def on_done(payload, err):
            self.btn_run_rl.config(state=tk.NORMAL)
            if err is not None:
                self.lbl_rl_status.config(text=f"오류: {err}")
                messagebox.showerror("RL 학습 오류", str(err))
                return
            res, (tl, xl, thl), (tr, xr, thr) = payload
            self.last_rl_controller = res.controller
            self.btn_export_rl.config(state=tk.NORMAL)
            self.lbl_rl_status.config(
                text=f"학습 완료: 보상 {res.baseline_reward:.2f} -> {res.best_reward:.2f} ({res.elapsed_s:.2f}s)"
            )
            for ax in (self.rl_ax_rew, self.rl_ax_th, self.rl_ax_x):
                ax.clear()
            self.rl_ax_rew.plot(res.history_rewards, color="#00695C", lw=2)
            self.rl_ax_rew.set_title("ARS 학습 보상 곡선")
            self.rl_ax_rew.set_xlabel("Iteration")
            self.rl_ax_rew.grid(True, ls=":", alpha=0.6)

            self.rl_ax_th.plot(tl, thl, ls="--", color="#D32F2F", label="기존 LQR")
            self.rl_ax_th.plot(tr, thr, color="#00695C", lw=2, label="AI Residual RL")
            self.rl_ax_th.set_title("가혹조건(28°+18N+섭동) 각도 θ(t)")
            self.rl_ax_th.set_xlabel("시간 (s)")
            self.rl_ax_th.legend(fontsize=8)
            self.rl_ax_th.grid(True, ls=":", alpha=0.6)

            self.rl_ax_x.plot(tl, xl, ls="--", color="#D32F2F", label="기존 LQR")
            self.rl_ax_x.plot(tr, xr, color="#00695C", lw=2, label="AI Residual RL")
            self.rl_ax_x.set_title("가혹조건 카트 위치 x(t)")
            self.rl_ax_x.set_xlabel("시간 (s)")
            self.rl_ax_x.legend(fontsize=8)
            self.rl_ax_x.grid(True, ls=":", alpha=0.6)

            self.rl_fig.tight_layout()
            self.rl_canvas.draw_idle()

        self.bg_task = BackgroundTask(self.win, work, on_done=on_done, on_item=on_item)

    def _export_rl_file(self):
        if self.last_rl_controller is None:
            return
        path = filedialog.asksaveasfilename(
            title="AI 강화학습 제어기(.py) 저장",
            initialdir=self.initial_dir,
            initialfile="20269999_AI_ResidualRL_controller.py",
            defaultextension=".py",
            filetypes=[("Python Files", "*.py")],
        )
        if not path:
            return
        self.last_rl_controller.export_student_controller_file(path)
        messagebox.showinfo("저장 완료", f"AI 강화학습 제어기 파일이 생성되었습니다:\n{path}")
