"""GUI의 나머지 버튼·메뉴가 예외 없이 동작하는지 확인 (애니메이션, 선도, 저장, 내장 제어기 등)."""
import os
import shutil
import tkinter as tk

import pytest

import conftest as c
from csim import gui_batch, gui_single, verdict
from csim.builtin import BuiltinControllers
from test_gui import (dialogs, no_callback_errors, pump, report_text, single,  # noqa: F401
                      tk_root, tree_statuses, upload, window)

pytestmark = pytest.mark.gui

MOCKS = os.path.join(c.PROJECT_DIR, "test_submissions")
ROOT_LOCUS = "20261002_이근궤_root_locus.py"
STATE_SPACE = "20261001_김상태_state_space.py"


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "subs"
    path.mkdir()
    shutil.copy(os.path.join(MOCKS, STATE_SPACE), path)
    shutil.copy(os.path.join(MOCKS, ROOT_LOCUS), path)
    (path / "z_hang.py").write_text(c.HANG["hang_compute"], encoding="utf-8")
    return path


def popups(window):
    found = []
    stack = [window]
    while stack:
        for child in stack.pop().winfo_children():
            stack.append(child)
            if isinstance(child, tk.Toplevel):
                found.append(child)
    for win in found:
        win.withdraw()
    return found


def close_popups(window):
    window.update()
    for win in popups(window):
        win.destroy()


def test_batch_window_actions(window, folder, tmp_path, monkeypatch, dialogs):
    gui = gui_batch.FolderBatchSimulatorGUI(window, str(folder))
    gui.log_dir = str(tmp_path / "logs")
    gui.timeout_var.set(4.0)
    gui.run_batch_simulation()
    pump(window, lambda: not gui.is_batch_running())
    assert tree_statuses(gui.tree) == [verdict.PASS, verdict.PASS, verdict.TIMEOUT]

    for col in gui.tree["columns"]:
        gui.sort_tree_column(col, False)
        gui.sort_tree_column(col, True)

    gui.tree.selection_set("1")
    for label in gui.SCENARIO_LABELS.values():
        gui.scen_combo.set(label)
        gui.on_scenario_changed()
    gui.tree.selection_set(("0", "1", "2"))
    gui.plot_multi_comparison()
    window.update()

    gui.anim_speed_var.set(5)
    gui.tree.selection_set("0")
    gui.start_selected_animation()
    assert gui.anim_running
    pump(window, lambda: not gui.anim_running)
    gui.start_sequential_animation()
    gui.pause_animation()
    assert not gui.anim_running
    gui.start_sequential_animation()
    assert gui.anim_seq_queue == [(0, "S1"), (0, "S2"), (0, "S3"), (1, "S1"), (1, "S2"), (1, "S3")]
    pump(window, lambda: not gui.anim_running)
    assert gui.anim_seq_pos == 6
    assert gui._current_scenario_key() == "S3"
    assert "S1~S3" in gui.lbl_progress.cget("text")

    gui.tree.selection_set("2")   # 시간 초과 파일은 재생 불가 안내
    gui.start_selected_animation()
    assert not gui.anim_running and dialogs[-1][0] == "재생 불가"

    gui.tree.selection_set("1")
    gui.open_classical_analysis_window()
    assert popups(window)
    close_popups(window)

    png = tmp_path / "plot.png"
    monkeypatch.setattr(gui_batch.filedialog, "asksaveasfilename", lambda **kw: str(png))
    gui.export_png()
    assert png.stat().st_size > 1000

    gui.open_plagiarism_window()
    assert popups(window)
    report = popups(window)[0]
    report.update()
    close_popups(window)

    monkeypatch.setattr(gui_batch.filedialog, "askdirectory", lambda **kw: str(tmp_path))
    gui.select_folder()
    assert gui.folder_var.get() == str(tmp_path)
    gui._on_close()


@pytest.mark.parametrize("mode", [m for m in BuiltinControllers.ALL_MODES if m != BuiltinControllers.MODE_STUDENT])
def test_builtin_controllers(single, window, mode, dialogs):
    single.ctrl_mode_var.set(mode)
    single.reset_simulation()
    single.anim_speed_var.set(5)
    single.start_simulation()
    pump(window, lambda: single.t > 1.0 or not single.is_running, 30.0)
    single.apply_manual_disturbance(12.0)
    single.pause_simulation()
    assert not single.is_running and single.t > 1.0
    single.run_full_auto_grading()
    assert dialogs[-1][0] == "3대 시나리오 자동 채점 완료"
    # 단일 표준 채점 기준: PID 71.7점 WARN, 불량 예시 14.0점 FAIL, 나머지 100점 PASS
    score, status = ("71.7", verdict.WARN) if "PID" in mode else (
        ("14.0", verdict.FAIL) if "불량" in mode else ("100.0", verdict.PASS))
    assert f"★ 총점 : {score} " in report_text(single), report_text(single)
    assert f"★ 판정 : {status} " in report_text(single), report_text(single)
    single.open_classical_analysis_window()
    close_popups(window)


def test_single_window_controls(single, window, folder, monkeypatch, dialogs):
    for scenario in single.scenario_combo["values"]:
        single.scenario_var.set(scenario)
        single.on_scenario_change()
    single.on_xref_slider("0.3")
    assert single.x_ref == 0.3

    upload(single, window, monkeypatch, folder / ROOT_LOCUS)
    single.start_simulation()
    pump(window, lambda: single.t > 0.5, 30.0)
    single.apply_manual_disturbance(-12.0)
    single.pause_simulation()
    single.reset_simulation()
    assert single.t == 0.0
    single.open_classical_analysis_window()
    assert popups(window)
    close_popups(window)


def test_dashboard_loads_row_into_main_window(single, window, folder, monkeypatch, dialogs):
    single.timeout_var.set(4.0)
    dash = gui_single.BatchGradingWindow(single, initial_folder=str(folder))
    dash.win.withdraw()
    dash.run_batch_evaluation()
    pump(window, lambda: not dash.is_running())
    for col in dash.tree["columns"]:
        dash.sort_tree_column(col, False)

    dash.tree.selection_set("2")
    dash.on_row_double_click()
    assert dialogs[-1][0] == "시뮬레이터 로드 불가" and verdict.TIMEOUT in dialogs[-1][1]

    dash.tree.selection_set("0")
    dash.on_row_double_click()
    pump(window, lambda: not single.is_loading())
    # 화면 갱신 중에 시뮬레이션이 진행됨 (빠르면 끝까지 실행)
    assert single.t > 0.0 or single.is_running
    assert verdict.PASS in single.lbl_student_info.cget("text")
    single.pause_simulation()
    dash._on_close()

    single.open_batch_grading_dashboard()
    close_popups(window)


def test_stop_sequential_run_midway(single, window, folder, monkeypatch):
    single.timeout_var.set(600.0)
    single.anim_speed_var.set(5)
    monkeypatch.setattr(gui_single.filedialog, "askdirectory", lambda **kw: str(folder))
    single.start_sequential_folder_run()
    pump(window, lambda: len(single.seq_batch_records) == 2, 90.0)
    pump(window, lambda: single.seq_current_idx >= 2 and single.seq_task is not None
         and not single.seq_task.finished, 60.0)
    single.stop_sequential_batch_run()
    assert not single.seq_batch_active
    pump(window, lambda: single.seq_task.finished, 30.0)
