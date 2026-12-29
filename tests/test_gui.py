"""GUI: 화면 표시가 CSV·로그와 같은 판정을 쓰고, 시간 초과에도 계속 동작하는지."""
import csv
import os
import re
import time
import tkinter as tk

import pytest

import conftest as c
from csim import gui_batch, gui_single, verdict
from csim.plotting import configure_matplotlib_fonts

pytestmark = pytest.mark.gui

FILES = [
    ("a_normal.py", c.NORMAL, verdict.PASS),
    ("b_hang.py", c.HANG["hang_compute"], verdict.TIMEOUT),
    ("c_score70.py", c.SCORE_70, verdict.WARN),
    ("d_raise.py", c.ERRORS["raise_import"], verdict.ERROR),
    ("e_inverted.py", c.source(c.INVERTED_K), verdict.WARN),
    ("f_fall.py", c.source(c.ZERO_K), verdict.FAIL),
]
EXPECTED = [status for _, _, status in FILES]


@pytest.fixture(scope="module")
def tk_root():
    configure_matplotlib_fonts()
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("화면(display)이 없어 GUI 테스트를 건너뜁니다.")
    root.withdraw()
    root.callback_errors = []
    # Tk 는 콜백 예외를 출력만 하고 넘어가므로 모아 두었다가 테스트를 실패시킴
    root.report_callback_exception = lambda exc, value, tb: root.callback_errors.append(value)
    yield root
    root.destroy()


@pytest.fixture(autouse=True)
def no_callback_errors(tk_root):
    tk_root.callback_errors.clear()
    yield
    assert tk_root.callback_errors == []


@pytest.fixture
def window(tk_root):
    win = tk.Toplevel(tk_root)
    win.withdraw()
    yield win
    if win.winfo_exists():
        win.destroy()


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "subs"
    path.mkdir()
    for name, code, _ in FILES:
        (path / name).write_text(code, encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def dialogs(monkeypatch):
    """모든 대화상자를 기록만 하고 닫음."""
    shown = []
    for module in (gui_batch, gui_single):
        for name in ("showinfo", "showwarning", "showerror"):
            monkeypatch.setattr(module.messagebox, name, lambda title, text="", **kw: shown.append((title, text)))
        monkeypatch.setattr(module.messagebox, "askyesno", lambda *a, **kw: False)
    return shown


def pump(window, condition, seconds=90.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "GUI 작업이 끝나지 않음"
        window.update()
        time.sleep(0.02)


def tree_statuses(tree):
    return [tree.set(item, "status") for item in tree.get_children()]


def test_batch_gui_matches_csv_log_and_detail(window, folder, tmp_path, monkeypatch, dialogs):
    gui = gui_batch.FolderBatchSimulatorGUI(window, str(folder))
    gui.log_dir = str(tmp_path / "logs")
    gui.timeout_var.set(4.0)
    gui.run_batch_simulation()
    assert str(gui.btn_run_batch.cget("state")) == "disabled"
    ticks = []
    window.after(10, lambda: ticks.append(1))
    pump(window, lambda: not gui.is_batch_running())
    assert ticks, "일괄 실행 중에도 이벤트가 처리되어야 함"

    assert tree_statuses(gui.tree) == EXPECTED
    assert [gui.tree.item(i, "tags")[0] for i in gui.tree.get_children()] == EXPECTED
    assert "PASS 1 | WARN 2 | FAIL 1 | TIMEOUT 1 | ERROR 1" in gui.lbl_stats.cget("text")

    csv_path = tmp_path / "out.csv"
    monkeypatch.setattr(gui_batch.filedialog, "asksaveasfilename", lambda **kw: str(csv_path))
    gui.export_csv()
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        assert [row["상태"] for row in csv.DictReader(f)] == EXPECTED
    with open(gui.last_log_path, encoding="utf-8") as f:
        assert re.findall(r" status=(\w+)", f.read()) == EXPECTED
    md_path = tmp_path / "out.md"
    monkeypatch.setattr(gui_batch.filedialog, "asksaveasfilename", lambda **kw: str(md_path))
    gui.export_report()
    assert re.findall(r"^\| \d+ \| (\w+) \|", md_path.read_text(encoding="utf-8"), re.MULTILINE) == EXPECTED

    for idx, status in enumerate(EXPECTED):
        gui.display_record(idx)
        text = gui.txt_detail.get("1.0", tk.END)
        assert status in text
        if status != verdict.PASS:
            assert "PASS" not in text and "PASS" not in gui.tree.set(str(idx), "remarks")
    gui._on_close()


def test_batch_gui_cancel(window, folder, tmp_path):
    gui = gui_batch.FolderBatchSimulatorGUI(window, str(folder))
    gui.log_dir = str(tmp_path / "logs")
    gui.timeout_var.set(600.0)
    gui.run_batch_simulation()
    pump(window, lambda: len(gui.records) >= 1)
    started = time.monotonic()
    gui.stop_all()
    pump(window, lambda: not gui.is_batch_running())
    assert time.monotonic() - started < 15.0
    assert len(gui.records) == 1
    assert "사용자 중지" in gui.lbl_progress.cget("text")
    gui._on_close()


def test_close_window_during_batch(window, folder, tmp_path):
    gui = gui_batch.FolderBatchSimulatorGUI(window, str(folder))
    gui.log_dir = str(tmp_path / "logs")
    gui.timeout_var.set(600.0)
    gui.run_batch_simulation()
    pump(window, lambda: len(gui.records) >= 1)
    gui._on_close()   # no_leftover_workers 픽스처가 프로세스 정리를 확인


@pytest.fixture
def single(window, tmp_path):
    gui = gui_single.InvertedPendulumEvaluatorGUI(window)
    gui.log_dir = str(tmp_path / "logs")
    yield gui
    if window.winfo_exists():
        gui._on_close()


def upload(single, window, monkeypatch, path):
    monkeypatch.setattr(gui_single.filedialog, "askopenfilename", lambda **kw: str(path))
    single.upload_student_file()
    pump(window, lambda: not single.is_loading())


def logged_statuses(single):
    out = []
    for name in sorted(os.listdir(single.log_dir)):
        with open(os.path.join(single.log_dir, name), encoding="utf-8") as f:
            out += re.findall(r" status=(\w+)", f.read())
    return out


def report_text(single):
    return single.txt_report.get("1.0", tk.END)


@pytest.mark.parametrize("name,expected", [
    ("a_normal.py", verdict.PASS), ("c_score70.py", verdict.WARN), ("b_hang.py", verdict.TIMEOUT),
])
def test_single_gui_grading(single, window, folder, monkeypatch, name, expected):
    single.timeout_var.set(5.0)
    upload(single, window, monkeypatch, folder / name)
    single.run_full_auto_grading()
    pump(window, lambda: single.seq_task.finished)
    text = report_text(single)
    assert f"★ 판정 : {expected} " in text
    assert logged_statuses(single) == [expected]
    if expected != verdict.PASS:
        assert "PASS" not in text and "합격 (" not in text


def test_single_gui_load_errors(single, window, folder, monkeypatch, make, dialogs):
    upload(single, window, monkeypatch, folder / "d_raise.py")
    assert "ERROR" in single.lbl_student_info.cget("text")
    single.timeout_var.set(5.0)
    upload(single, window, monkeypatch, make("h.py", c.HANG["hang_import"]))
    assert "TIMEOUT" in single.lbl_student_info.cget("text")
    assert "TIMEOUT" in dialogs[-1][1]
    assert logged_statuses(single) == ["ERROR", "TIMEOUT"]


def test_single_gui_live_run_timeout_and_recovery(single, window, folder, monkeypatch, dialogs):
    upload(single, window, monkeypatch, folder / "b_hang.py")
    single.start_simulation()
    pump(window, lambda: not single.is_running, 30.0)
    assert "▶ 현재 판정: TIMEOUT" in report_text(single)
    upload(single, window, monkeypatch, folder / "a_normal.py")
    single.anim_speed_var.set(5)
    single.start_simulation()
    pump(window, lambda: not single.is_running, 60.0)
    assert "▶ 현재 판정: PASS" in report_text(single)


def test_single_gui_batch_dashboard(single, window, folder, tmp_path, monkeypatch):
    single.timeout_var.set(4.0)
    dash = gui_single.BatchGradingWindow(single, initial_folder=str(folder))
    dash.run_batch_evaluation()
    pump(window, lambda: not dash.is_running())
    assert tree_statuses(dash.tree) == EXPECTED
    csv_path = tmp_path / "v4.csv"
    monkeypatch.setattr(gui_single.filedialog, "asksaveasfilename", lambda **kw: str(csv_path))
    dash.export_batch_csv()
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        assert [row["상태"] for row in csv.DictReader(f)] == EXPECTED
    dash._on_close()


def test_single_gui_sequential_run_continues_after_failures(single, window, folder, monkeypatch):
    single.timeout_var.set(4.0)
    single.anim_speed_var.set(5)
    played = []
    orig_start_scen = single._start_seq_scenario

    def tracked_start_scen():
        played.append((single.seq_current_idx, single.SEQ_SCENARIOS[single.seq_scen_idx][0]))
        return orig_start_scen()

    monkeypatch.setattr(single, "_start_seq_scenario", tracked_start_scen)
    monkeypatch.setattr(gui_single.filedialog, "askdirectory", lambda **kw: str(folder))
    single.start_sequential_folder_run()
    pump(window, lambda: not single.seq_batch_active, 150.0)
    assert [r["status"] for r in single.seq_batch_records] == EXPECTED
    assert logged_statuses(single) == EXPECTED
    for status in EXPECTED:
        assert status in report_text(single) or status == verdict.PASS
    valid_indices = [i for i, r in enumerate(single.seq_batch_records) if r["trajectories"]]
    expected_played = [(idx, sk) for idx in valid_indices for sk in ("S1", "S2", "S3")]
    assert played == expected_played
