"""Tkinter 공통: 시간이 걸리는 채점을 백그라운드 스레드에서 실행해 화면이 멈추지 않게 합니다."""
import queue
import threading


class BackgroundTask:
    """work(post, cancel) 를 스레드에서 실행. post(값)은 on_item, 종료는 on_done(결과, 예외)로 전달.

    Tk 호출은 모두 메인 스레드(after 폴링)에서 일어납니다.
    """

    def __init__(self, widget, work, on_done, on_item=None, poll_ms=40):
        self.widget = widget
        self.on_item = on_item
        self.on_done = on_done
        self.poll_ms = poll_ms
        self.cancel = threading.Event()
        self.finished = False
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, args=(work,), daemon=True)
        self._thread.start()
        self.widget.after(self.poll_ms, self._poll)

    def _run(self, work):
        try:
            self._queue.put(("done", work(lambda item: self._queue.put(("item", item)), self.cancel), None))
        except BaseException as e:
            self._queue.put(("done", None, e))

    def _poll(self):
        if self.finished:
            return
        try:
            while True:
                message = self._queue.get_nowait()
                if message[0] == "item":
                    if self.on_item is not None:
                        self.on_item(message[1])
                else:
                    self.finished = True
                    self.on_done(message[1], message[2])
                    return
        except queue.Empty:
            pass
        self.widget.after(self.poll_ms, self._poll)

    def abort(self, timeout=15.0):
        """취소를 요청하고 작업 프로세스가 정리될 때까지 기다립니다. 콜백은 호출하지 않습니다."""
        self.cancel.set()
        self.finished = True
        self._thread.join(timeout)
