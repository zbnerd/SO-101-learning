"""Live CPU progress for Kaggle. One output per cell, no widget extension needed."""
from threading import Event, Lock, Thread
from time import monotonic

from tqdm import tqdm


def meter(done, total, width=28):
    if not total:
        return "집계 중"
    return tqdm.format_meter(done, total, 0,
        bar_format="{percentage:5.1f}% |{bar:"+str(width)+"}|")+f" {done:,}/{total:,}"


class Progress:
    """Only the display thread writes updates. Decoders publish small immutable snapshots."""
    def __init__(self, title, blocks):
        self.title, self.blocks = title, blocks
        self.started = self.changed = monotonic()
        self.state = dict(stage="입력 확인", done=0)
        self.lock = Lock()
        self.stop = Event()
        self.thread = Thread(target=self.refresh, name="notebook-progress")

    def update(self, **fields):
        with self.lock:
            self.state.update(fields)
            self.changed = monotonic()

    def camera(self, view, name, action, done=0, total=0, attempt=1):
        self.update(**{f"cam{view}": (name, action, int(done), int(total), attempt, monotonic())})

    def render(self):
        with self.lock:
            s, changed = self.state.copy(), self.changed
        now = monotonic()
        elapsed = max(.001, now-self.started)
        interval = tqdm.format_interval
        lines = [f"{self.title}  ·  경과 {interval(elapsed)}  ·  최근 갱신 {int(now-changed)}초 전",
                 f"블록  {meter(s['done'], self.blocks)}"]
        if "total" in s:
            frames, total = s["frames"], s["total"]
            rate = frames/elapsed
            eta = interval((total-frames)/rate) if rate else "첫 블록 검증 후 계산"
            lines += [f"검증한 프레임  {meter(frames, total)}",
                      f"{rate:,.1f} frame/s  ·  구간 ETA {eta}  ·  저장 {s['size']/1e9:.2f} GB"
                      f"  ·  여유 {s['free']/1e9:.2f} GB"]
        lines.append(s["stage"])
        if "sub" in s and s["sub"]:
            label, current, total = s["sub"]
            lines.append(f"{label}  {meter(current, total, 18)}")
        for key, label in (("cam0","상단"), ("cam1","손목")):
            if key in s:
                name, action, done, total, attempt, at = s[key]
                detail = "  "+meter(done, total, 14) if total else ""
                if attempt > 1:
                    detail += f"  재시도 {attempt-1}"
                if now-at >= 10 and action != "디코딩 완료":
                    detail += f"  변화 없음 {int(now-at)}초"
                lines.append(f"{label}  {name}  {action}{detail}")
        return "\n".join(lines)

    def __enter__(self):
        self.panel = None
        try:
            from IPython.display import display
            self.panel = display({"text/plain":self.render()}, raw=True, display_id=True)
        except Exception:
            pass  # Notebook display may not be available in a headless run.
        if self.panel is None:
            print(self.render(), flush=True)
        self.thread.start()
        return self

    def draw(self):
        text = self.render()
        if self.panel is not None:
            try:
                self.panel.update({"text/plain":text}, raw=True)
                return
            except Exception:
                self.panel = None
        print(text, flush=True)

    def refresh(self):
        while not self.stop.wait(2 if self.panel is not None else 30):
            self.draw()

    def __exit__(self, kind, error, tb):
        self.stop.set()
        self.thread.join()
        if kind:
            self.update(stage=f"중단 · {kind.__name__} · {self.state['stage']}", sub=None)
        self.draw()


def show_audit(command, work):
    """Keep checkpoint loading isolated from the notebook's CUDA context."""
    import subprocess
    from phase09_real_progress import _training_lines
    with Progress("03 · 캐시 목록 검사", 289) as progress:
        with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE) as proc:
            try:
                for line in _training_lines(proc.stdout):
                    if line is None:
                        continue
                    if line.startswith("CACHE_INDEX "):
                        count = int(line.split()[1])
                        progress.update(done=count, stage=("캐시 목록과 크기 확인" if count < 289
                                                          else "시연 경계와 프레임 순서 대조"))
                    elif line == "CACHE_TIMELINE":
                        progress.update(stage="관절·영상 시계열 확인")
                    elif line == "CACHE_ANCHOR":
                        progress.update(stage="v2·v4 저장본, 정규화 통계 및 옵티마이저 확인")
                    else:
                        print(line, flush=True)
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, command)
                progress.update(stage="입력 검증 완료 · 두 GPU에서 저장본 복원 준비")
            finally:
                if proc.poll() is None:
                    proc.terminate()
