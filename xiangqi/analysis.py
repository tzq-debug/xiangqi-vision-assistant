"""串行访问 UCI 引擎，只接收当前局面的搜索结果。"""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter

from .engine import PikafishEngine


def search(engine, fen, millis, cancelled):
    start = perf_counter()
    for attempt in range(2):
        if cancelled.is_set():
            break
        try:
            if attempt:
                engine.restart()
            engine.set_position(fen)
            if isinstance(engine, PikafishEngine):
                result = engine.search(millis, cancelled=cancelled)
            else:
                result = engine.search(millis)
            return result, round((perf_counter() - start) * 1000)
        except Exception as exc:
            print(f"引擎通信失败（第 {attempt + 1} 次）：{exc}")
    return None, None


class LatestSearch:
    """单个消费者保证旧 bestmove 不会串入新请求；失效任务永不发布。"""

    def __init__(self, engine):
        self.engine = engine
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pikafish")
        self.future = None
        self.key = None

    def cancel(self):
        if self.future is None:
            return
        self.cancelled.set()
        if not self.future.cancel() and not self.future.done():
            stop = getattr(self.engine, "stop_search", None)
            if stop:
                stop()
        self.future = self.key = None

    def busy(self, fen, millis):
        return self.key == (fen, millis) and not self.future.done()

    def poll(self, fen, millis, *, block=False):
        if self.key != (fen, millis):
            self.cancel()
            self.key = (fen, millis)
            self.cancelled = Event()
            self.future = self.pool.submit(search, self.engine, fen, millis, self.cancelled)
        if not block and not self.future.done():
            return None
        result = self.future.result()
        self.future = self.key = None
        return result

    def close(self):
        self.cancel()
        self.pool.shutdown(wait=True)
