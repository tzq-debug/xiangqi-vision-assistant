"""本地 Web 界面：左边实时棋盘，右边最佳走法。

为什么是本地服务而不是网站：抓屏依赖 hdc（USB 连手机），算棋依赖本机的
Pikafish 引擎，浏览器和云端都碰不到这两样。所以后端跑在本机，前端只是个
网页——双击 start_web.bat 会自动起服务并打开浏览器，用起来和普通软件一样。

启动：python webapp/server.py   （或双击项目根目录的 start_web.bat）
"""

from contextlib import asynccontextmanager
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StrictInt, StrictStr
from typing import Literal
from xiangqi.board import STARTING_BOARD, board_problems, sanitize_positions, is_new_game_restart
from xiangqi.moves import enemy_of, is_in_check
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from xiangqi.main import main

STATIC = Path(__file__).resolve().parent / "static"
HOST = "127.0.0.1"
PORT = 8765

_state_lock = threading.Lock()
_resync_event = threading.Event()   # 界面点「重新识别」时置位，主循环据此重建盘面
_options = {"revision": 0, "millis": None, "manual": None}


def _controls():
    with _state_lock:
        return dict(_options)


STATE = {
    "status": "starting",
    "message": "正在连接手机，建立盘面…",
    "board": [],
    "side": None,
    "my_side": None,
    "flip": False,
    "move": None,
    "last_move": None,
}


class EvaluationHistory:
    """记录实时模式中按顺序确认的局面；同一局面重算只替换最后一点。"""

    def __init__(self):
        self.board = None
        self.player = None
        self.points = []
        self.index = 0

    def observe(self, state):
        board, player, side = state.get("board"), state.get("my_side"), state.get("side")
        status = state.get("status")
        if (state.get("manual") or not board or not player or not side
                or status not in {"thinking", "waiting", "ready"} or board_problems(board)):
            return
        changed = board != self.board
        if (player != self.player or (changed and self.board and
                (board == STARTING_BOARD or is_new_game_restart(self.board, board)))):
            self.__init__()
            changed = True
        if changed:
            self.player, self.board = player, list(board)
            self.index += 1
            self.points = self.points[-299:] + [dict(index=self.index, side=side, score=None)]
        point = self.points[-1]
        if point["side"] != side:
            point = dict(index=self.index, side=side, score=None)
            self.points[-1] = point
        raw = None
        if status == "ready" and side == player:
            raw = (state.get("move") or {}).get("score")
        elif status == "waiting" and side != player:
            raw = state.get("opponent_score")
        if isinstance(raw, (int, float)):
            point["score"] = raw if side == player else -raw


_history = EvaluationHistory()


def _on_state(snapshot):
    """主循环每帧推来的状态。只保存，不做耗时操作（它在抓帧线程里）。"""
    global STATE
    with _state_lock:
        if snapshot.get("revision") == _options["revision"]:
            _history.observe(snapshot)
            STATE = snapshot
            _options.pop("turn", None)


def _monitor(stop):
    """后台跑监控主循环。它是个死循环，所以必须放线程里。"""
    os.chdir(ROOT)          # main() 用的都是相对项目根的路径
    try:
        main(on_state=_on_state, resync_event=_resync_event, controls=_controls, stop_event=stop)
    except (Exception, SystemExit) as e:  # 配置和引擎启动失败也要反馈给页面
        global STATE
        with _state_lock:
            STATE = dict(STATE, status="error", message=f"监控异常：{e}", move=None,
                         updated_at=time.time())


@asynccontextmanager
async def lifespan(app):
    stop = threading.Event()
    worker = threading.Thread(target=_monitor, args=(stop,), daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=2)


app = FastAPI(title="象棋视觉助手", lifespan=lifespan)


@app.get("/api/state")
def api_state():
    with _state_lock:
        state = STATE
        if _resync_event.is_set() and state["status"] not in ("error", "capture_error"):
            state = dict(state, status="starting", message="等待下一张截图，准备重新识别…",
                         board=[], side=None, move=None, last_move=None)
        return JSONResponse(dict(state, trend=_history.points, trend_player=_history.player))


class Settings(BaseModel):
    millis: StrictInt


class Position(BaseModel):
    board: list[StrictStr]
    side: Literal["w", "b"]


def _change(**updates):
    global STATE
    if STATE["status"] == "error":
        raise HTTPException(503, "监控已停止，请重启服务")
    _options.update(updates)
    _options["revision"] += 1
    STATE = dict(STATE, status="starting", move=None, engine_ms=None,
                 message="正在应用更改…", updated_at=time.time(), revision=_options["revision"])


@app.post("/api/settings")
def settings(body: Settings):
    if not 100 <= body.millis <= 10000:
        raise HTTPException(422, "思考时间应为 100 至 10000 毫秒")
    with _state_lock:
        _change(millis=body.millis)
        STATE["movetime_ms"] = body.millis
    return {"ok": True}


def _validate(body: Position):
    board = body.board
    if len(board) != 10 or any(len(row) != 9 for row in board):
        raise HTTPException(422, "棋盘必须为 10 行 9 列")
    issues = board_problems(board)
    if issues:
        raise HTTPException(422, "；".join(issues))
    if sanitize_positions(board, strict=True)[1]:
        raise HTTPException(422, "有棋子超出允许位置，请检查将帅、士象和兵卒")
    if is_in_check(board, enemy_of(body.side)):
        raise HTTPException(422, "将帅照面或非行棋方被将军，请核对行棋方")


@app.post("/api/turn")
def change_turn(body: Position):
    _validate(body)
    with _state_lock:
        if (_options["manual"] or STATE["board"] != body.board
                or STATE["status"] not in {"ready", "waiting", "thinking", "frozen"}
                or time.time() - STATE.get("updated_at", 0) > 15):
            raise HTTPException(409, "棋盘已变化，请按最新局面重试")
        _change(turn=(body.board, body.side))
    return {"ok": True}


@app.post("/api/position")
def position(body: Position):
    _validate(body)
    board = body.board
    with _state_lock:
        _change(manual=(board, body.side), turn=None)
        _resync_event.clear()
        STATE.update(manual=True, board=board, side=body.side, my_side=body.side, last_move=None)
    return {"ok": True}


@app.post("/api/resync")
def api_resync():
    with _state_lock:
        _change(manual=None, turn=None)
        STATE.update(manual=False, board=[], side=None, last_move=None)
        _resync_event.set()
    return {"ok": True}


@app.get("/api/bestmove.png")
def api_bestmove():
    """原始箭头图（叠在手机截图上的那张），供「截图模式」查看。"""
    with _state_lock:
        move = STATE["move"]
        if (_resync_event.is_set() or not move or move.get("shot_frame") is None
                or time.time() - STATE["updated_at"] > 15):
            return JSONResponse({"error": "当前没有建议截图"}, status_code=404)
    p = ROOT / "bestmove.png"
    if not p.exists():
        return JSONResponse({"error": "还没有生成"}, status_code=404)
    return FileResponse(p, media_type="image/png",
                        headers={"Cache-Control": "no-store, max-age=0"})


@app.get("/")
def index():
    # 页面与静态资源都别让浏览器缓存：改了界面却看到旧版，排查起来很费劲
    return FileResponse(
        STATIC / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


class _NoCacheStatic(StaticFiles):
    """静态文件禁缓存：前端一改就该立刻生效，避免「明明改了却没变」。"""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return resp


app.mount("/static", _NoCacheStatic(directory=str(STATIC)), name="static")


def _open_browser_later():
    time.sleep(1.2)
    try:
        webbrowser.open(f"http://{HOST}:{PORT}/")
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    import uvicorn

    if "--no-browser" not in sys.argv:
        threading.Thread(target=_open_browser_later, daemon=True).start()
    print(f"界面地址：http://{HOST}:{PORT}/   （Ctrl+C 停止）")
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
