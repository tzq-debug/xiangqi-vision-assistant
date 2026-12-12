import pytest
from fastapi import HTTPException
from xiangqi.board import STARTING_BOARD
from webapp import server


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(server, "STATE", dict(server.STATE))
    monkeypatch.setattr(server, "_options", dict(server._options))
    monkeypatch.setattr(server, "_resync_event", server.threading.Event())


def test_old_snapshot_cannot_replace_new_settings():
    server.settings(server.Settings(millis=500))
    server._on_state(dict(revision=0, move={"uci": "b2e2"}))
    assert server.STATE["move"] is None
    assert server._controls()["millis"] == 500
    with pytest.raises(HTTPException):
        server.settings(server.Settings(millis=10001))


@pytest.mark.parametrize("board", [[], [" " * 9] * 10, ["X" * 9] * 10,
    ["    k    "] + [" " * 9] * 8 + ["    K    "]])
def test_invalid_position_rejected(board):
    with pytest.raises(HTTPException):
        server.position(server.Position(board=board, side="w"))
    assert server._controls()["revision"] == 0


def test_manual_and_return_to_live():
    server.position(server.Position(board=STARTING_BOARD, side="b"))
    assert server._controls()["manual"] == (STARTING_BOARD, "b")
    server.api_resync()
    assert server._controls()["manual"] is None
    assert server._resync_event.is_set()


def test_switch_turn_requires_matching_live_board():
    request = server.Position(board=STARTING_BOARD, side="b")
    with pytest.raises(HTTPException) as exc:
        server.change_turn(request)
    assert exc.value.status_code == 409
    server.STATE.update(status="ready", board=STARTING_BOARD, updated_at=server.time.time())
    server.change_turn(request)
    assert server._controls()["turn"] == (STARTING_BOARD, "b")
    server._on_state(dict(revision=1, status="waiting"))
    assert "turn" not in server._controls()


def test_history_sign_repeats_missing_and_new_game():
    h = server.EvaluationHistory()
    start = dict(board=STARTING_BOARD, my_side="b", side="w", status="waiting")
    h.observe(dict(start, opponent_score=45))
    h.observe(start)
    assert h.points == [dict(index=1, side="w", score=-45)]
    next_board = list(STARTING_BOARD)
    next_board[6] = "  P P P P"
    next_board[5] = "P        "
    second = dict(board=next_board, my_side="b", side="b", status="thinking")
    h.observe(second)
    h.observe(dict(second, status="ready", move={"score": 21}))
    h.observe(dict(second, status="ready", move={"score": 31}))
    h.observe(dict(start, manual=True, opponent_score=77))
    h.observe(dict(start, status="unstable"))
    assert [p["score"] for p in h.points] == [-45, 31]
    h.observe(dict(second, side="w", status="waiting"))
    assert h.points[-1]["score"] is None
    h.observe(start)
    assert h.points == [dict(index=1, side="w", score=None)]


def test_history_preserves_repetition_and_mate():
    h = server.EvaluationHistory()
    sample = dict(my_side="w", side="b", status="waiting", opponent_score=-100000)
    for pos in (5, 4, 5):
        board = list(STARTING_BOARD)
        board[6] = "  P P P P"
        board[pos] = "P        "
        h.observe(dict(sample, board=board))
    assert [p["index"] for p in h.points] == [1, 2, 3]
    assert all(p["score"] == 100000 for p in h.points)
