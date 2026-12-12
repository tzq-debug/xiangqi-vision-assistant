const PIECE_CHAR = {
  K: "帥", A: "仕", B: "相", N: "馬", R: "車", C: "炮", P: "兵",
  k: "將", a: "士", b: "象", n: "馬", r: "車", c: "砲", p: "卒",
};
const SIDE_NAME = { w: "红方", b: "黑方" };

const svg = document.getElementById("board");
const el = (id) => document.getElementById(id);

function esc(s) { return String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c])); }

/* ---------- 棋盘绘制（viewBox 单位 = 一格） ---------- */
function boardSVG(board, move) {
  const parts = [];
  parts.push(`<defs>
    <linearGradient id="wood" x2=".3" y2="1"><stop stop-color="#f9dfad"/><stop offset=".55" stop-color="#edc48a"/><stop offset="1" stop-color="#e7b876"/></linearGradient>
    <radialGradient id="ivory" cx=".4" cy=".3" r=".7"><stop stop-color="#fffaf0"/><stop offset=".8" stop-color="#ffedca"/><stop offset="1" stop-color="#e0b67a"/></radialGradient>
    </defs>
    <rect x="-.57" y="-.57" width="9.14" height="10.14" rx=".26" fill="#925e32"/>
    <rect x="-.52" y="-.52" width="9.04" height="10.04" rx=".22" fill="url(#wood)" stroke="#c99558" stroke-width=".045"/>
    <rect x="-.07" y="-.07" width="8.14" height="9.14" fill="none" stroke="#815025" stroke-width=".04"/>`);
  for (const y of [2, 3, 6, 7]) {
    for (const x of (y === 2 || y === 7 ? [1,7] : [0,2,4,6,8])) {
      for (const dx of [-1,1]) for (const dy of [-1,1]) {
        if (x + dx < 0 || x + dx > 8) continue;
        parts.push(`<path transform="translate(${x} ${y}) scale(${dx} ${dy})" d="M.07 .2V.07H.2" stroke="#80552e" stroke-width=".024" fill="none"/>`);
      }
    }
  }
  const L = "rgba(70,48,20,.62)", W = 0.021;
  // 横线 10 条
  for (let r = 0; r < 10; r++) {
    parts.push(`<line x1="0" y1="${r}" x2="8" y2="${r}" stroke="${L}" stroke-width="${W}"/>`);
  }
  // 竖线 9 条（河界处断开，两条边线贯通）
  for (let f = 0; f < 9; f++) {
    if (f === 0 || f === 8) {
      parts.push(`<line x1="${f}" y1="0" x2="${f}" y2="9" stroke="${L}" stroke-width="${W}"/>`);
    } else {
      parts.push(`<line x1="${f}" y1="0" x2="${f}" y2="4" stroke="${L}" stroke-width="${W}"/>`);
      parts.push(`<line x1="${f}" y1="5" x2="${f}" y2="9" stroke="${L}" stroke-width="${W}"/>`);
    }
  }
  // 九宫斜线
  const diag = [["3,0", "5,2"], ["5,0", "3,2"], ["3,7", "5,9"], ["5,7", "3,9"]];
  diag.forEach(([a, b]) => {
    const [x1, y1] = a.split(","), [x2, y2] = b.split(",");
    parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${L}" stroke-width="${W}"/>`);
  });
  // 楚河汉界
  parts.push(`<text x="2" y="4.68" font-size="0.52" fill="rgba(70,48,20,.55)" text-anchor="middle" font-family="KaiTi,STKaiti,serif">楚 河</text>`);
  parts.push(`<text x="6" y="4.68" font-size="0.52" fill="rgba(70,48,20,.55)" text-anchor="middle" font-family="KaiTi,STKaiti,serif">汉 界</text>`);

  // 建议箭头
  if (move && move.from && move.to) {
    const [fr, ff] = move.from, [tr, tf] = move.to;
    const distance = Math.hypot(tf - ff, tr - fr);
    const endX = tf - (tf - ff) * 0.46 / distance;
    const endY = tr - (tr - fr) * 0.46 / distance;
    parts.push(`<defs><marker id="moveArrow" markerUnits="userSpaceOnUse" markerWidth="0.24" markerHeight="0.25"
      refX="0.24" refY="0.125" orient="auto"><path d="M0 0 L0.24 0.125 L0 0.25 Z" fill="#008561"/></marker></defs>`);
    parts.push(`<line x1="${ff}" y1="${fr}" x2="${endX}" y2="${endY}" stroke="#008561" stroke-width="0.09" marker-end="url(#moveArrow)"/>`);
    parts.push(`<circle cx="${ff}" cy="${fr}" r="0.46" fill="none" stroke="#008561" stroke-width="0.08"/>`);
    parts.push(`<circle cx="${tf}" cy="${tr}" r="0.46" fill="none" stroke="#008561" stroke-width="0.08" stroke-dasharray="0.16 0.12"/>`);
  }

  // 棋子
  if (board && board.length === 10) {
    for (let r = 0; r < 10; r++) {
      for (let f = 0; f < 9; f++) {
        const ch = board[r][f];
        if (!ch || ch === " ") continue;
        const red = ch === ch.toUpperCase();
        const cx = f, cy = r;
        parts.push(`<circle cx="${cx}" cy="${cy + .045}" r=".445" fill="#6a411e" opacity=".55"/>`);
        parts.push(`<circle cx="${cx}" cy="${cy}" r="0.43" fill="url(#ivory)" stroke="${red ? "#b23a2c" : "#2a2a2a"}" stroke-width="0.045"/>`);
        parts.push(`<circle cx="${cx}" cy="${cy}" r="0.36" fill="none" stroke="${red ? "rgba(178,58,44,.55)" : "rgba(42,42,42,.5)"}" stroke-width="0.022"/>`);
        parts.push(`<text x="${cx}" y="${cy + 0.19}" font-size="0.55" text-anchor="middle" font-family="KaiTi,STKaiti,serif"
          fill="${red ? "#b23a2c" : "#232323"}" font-weight="700">${PIECE_CHAR[ch] || "?"}</text>`);
      }
    }
  }
  return parts.join("");
}

/* ---------- 面板 ---------- */
function setStatus(st) {
  const pill = el("statusPill");
  const map = {
    starting: ["识别中", ""],
    unstable: ["核对中", "waiting"],
    no_board: ["等待棋盘", "frozen"],
    waiting: ["等待对方", "waiting"],
    ready: ["轮到我方", "ready"],
    thinking: ["正在算棋", "ready"],
    capture_error: ["截图中断", "frozen"],
    frozen: ["暂缓建议", "frozen"],
    error: ["异常", "error"],
  };
  const [text, cls] = map[st.status] || ["运行中", ""];
  pill.textContent = st.manual && st.status === "ready" ? "分析完成" : text;
  el("boardTitle").textContent = st.manual ? "手动分析" : "实时棋盘";
  if (!el("resyncBtn").disabled) el("resyncText").textContent = st.manual ? "返回实时" : "重新识别";
  const speed = el("speed");
  if (st.movetime_ms && !speed.disabled) {
    const ms = String(st.movetime_ms);
    if (![...speed.options].some(o => o.value === ms)) {
      speed.add(new Option("配置 · " + ms / 1000 + " 秒", ms));
    }
    speed.value = ms;
  }
  const metrics = [];
  if (st.capture_ms != null) metrics.push("采集 " + st.capture_ms + " ms");
  if (st.move && st.engine_ms != null) metrics.push("引擎 " + st.engine_ms + " ms");
  el("timing").textContent = metrics.join("　·　");
  const active = ["ready", "thinking", "waiting", "frozen"].includes(st.status);
  el("switchTurn").hidden = st.manual || !st.side || !active;
  const standalone = ["capture_error", "no_board"].includes(st.status);
  el("edit").disabled = !standalone && (!active || !st.board?.length);
  el("edit").textContent = standalone && !st.board?.length ? "手动摆棋" : "调整棋局";
  pill.className = "status-pill " + cls;
  // 带上「多久前更新」，卡住时一眼能看出来后端是停了还是只是没新数据
  const age = st.updated_at ? Math.max(0, Math.round(Date.now() / 1000 - st.updated_at)) : null;
  el("subtitle").textContent = age === null ? "" : age < 2 ? "刚刚更新" : `${age} 秒前更新`;
  const overlay = el("overlay");
  overlay.hidden = Boolean(st.board?.length);
  overlay.textContent = st.status === "error" ? "连接异常" : st.status === "capture_error" ? "等待手机截图" : "正在识别棋盘…";
  if (st.status === "no_board") overlay.textContent = "等待完整棋盘";
  if (age !== null && age > 15 && st.status !== "error") {
    pill.textContent = "后端无响应";
    pill.className = "status-pill error";
  }
  el("hintText").textContent = st.message || "";
  if (st.manual && st.status === "ready") {
    el("hintText").textContent = "手机采集已暂停。点击「返回实时」重新识别手机棋盘。";
  }
}

function fmtScore(move) {
  if (!move || move.score === null || move.score === undefined) return "—";
  const s = Number(move.score);
  if (s >= 99000) return "绝杀";
  if (s <= -99000) return "被绝杀";
  const v = s / 100;
  return (v > 0 ? "+" : "") + v.toFixed(2);
}

// 横轴是本次追踪中确认的局面序号。未完成搜索的局面保留空隙。
let allPoints = false, trendKey = "";
const explore = el("explore");

function renderTrend(st) {
  el("trend").hidden = Boolean(st.manual);
  if (st.manual || !st.trend) return;
  const points = allPoints ? st.trend : st.trend.slice(-20);
  const key = JSON.stringify([st.trend_player, points, allPoints]);
  if (key === trendKey) return;
  trendKey = key;
  const trendSide = SIDE_NAME[st.trend_player] || "我方";
  const n = points.length;
  const scores = points.filter(p => p.score != null);
  const max = Math.max(100, ...scores.map(p => Math.min(Math.abs(p.score), 1000)));
  const limit = [100, 200, 300, 500, 1000].find(v => max <= v);
  const x = i => n < 2 ? 174 : 36 + i * 276 / (n - 1);
  const y = v => 50 - Math.max(-1, Math.min(1, v / limit)) * 41;
  const parts = [`<defs>
    <clipPath id="above"><rect width="320" height="50"/></clipPath>
    <clipPath id="below"><rect y="50" width="320" height="50"/></clipPath>
  </defs>`];
  for (const v of [limit, 0, -limit]) {
    const tick = (v > 0 ? "+" : "") + v / 100;
    parts.push(`<text x="26" y="${y(v)+3.5}" text-anchor="end" font-size="11" fill="#657970">${tick}</text>
      <path d="M36 ${y(v)}H312" stroke="${v ? "#dee6dd" : "#94a89d"}" stroke-dasharray="${v ? "3 4" : "0"}"/>`);
  }
  let line = "", area = "";
  points.forEach((p,i) => {
    if (p.score == null) return;
    const start = points[i-1]?.score == null;
    const end = points[i+1]?.score == null;
    const coord = x(i) + " " + y(p.score);
    line += (start ? "M" : "L") + coord;
    area += (start ? "M" + x(i) + " 50L" : "L") + coord + (end ? "L" + x(i) + " 50Z" : "");
  });
  for (const [clip,color] of [["above","var(--good)"],["below","var(--bad)"]]) {
    parts.push(`<g clip-path="url(#${clip})"><path d="${area}" fill="${color}" opacity=".11"/>
      <path d="${line}" stroke="${color}" fill="none" stroke-width="2.3" stroke-linejoin="round"/></g>`);
  }
  points.forEach((p,i) => {
    if (p.score == null) return;
    if (n <= 25 || i === n-1 || points[i-1]?.score == null || points[i+1]?.score == null) {
      parts.push(`<circle cx="${x(i)}" cy="${y(p.score)}" r="2.8" fill="${p.score < 0 ? "var(--bad)" : "var(--good)"}" stroke="white"/>`);
    }
  });
  parts.push('<path id="guide" stroke="#7a8d83" stroke-dasharray="3 3"/><circle id="focusPoint" r="4.5" stroke="white" stroke-width="1.5"/>');
  el("curve").innerHTML = parts.join("");
  explore.disabled = n < 2;
  explore.max = Math.max(1, n-1);
  el("plotEmpty").hidden = scores.length > 0;
  el("pointFirst").textContent = n > 1 ? "#" + points[0].index : "";
  el("pointLast").textContent = n > 1 ? "#" + points[n-1].index : "";
  el("trendNote").textContent = scores.length < n ? "断点表示暂无评分" : limit === 1000 ? "超出 ±10 按边界显示" : "绿为优势，红为劣势";
  function inspect(index) {
    const p = points[index];
    explore.value = index;
    const label = p ? `${trendSide}视角 · #${p.index} · ${SIDE_NAME[p.side]}行棋` : "我方视角";
    const value = p?.score == null ? "—" : fmtScore(p);
    el("pointLabel").textContent = label;
    el("pointValue").textContent = value;
    el("pointValue").className = p?.score == null ? "" : p.score < 0 ? "bad" : "good";
    explore.setAttribute("aria-valuetext", label + " " + value);
    el("guide").setAttribute("d", p && scores.length ? `M${x(index)} 5V95` : "");
    const dot = el("focusPoint");
    dot.style.display = p?.score == null ? "none" : "";
    if (p?.score != null) {
      dot.setAttribute("cx", x(index));
      dot.setAttribute("cy", y(p.score));
      dot.setAttribute("fill", p.score < 0 ? "var(--bad)" : "var(--good)");
    }
  }
  const latest = () => inspect(Math.max(0, n - 1));
  explore.oninput = () => inspect(Number(explore.value));
  explore.onpointermove = e => {
    if (e.pointerType !== "mouse" || n < 2) return;
    const bounds = explore.getBoundingClientRect();
    inspect(Math.max(0, Math.min(n-1, Math.round((e.clientX-bounds.left) / bounds.width * (n-1)))));
  };
  explore.onpointerleave = e => { if (e.pointerType === "mouse") latest(); };
  explore.onblur = latest;
  latest();
}
for (const id of ["recent", "whole"]) {
  el(id).onclick = () => {
    allPoints = id === "whole";
    el("recent").setAttribute("aria-pressed", String(!allPoints));
    el("whole").setAttribute("aria-pressed", String(allPoints));
    renderTrend(currentState);
  };
}

function renderEval(move) {
  const value = el("evalValue"), fill = el("evalFill");
  const txt = fmtScore(move);
  value.textContent = txt;
  value.className = "eval-value";

  if (!move || move.score === null || move.score === undefined) {
    fill.style.marginLeft = "50%"; fill.style.width = "0%";
    return;
  }
  const s = Number(move.score);
  if (s >= 99000) {
    value.className = "eval-value good";
    fill.style.marginLeft = "50%"; fill.style.width = "48%"; fill.style.background = "var(--good)";
    return;
  }
  if (s <= -99000) {
    value.className = "eval-value bad";
    fill.style.marginLeft = "2%"; fill.style.width = "48%"; fill.style.background = "var(--bad)";
    return;
  }
  const pct = Math.min(48, Math.abs(s) / 1000 * 48);
  if (s >= 0) {
    value.classList.add("good");
    fill.style.marginLeft = "50%"; fill.style.width = pct + "%"; fill.style.background = "var(--good)";
  } else {
    value.classList.add("bad");
    fill.style.marginLeft = (50 - pct) + "%"; fill.style.width = pct + "%"; fill.style.background = "var(--bad)";
  }
}

let lastShotKey = null;

function renderShot(st) {
  const img = el("shot"), empty = el("shotEmpty"), link = el("shotLink");
  const key = st.move?.shot_frame ?? null;
  if (key === lastShotKey) return;
  lastShotKey = key;
  if (key === null) {
    img.classList.remove("ready");
    img.removeAttribute("src");
    link.removeAttribute("href");
    empty.classList.remove("hide");
    return;
  }
  const url = "/api/bestmove.png?t=" + Date.now();
  img.src = url;
  img.classList.add("ready");
  empty.classList.add("hide");
  link.href = url;
}

/* 执黑时把棋盘上下翻转，让「我方」永远在下方——和后端给的是标准坐标
   （红在下）无关，纯粹是显示视角问题。转盘面、也转建议箭头。 */
function orientForViewer(board, move, mySide) {
  if (mySide !== "b" || !board || board.length !== 10) return { board, move };
  const flipPoint = (p) => (Array.isArray(p) && p.length === 2 ? [9 - p[0], p[1]] : p);
  return {
    board: [...board].reverse(),
    move: move ? { ...move, from: flipPoint(move.from), to: flipPoint(move.to) } : move,
  };
}

let analysisKey = null;
let selectedCandidate = null;
let currentState = null;

function renderChoices(best) {
  const candidates = best?.candidates || [];
  const key = best ? JSON.stringify([best.analysis_frame, best.uci, candidates]) : null;
  const list = el("candidateList");
  if (key !== analysisKey) {
    analysisKey = key;
    selectedCandidate = null;
    list.replaceChildren(...candidates.map((candidate) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "candidate-move";
      button.dataset.move = candidate.uci;
      const name = document.createElement("span");
      name.textContent = candidate.chinese;
      const score = document.createElement("span");
      score.className = "candidate-score";
      score.textContent = fmtScore(candidate);
      button.append(name, score);
      button.addEventListener("click", () => {
        selectedCandidate = candidate.uci;
        render(currentState);
      });
      return button;
    }));
  }
  el("candidateSection").hidden = candidates.length === 0;
  const bestButton = el("moveMain");
  bestButton.disabled = !candidates.length;
  if (candidates.length) {
    bestButton.setAttribute("aria-pressed", String(selectedCandidate === null));
  } else {
    bestButton.removeAttribute("aria-pressed");
  }
  for (const button of list.children) {
    button.setAttribute("aria-pressed", String(button.dataset.move === selectedCandidate));
  }
  return candidates.find((candidate) => candidate.uci === selectedCandidate) || best;
}

el("moveMain").addEventListener("click", () => {
  selectedCandidate = null;
  render(currentState);
});

function render(st) {
  currentState = st;
  if (st.updated_at && Date.now() / 1000 - st.updated_at > 15) {
    st = { ...st, move: null };
  }
  setStatus(st);
  renderTrend(st);
  const selectedMove = renderChoices(st.move);
  const view = orientForViewer(st.board, selectedMove, st.my_side);
  const key = JSON.stringify([view.board, view.move?.from, view.move?.to]);
  if (svg.dataset.position !== key) {
    svg.innerHTML = boardSVG(view.board, view.move);
    svg.dataset.position = key;
  }
  el("legend").textContent = selectedMove ? (selectedCandidate ? "候选 · " : "最佳 · ") + selectedMove.chinese : "";


  const hasMove = st.move && st.move.chinese;
  el("moveMain").textContent = hasMove ? st.move.chinese : "—";
  el("moveSub").textContent = hasMove
    ? `${st.move.uci}　评估 ${fmtScore(st.move)}`
    : ({
        waiting: "等对方走子",
        no_board: "恢复对局后自动识别",
        unstable: "确认落子中…",
        frozen: "建议暂缓",
        capture_error: "等待手机截图",
        thinking: "正在算棋…",
      }[st.status] || "等待建议");

  el("evalLabel").textContent = selectedCandidate ? selectedMove.chinese + " · 我方评估" : "局面评估 · 我方";
  const lastPoint = st.trend?.at(-1);
  const waitingScore = st.status === "waiting" && lastPoint?.side === st.side ? lastPoint : null;
  renderEval(selectedMove || waitingScore);
  renderShot(st);

  const last = st.last_move;
  el("lastMove").textContent = last?.chinese || "—";
  el("lastMoveMeta").textContent = last
    ? `${last.piece || ""} ${(last.from || []).join(",")} → ${(last.to || []).join(",")}`
    : "";

  el("sideInfo").textContent = st.manual ? SIDE_NAME[st.side] + "行棋 · 已暂停采集" : st.my_side
    ? `我方 ${SIDE_NAME[st.my_side]}　轮 ${SIDE_NAME[st.side] || "—"}`
    : "—";
}

/* ---------- 轮询 ---------- */
let pendingTick, fastPoll, resetTimer;
let generation = 0;
let posting = false;

function finishReset() {
  clearInterval(fastPoll);
  clearTimeout(resetTimer);
  fastPoll = null;
  el("resyncBtn").disabled = false;
  el("speed").disabled = false;
  el("resyncText").textContent = currentState?.manual ? "返回实时" : "重新识别";
}

async function fetchState() {
  const version = generation;
  try {
    const res = await fetch("/api/state", { cache: "no-store", signal: AbortSignal.timeout(5000) });
    if (!res.ok) throw new Error("读取状态失败");
    const state = await res.json();
    if (version !== generation) return;
    render(state);
    if (fastPoll && state.status !== "starting") finishReset();
  } catch (e) {
    if (version !== generation) return;
    finishReset();
    render({ status: "error", message: "后端可能已停止，请重新运行 start_web.bat" });
    el("statusPill").textContent = "连接断开";
  }
}

function tick() {
  if (posting) return;
  if (!pendingTick) {
    pendingTick = fetchState().finally(() => { pendingTick = null; });
  }
  return pendingTick;
}

// 「重新识别」：程序自己判断不出的偏差，由人点一下兜底
el("resyncBtn").addEventListener("click", async () => {
  generation++;
  el("controlError").textContent = "";
  posting = true;
  el("resyncBtn").disabled = true;
  el("speed").disabled = true;
  el("resyncText").textContent = "识别中…";
  render({ status: "starting", message: "正在重新识别盘面…" });
  try {
    const res = await fetch("/api/resync", { method: "POST", signal: AbortSignal.timeout(5000) });
    if (!res.ok) throw new Error();
    posting = false;
    fastPoll = setInterval(tick, 90);
    resetTimer = setTimeout(finishReset, 15000);
    if (pendingTick) await pendingTick;
    await tick();
  } catch {
    posting = false;
    finishReset();
    el("hintText").textContent = "重新识别请求失败，请重试。";
  }
});

tick();
setInterval(tick, 300);

// 标签页/预览面板切到后台时浏览器会把定时器节流（可能降到一分钟一次），
// 切回来立刻补一次，避免看起来像「卡住了」。
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) tick();
});
window.addEventListener("focus", tick);


// 手动分析使用标准坐标，后台轮询只刷新实时区，不改动正在编辑的副本。
const editor = el("editor");
const startBoard = ["rnbakabnr","         "," c     c ","p p p p p","         ",
                    "         ","P P P P P"," C     C ","         ","RNBAKABNR"];
let draft, historyBoards, brush = " ";
function paint() {
  el("draft").innerHTML = boardSVG(draft, null);
  el("undo").disabled = !historyBoards.length;
  el("editError").textContent = "";
  [...el("squares").children].forEach((button, i) => {
    const r = Math.floor(i / 9), f = i % 9;
    const ch = draft[r][f];
    const name = ch === " " ? "空" : (ch === ch.toUpperCase() ? "红" : "黑") + PIECE_CHAR[ch];
    button.setAttribute("aria-label", `${r+1}行${f+1}列 ${name}`);
  });
}
function choose(ch) {
  brush = ch;
  for (const b of el("pieces").children) b.setAttribute("aria-pressed", String(b.value === ch));
}
for (const ch of "KABNRCPkabnrcp ") {
  const b = document.createElement("button");
  b.value = ch;
  b.textContent = PIECE_CHAR[ch] || "擦除";
  b.className = ch === " " ? "erase" : ch === ch.toUpperCase() ? "red" : "black";
  b.onclick = () => choose(ch);
  el("pieces").append(b);
}
for (let i = 0; i < 90; i++) {
  const b = document.createElement("button");
  b.onclick = () => {
    const r = Math.floor(i / 9), f = i % 9;
    if (draft[r][f] === brush) return;
    historyBoards.push([...draft]);
    draft[r] = draft[r].slice(0,f) + brush + draft[r].slice(f+1);
    paint();
  };
  el("squares").append(b);
}
el("edit").onclick = () => {
  draft = currentState.board?.length ? [...currentState.board] : [...startBoard];
  historyBoards = [];
  el("turn").value = currentState.side || "w";
  choose(" ");
  paint();
  editor.showModal();
};
el("dismiss").onclick = () => editor.close();
el("undo").onclick = () => { draft = historyBoards.pop(); paint(); };
el("initial").onclick = () => { historyBoards.push(draft); draft = [...startBoard]; paint(); };
async function change(path, data) {
  generation++;
  el("controlError").textContent = "";
  posting = true;
  el("switchTurn").disabled = el("speed").disabled = el("apply").disabled = el("resyncBtn").disabled = true;
  try {
    const res = await fetch("/api/" + path, {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(data), signal:AbortSignal.timeout(5000)});
    if (!res.ok) {
      const message = (await res.json()).detail;
      throw new Error(typeof message === "string" ? message : "参数有误，请检查后再试");
    }
    if (path === "position") editor.close();
    render({...currentState, move:null, status:"starting", message:"正在应用更改…"});
  } finally {
    posting = false;
    el("switchTurn").disabled = el("speed").disabled = el("apply").disabled = el("resyncBtn").disabled = false;
    if (pendingTick) await pendingTick;
    await tick();
  }
}
el("apply").onclick = async () => {
  try { await change("position", {board:draft, side:el("turn").value}); }
  catch (e) { el("editError").textContent = e.message; }
};
el("speed").onchange = async () => {
  try { await change("settings", {millis:Number(el("speed").value)}); }
  catch (e) { el("controlError").textContent = e.message; }
};

el("switchTurn").onclick = async () => {
  const {board, side} = currentState;
  try { await change("turn", {board, side:side === "w" ? "b" : "w"}); }
  catch (e) { el("controlError").textContent = e.message; }
};
