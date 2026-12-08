"""Full-featured Streamlit dashboard — no plotly, uses streamlit native charts."""
import json
import time
from datetime import datetime
from pathlib import Path
import streamlit as st
import pandas as pd

STATE_FILE   = Path("trader_state.json")
CONFIG_FILE  = Path("trader_config.json")
EVENT_FILE   = Path("trader_events.jsonl")
HISTORY_FILE = Path("ui_history.jsonl")
KILL_FILE    = Path("KILL")

st.set_page_config(page_title="AI Grid Controller", page_icon="🤖", layout="wide")

# ---------- helpers ----------
def _load_json(p: Path) -> dict:
    if not p.exists(): return {}
    try: return json.loads(p.read_text())
    except Exception: return {}

def _save_json_atomic(p: Path, d: dict):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, indent=2))
    tmp.replace(p)

def _load_events(max_lines=5000) -> list:
    if not EVENT_FILE.exists(): return []
    try:
        lines = EVENT_FILE.read_text().strip().splitlines()[-max_lines:]
        out = []
        for line in lines:
            try: out.append(json.loads(line))
            except Exception: continue
        return out
    except Exception:
        return []

def _append_history(state: dict):
    if not state or "equity" not in state: return
    entry = {
        "time": datetime.utcnow().isoformat() + "Z",
        "equity": float(state.get("equity", 0)),
        "balance": float(state.get("balance", 0)),
        "basket_pnl": float(state.get("basket_pnl", 0)),
        "open_positions": int(state.get("open_positions", 0)),
        "latency_ms": float(state.get("latency_ms", 0)),
    }
    if HISTORY_FILE.exists():
        try:
            last = HISTORY_FILE.read_text().strip().splitlines()[-1:]
            if last:
                prev = json.loads(last[0])
                t0 = datetime.fromisoformat(prev["time"].replace("Z", ""))
                t1 = datetime.fromisoformat(entry["time"].replace("Z", ""))
                if (t1 - t0).total_seconds() < 10:
                    return
        except Exception:
            pass
    with open(HISTORY_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
    try:
        lines = HISTORY_FILE.read_text().strip().splitlines()
        if len(lines) > 50000:
            HISTORY_FILE.write_text("\n".join(lines[-50000:]) + "\n")
    except Exception:
        pass

def _load_history() -> pd.DataFrame:
    if not HISTORY_FILE.exists(): return pd.DataFrame()
    try:
        rows = []
        for line in HISTORY_FILE.read_text().strip().splitlines():
            try:
                e = json.loads(line)
                e["time"] = pd.to_datetime(e["time"])
                rows.append(e)
            except Exception:
                continue
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.set_index("time")
        return df
    except Exception:
        return pd.DataFrame()

# ---------- load ----------
state = _load_json(STATE_FILE)
config = _load_json(CONFIG_FILE)
events = _load_events()
_append_history(state)
history = _load_history()

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    auto_refresh = st.checkbox("Auto-refresh", value=True)
    refresh_sec = st.slider("Interval (s)", 2, 30, 5)
    if st.button("🔄 Refresh now"):
        st.rerun()

    st.divider()
    st.markdown("### 🚨 Emergency")
    if KILL_FILE.exists():
        st.error("🔴 KILL file present — trader halted")
        if st.button("Remove KILL (resume)"):
            KILL_FILE.unlink()
            st.success("KILL removed")
            time.sleep(0.5)
            st.rerun()
    else:
        if st.button("🛑 Halt trader (create KILL)"):
            KILL_FILE.write_text("halted from dashboard")
            st.warning("KILL created — trader stops within 2s")
            time.sleep(0.5)
            st.rerun()

    st.divider()
    st.markdown("### 🏥 Trader health")
    last_update = state.get("last_update", "")
    try:
        last_dt = datetime.fromisoformat(last_update.replace("Z", ""))
        age = (datetime.utcnow() - last_dt).total_seconds()
        if age < 30:    st.success(f"🟢 Alive ({age:.0f}s ago)")
        elif age < 120: st.warning(f"🟡 Stale ({age:.0f}s ago)")
        else:           st.error(f"🔴 Dead ({age:.0f}s ago)")
    except Exception:
        st.error("No state file")

# ---------- tabs ----------
tab_ov, tab_ch, tab_ev, tab_set, tab_lat, tab_diag = st.tabs([
    "📊 Overview", "📈 Charts", "📜 Events", "⚙️ Settings", "📡 Latency", "🔍 Diagnostics"
])

# ====================== OVERVIEW ======================
with tab_ov:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Equity", f"{state.get('equity', 0):,.2f} {state.get('currency', '')}")
    c2.metric("Balance", f"{state.get('balance', 0):,.2f}")
    pnl = float(state.get("basket_pnl", 0))
    c3.metric("Basket PnL", f"{pnl:+,.2f}", delta=f"{pnl:+.2f}")
    lat = float(state.get("latency_ms", -1))
    c4.metric("Latency", f"{lat:.0f} ms" if lat >= 0 else "—",
              delta=state.get("latency_status", "UNKNOWN"))

    st.divider()
    st.subheader("Active Basket")
    npos = int(state.get("open_positions", 0))
    if npos > 0:
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Positions", npos)
        b2.metric("Net lots", f"{state.get('net_lots', 0):+.2f}")
        b3.metric("Basket PnL", f"{state.get('basket_pnl', 0):+,.2f}")
        b4.metric("Peak PnL", f"{state.get('peak_pnl', 0):+,.2f}")
        cycle = state.get("cycle_start")
        if cycle:
            try:
                age = (datetime.utcnow() - datetime.fromisoformat(cycle.replace("Z", ""))).total_seconds() / 60
                b5.metric("Hold time", f"{age:.1f} min")
            except Exception:
                pass
        st.caption(
            f"Last action: **{state.get('action_result', '—')}** "
            f"(action={state.get('action', '—')}, exit={state.get('exit_reason', '—')})"
        )
        st.caption(
            f"Hedges this cycle: **{state.get('hedges_this_cycle', 0)}** · "
            f"Pullback: **{state.get('pullback_pips', 0):.1f} pips**"
        )
    else:
        st.info("No active basket — grid armed, waiting for fill.")

    st.divider()
    st.subheader("Market Features (AI inputs)")
    mf = state.get("market_features", {})
    if mf:
        f1, f2, f3, f4, f5 = st.columns(5)
        f1.metric("ATR Ratio", f"{mf.get('ATR_Ratio', 0):.2f}")
        f2.metric("ADX", f"{mf.get('ADX', 0):.1f}")
        f3.metric("RSI", f"{mf.get('RSI', 0):.1f}")
        f4.metric("EMA Norm", f"{mf.get('EMA_Fast_Diff', 0):+.2f}")
        f5.metric("Spread Ratio", f"{mf.get('Spread_Ratio', 0):.3f}")
        st.caption(f"Ticker: **{state.get('ticker', '—')}** · Close: {mf.get('close', 0):.5f}")

# ====================== CHARTS ======================
with tab_ch:
    st.subheader("Equity & PnL history")
    st.caption(f"{len(history)} snapshots · built from dashboard observations every {refresh_sec}s")

    if len(history) < 2:
        st.info("Not enough data yet. Leave the dashboard open — it builds history automatically.")
    else:
        st.markdown("**Equity**")
        st.line_chart(history[["equity"]], height=250)

        st.markdown("**Basket PnL**")
        st.line_chart(history[["basket_pnl"]], height=220)

        st.markdown("**Open positions**")
        st.bar_chart(history[["open_positions"]], height=200)

        st.markdown("**Latency (ms)**")
        st.line_chart(history[["latency_ms"]], height=180)

# ====================== EVENTS ======================
with tab_ev:
    if not events:
        st.info("No events yet.")
    else:
        type_counts = {}
        for e in events:
            t = e.get("type", "?")
            type_counts[t] = type_counts.get(t, 0) + 1
        st.subheader("Event summary")
        cols = st.columns(min(max(len(type_counts), 1), 6))
        for i, (t, cnt) in enumerate(sorted(type_counts.items(), key=lambda x: -x[1])):
            if i < 6:
                cols[i].metric(t, cnt)

        st.divider()
        closes = [e for e in events if e.get("type") in
                  ("CLOSE", "FLOOR", "MODEL", "TIMER", "TIMEOUT", "EMERGENCY", "EQUALIZE")]
        wins = sum(1 for e in closes if e.get("pnl", 0) > 0)
        losses = sum(1 for e in closes if e.get("pnl", 0) < 0)
        if wins + losses > 0:
            c1, c2, c3 = st.columns(3)
            c1.metric("Wins", wins)
            c2.metric("Losses", losses)
            c3.metric("Win rate", f"{100*wins/(wins+losses):.1f}%")

        st.divider()
        st.subheader("Filter")
        fc1, fc2 = st.columns(2)
        types = sorted(set(e.get("type", "?") for e in events))
        sel = fc1.multiselect("Event types", types, default=types)
        limit = fc2.slider("Show last", 20, 500, 100, 20)

        shown = [e for e in events if e.get("type") in sel][-limit:]

        st.subheader(f"Recent {len(shown)} events")
        for e in reversed(shown):
            t = e.get("time", "")[:19]
            typ = e.get("type", "?")
            body = {k: v for k, v in e.items() if k not in ("time", "type")}
            if typ in ("EMERGENCY", "ORDER_FAIL", "LATENCY_CRITICAL", "EQUALIZE_FAIL"):
                st.error(f"`{t}`  **{typ}**  {body}")
            elif typ in ("CLOSE", "FLOOR", "MODEL", "TIMER", "TIMEOUT", "EQUALIZE"):
                st.success(f"`{t}`  **{typ}**  {body}")
            elif typ == "ADD_GRID":
                st.info(f"`{t}`  **{typ}**  {body}")
            else:
                st.text(f"`{t}`  {typ}  {body}")

# ====================== SETTINGS ======================
with tab_set:
    st.caption("Writes to trader_config.json atomically. Trader picks up new values within ~2 seconds.")

    with st.form("settings_form"):
        st.subheader("Grid")
        g1, g2, g3 = st.columns(3)
        lot = g1.number_input("Lot size", 0.01, 1.0,
                              float(config.get("lot_size", 0.01)), 0.01)
        glv = g2.number_input("Grid levels per side", 1, 20,
                              int(config.get("grid_levels_per_side", 3)))
        gst = g3.number_input("Grid step (pips)", 10, 5000,
                              int(config.get("grid_step_pips", 500)), 10)

        st.subheader("Profit Floor")
        p1, p2, p3, p4 = st.columns(4)
        fft = p1.number_input("Floor trigger ($)", 0.1, 1000.0,
                              float(config.get("floor_first_trigger", 10.0)), 0.5)
        fff = p2.number_input("First floor ($)", 0.1, 1000.0,
                              float(config.get("floor_first_floor", 5.0)), 0.5)
        fst = p3.number_input("Floor step ($)", 0.1, 100.0,
                              float(config.get("floor_step", 2.0)), 0.5)
        fme = p4.number_input("Min exit ($)", 0.1, 100.0,
                              float(config.get("floor_min_exit", 1.0)), 0.1)

        st.subheader("Timer")
        t1, t2, t3, t4 = st.columns(4)
        stb = t1.number_input("Soft timer (bars)", 1, 200,
                              int(config.get("soft_timer_bars", 4)))
        htb = t2.number_input("Hard timer (bars)", 1, 500,
                              int(config.get("hard_timer_bars", 12)))
        tst = t3.number_input("Start target ($)", 0.1, 100.0,
                              float(config.get("timer_start_target", 10.0)), 0.5)
        tmt = t4.number_input("Min target ($)", 0.1, 100.0,
                              float(config.get("timer_min_target", 3.0)), 0.1)

        st.subheader("Safety & Equalize")
        s1, s2, s3, s4, s5 = st.columns(5)
        ebl = s1.number_input("Basket loss cap ($)", 1.0, 10000.0,
                              float(config.get("emergency_basket_loss", 20.0)), 5.0)
        edd = s2.number_input("Emergency DD", -0.50, -0.01,
                              float(config.get("emergency_dd", -0.15)), 0.01)
        epos = s3.number_input("Emergency pos", 3, 100,
                               int(config.get("emergency_positions", 6)))
        eeu = s4.number_input("Equalize exit ($)", 0.1, 100.0,
                              float(config.get("equalize_exit_usd", 2.0)), 0.5)
        emn = s5.number_input("Equalize net", 0.001, 1.0,
                              float(config.get("equalize_min_net", 0.005)), 0.001, format="%.3f")

        st.subheader("Hedge & Hold")
        h1, h2, h3 = st.columns(3)
        mhpc = h1.number_input("Max hedges/cycle", 1, 20,
                               int(config.get("max_hedges_per_cycle", 3)))
        mhb = h2.number_input("Max hold (bars)", 10, 1000,
                              int(config.get("max_hold_bars", 48)))
        minhb = h3.number_input("Min hold (bars)", 1, 100,
                                int(config.get("min_hold_bars", 2)))

        st.subheader("Control")
        paused = st.checkbox("Pause trading (trader runs but takes no action)",
                             value=bool(config.get("paused", False)))

        if st.form_submit_button("💾 Save all settings", type="primary"):
            new_cfg = {
                **config,
                "lot_size": lot,
                "grid_levels_per_side": int(glv),
                "grid_step_pips": int(gst),
                "floor_first_trigger": float(fft),
                "floor_first_floor": float(fff),
                "floor_step": float(fst),
                "floor_min_exit": float(fme),
                "soft_timer_bars": int(stb),
                "hard_timer_bars": int(htb),
                "timer_start_target": float(tst),
                "timer_min_target": float(tmt),
                "emergency_basket_loss": float(ebl),
                "emergency_dd": float(edd),
                "emergency_positions": int(epos),
                "equalize_exit_usd": float(eeu),
                "equalize_min_net": float(emn),
                "max_hedges_per_cycle": int(mhpc),
                "max_hold_bars": int(mhb),
                "min_hold_bars": int(minhb),
                "paused": bool(paused),
            }
            _save_json_atomic(CONFIG_FILE, new_cfg)
            st.success("✅ Saved. Trader picks up within ~2s.")
            time.sleep(0.5)
            st.rerun()

    st.divider()
    with st.expander("View current config file"):
        st.json(config)

# ====================== LATENCY ======================
with tab_lat:
    lat = float(state.get("latency_ms", -1))
    status = state.get("latency_status", "UNKNOWN")

    c1, c2 = st.columns([1, 2])
    c1.metric("Current", f"{lat:.0f} ms" if lat >= 0 else "—", delta=status)
    c2.markdown(
        "**Thresholds:** 🟢 FAST <80ms · 🟢 OK 80–250ms · "
        "🟡 SLOW 250–600ms · 🔴 CRITICAL >600ms (trader pauses)"
    )

    if len(history) > 1:
        st.divider()
        st.subheader("Latency over time")
        st.line_chart(history[["latency_ms"]], height=250)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Min", f"{history['latency_ms'].min():.0f} ms")
        c2.metric("Max", f"{history['latency_ms'].max():.0f} ms")
        c3.metric("Mean", f"{history['latency_ms'].mean():.0f} ms")
        c4.metric("Samples", len(history))

    st.divider()
    st.subheader("Network incidents")
    net_events = [e for e in events
                  if "LATENCY" in e.get("type", "").upper()
                  or "ORDER_FAIL" in e.get("type", "")]
    if net_events:
        for e in reversed(net_events[-30:]):
            st.error(f"`{e.get('time', '')[:19]}`  {e.get('type')}  "
                     f"{e.get('ms', e.get('desc', ''))}")
    else:
        st.success("No network incidents logged.")

# ====================== DIAGNOSTICS ======================
with tab_diag:
    st.subheader("Files")
    file_checks = [
        ("trader_state.json", STATE_FILE, False),
        ("trader_config.json", CONFIG_FILE, False),
        ("trader_events.jsonl", EVENT_FILE, False),
        ("ui_history.jsonl", HISTORY_FILE, False),
        ("models/grid_classifier.pkl", Path("models/grid_classifier.pkl"), False),
        ("KILL", KILL_FILE, True),
    ]
    for name, path, is_kill in file_checks:
        exists = path.exists()
        if is_kill:
            st.write(f"{'🔴' if exists else '🟢'} `{name}` — "
                     f"{'PRESENT (trader halted)' if exists else 'absent'}")
        else:
            st.write(f"{'🟢' if exists else '🔴'} `{name}` — "
                     f"{'present' if exists else 'MISSING'}")

    st.divider()
    st.subheader("Model")
    try:
        import joblib
        b = joblib.load("models/grid_classifier.pkl")
        st.write(f"**Symbol:** `{b['symbol']}`")
        st.write(f"**Features:** {len(b['features'])}")
        st.code(str(b["features"]))
    except Exception as e:
        st.error(f"Model load failed: {e}")

    st.divider()
    st.subheader("Raw state")
    st.json(state)

    st.divider()
    st.subheader("Maintenance")
    c1, c2 = st.columns(2)
    if c1.button("🗑️ Clear UI history"):
        if HISTORY_FILE.exists():
            HISTORY_FILE.unlink()
        st.success("UI history cleared.")
        time.sleep(0.5)
        st.rerun()
    if c2.button("🗑️ Clear stale state file"):
        if STATE_FILE.exists():
            STATE_FILE.unlink()
        st.success("trader_state.json deleted — trader will bootstrap fresh on next loop.")
        time.sleep(0.5)
        st.rerun()

# ---------- auto refresh ----------
if auto_refresh:
    time.sleep(refresh_sec)
    st.rerun()