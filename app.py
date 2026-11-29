"""
Box Box Flags — Formula 1 Pit-Wall Strategy & Race Control Simulator
Built with Streamlit, Plotly, pandas, OpenF1 API, Flagsmith SDK, and Google Gemini 2.5 Flash.
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from flagsmith_engine import FlagsmithEngine, RaceControlFlags
from openf1_client import OpenF1Client
from race_engineer import RaceEngineer

load_dotenv()

# ---------------------------------------------------------------------------
# Page Config & Dark-Mode F1 Pit-Wall Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Box Box Flags | F1 Pit-Wall Simulator",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded",
)

COMPOUND_COLORS = {
    "SOFT": "#FF2E2E",
    "MEDIUM": "#FFD12E",
    "HARD": "#F0F2F5",
    "INTER": "#39B54A",
    "WET": "#0090FF",
}

COMPOUND_PACE_DELTA = {
    "SOFT": -0.75,
    "MEDIUM": 0.0,
    "HARD": 0.55,
    "INTER": 2.40,
    "WET": 4.60,
}

COMPOUND_DEG_RATE = {
    "SOFT": 0.145,
    "MEDIUM": 0.085,
    "HARD": 0.048,
    "INTER": 0.070,
    "WET": 0.060,
}

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B0E14;
        color: #E6EDF3;
    }
    .telemetry-bar {
        display: grid;
        grid-template-columns: repeat(7, minmax(110px, 1fr));
        gap: 10px;
        background: linear-gradient(135deg, #131822 0%, #19202D 100%);
        border: 1px solid #2A3242;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 16px;
    }
    .tele-cell {
        display: flex;
        flex-direction: column;
        gap: 2px;
    }
    .tele-label {
        font-size: 0.70rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #8B949E;
        font-weight: 600;
    }
    .tele-val {
        font-size: 0.98rem;
        font-weight: 700;
        font-family: 'Consolas', 'Courier New', monospace;
        color: #F0F6FC;
    }
    .badge {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .badge-green { background: #123524; color: #3FB950; border: 1px solid #2EA043; }
    .badge-yellow { background: #3D2E00; color: #F2CC60; border: 1px solid #D29922; }
    .badge-red { background: #3B1219; color: #FF7B72; border: 1px solid #F85149; }
    .badge-blue { background: #0C2D6B; color: #79C0FF; border: 1px solid #388BFD; }
    .badge-purple { background: #271947; color: #D2A8FF; border: 1px solid #8957E5; }
    .radio-card {
        background: #141923;
        border-left: 4px solid #E10600;
        border-radius: 6px;
        padding: 10px 12px;
        margin-bottom: 8px;
    }
    .radio-card-box {
        border-left-color: #FFD12E;
        background: #1D1A12;
    }
    .radio-meta {
        font-size: 0.75rem;
        color: #8B949E;
        margin-bottom: 3px;
        font-family: 'Consolas', monospace;
    }
    .radio-msg {
        font-size: 0.90rem;
        color: #E6EDF3;
        line-height: 1.35;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Clients & Data Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def get_openf1_client() -> OpenF1Client:
    return OpenF1Client()


@st.cache_data(ttl=3600, show_spinner=False)
def load_sessions() -> tuple[List[Dict[str, Any]], str]:
    client = get_openf1_client()
    sessions = client.get_race_sessions(preferred_year=2026)
    return sessions, client.last_source


@st.cache_data(ttl=3600, show_spinner=False)
def load_drivers(session_key: int) -> tuple[List[Dict[str, Any]], str]:
    client = get_openf1_client()
    drivers = client.get_drivers(session_key)
    return drivers, client.last_source


@st.cache_data(ttl=3600, show_spinner=False)
def load_baseline(session_key: int, driver_number: int) -> tuple[Dict[str, Any], str]:
    client = get_openf1_client()
    baseline = client.build_race_baseline(session_key, driver_number)
    return baseline, client.last_source


# ---------------------------------------------------------------------------
# Simulation Physics Engine
# ---------------------------------------------------------------------------
def simulate_single_lap(
    lap_info: Dict[str, Any],
    median_lap: float,
    compound: str,
    tire_age: int,
    engine_mode: str,
    flags: RaceControlFlags,
    pit_now: bool,
    new_compound: Optional[str],
    prev_sim_cum: float,
    prev_real_cum: float,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Advance simulation by one lap and return updated state and telemetry row."""
    rng = rng or random.Random()
    rain_active = flags.weather_chaos_override or (lap_info.get("rainfall", 0) > 0)
    active_compound = compound
    active_age = tire_age
    pit_event = False
    pit_loss = 0.0
    pit_note = ""

    if pit_now and new_compound:
        active_compound = new_compound
        active_age = 0
        pit_event = True
        pit_loss = flags.pit_loss_seconds
        error_prob = 0.15 if flags.pit_crew_aggression_mode == "HIGH_RISK_2_1S" else 0.01
        if rng.random() < error_prob:
            pit_loss += 4.5
            pit_note = f"Wheel-gun error (+4.5s, {flags.pit_crew_aggression_mode})"

    # Base lap time around circuit median
    base = median_lap + COMPOUND_PACE_DELTA.get(active_compound, 0.0)
    deg_penalty = active_age * COMPOUND_DEG_RATE.get(active_compound, 0.08)

    # Engine mode impact
    if engine_mode == "Push":
        base -= 0.45
        age_increment = 1.35
    else:  # Conserve
        base += 0.35
        age_increment = 0.70

    # Strategy subtle pace tuning
    if flags.ai_pit_wall_strategy == "aggressive_undercut":
        base -= 0.12
    else:
        deg_penalty *= 0.85

    # Rain physics: slicks lose +8.5s/lap in rain
    weather_penalty = 0.0
    if rain_active and active_compound in {"SOFT", "MEDIUM", "HARD"}:
        weather_penalty = 8.5
    elif rain_active and active_compound in {"INTER", "WET"}:
        weather_penalty = -2.1 if active_compound == "INTER" else -1.4

    # Safety car neutralizes pace and compresses gaps
    if flags.fia_safety_car_override:
        sim_lap_time = median_lap * 1.32 + pit_loss
    else:
        noise = rng.uniform(-0.18, 0.18)
        sim_lap_time = base + deg_penalty + weather_penalty + pit_loss + noise

    if lap_info["lap_number"] == 1:
        sim_lap_time += 4.2

    real_lap_time = float(lap_info["lap_duration"])
    real_cum = prev_real_cum + real_lap_time
    sim_cum = prev_sim_cum + sim_lap_time

    # Safety car compresses existing delta toward 0
    if flags.fia_safety_car_override:
        compressed_delta = (sim_cum - real_cum) * 0.55
        sim_cum = real_cum + compressed_delta

    cum_delta = sim_cum - real_cum

    return {
        "lap_number": lap_info["lap_number"],
        "real_lap_time": round(real_lap_time, 3),
        "sim_lap_time": round(sim_lap_time, 3),
        "real_cum_time": round(real_cum, 3),
        "sim_cum_time": round(sim_cum, 3),
        "cum_delta": round(cum_delta, 3),
        "compound": active_compound,
        "tire_age": round(active_age + age_increment, 1),
        "rain_active": rain_active,
        "safety_car": flags.fia_safety_car_override,
        "pit_event": pit_event,
        "pit_loss": round(pit_loss, 2),
        "pit_note": pit_note,
        "strategy_variant": flags.ai_pit_wall_strategy,
    }


def run_monte_carlo_ab(
    baseline: Dict[str, Any],
    base_flags: RaceControlFlags,
    flagsmith_engine: Optional[FlagsmithEngine] = None,
    n_races: int = 30,
) -> pd.DataFrame:
    """
    Run a 30-Race Monte Carlo A/B Experiment across 30 unique session IDs evaluated
    through Flagsmith's multivariate split, logging strategy_win events to Flagsmith.
    """
    laps = baseline["laps"]
    median_lap = baseline["median_lap_time"]
    total_laps = len(laps)
    records: List[Dict[str, Any]] = []
    run_tag = random.randint(1000, 9999)

    for race_idx in range(n_races):
        mc_session_id = f"mc_{baseline['session_key']}_{baseline['driver_number']}_{run_tag}_{race_idx + 1}"
        if flagsmith_engine is not None and flagsmith_engine.is_live:
            evaluated = flagsmith_engine.get_lap_flags(mc_session_id)
            variant = evaluated.ai_pit_wall_strategy
            crew_mode = evaluated.pit_crew_aggression_mode
        else:
            variant = "aggressive_undercut" if race_idx < (n_races // 2) else "tire_whisperer_overcut"
            crew_mode = base_flags.pit_crew_aggression_mode
        rng = random.Random(2026 + race_idx * 37)

        # Stochastic race conditions
        sc_start = rng.randint(10, max(12, total_laps - 10)) if rng.random() < 0.55 else -1
        rain_start = rng.randint(15, max(17, total_laps - 8)) if rng.random() < 0.35 else -1
        rain_len = rng.randint(5, 11)

        compound = "MEDIUM"
        tire_age = 0.0
        sim_cum = 0.0
        real_cum = 0.0

        for lap_info in laps:
            lap_num = lap_info["lap_number"]
            sc_on = sc_start != -1 and (sc_start <= lap_num <= sc_start + 2)
            rain_on = rain_start != -1 and (rain_start <= lap_num < rain_start + rain_len)

            lap_flags = RaceControlFlags(
                fia_safety_car_override=sc_on,
                weather_chaos_override=rain_on,
                ai_pit_wall_strategy=variant,
                pit_crew_aggression_mode=crew_mode,
            )

            # Automated strategy pit logic per variant
            pit_now = False
            new_compound = None
            laps_left = total_laps - lap_num

            if rain_on and compound in {"SOFT", "MEDIUM", "HARD"} and laps_left >= 2:
                pit_now, new_compound = True, "INTER"
            elif not rain_on and compound in {"INTER", "WET"} and laps_left >= 3:
                pit_now, new_compound = True, ("SOFT" if laps_left <= 16 else "MEDIUM")
            elif sc_on and tire_age >= 11 and laps_left >= 6:
                pit_now, new_compound = True, ("HARD" if laps_left > 22 else "MEDIUM")
            elif variant == "aggressive_undercut" and tire_age >= 16 and laps_left >= 7:
                pit_now, new_compound = True, ("SOFT" if laps_left <= 15 else "HARD")
            elif variant == "tire_whisperer_overcut" and tire_age >= 25 and laps_left >= 6:
                pit_now, new_compound = True, ("MEDIUM" if laps_left > 14 else "SOFT")

            engine_mode = "Push" if (variant == "aggressive_undercut" and tire_age < 12) else "Conserve"

            step = simulate_single_lap(
                lap_info=lap_info,
                median_lap=median_lap,
                compound=compound,
                tire_age=int(round(tire_age)),
                engine_mode=engine_mode,
                flags=lap_flags,
                pit_now=pit_now,
                new_compound=new_compound,
                prev_sim_cum=sim_cum,
                prev_real_cum=real_cum,
                rng=rng,
            )
            compound = step["compound"]
            tire_age = step["tire_age"]
            sim_cum = step["sim_cum_time"]
            real_cum = step["real_cum_time"]

        final_delta = round(sim_cum - real_cum, 3)
        beat_openf1 = final_delta < 0
        event_logged = False
        if beat_openf1 and flagsmith_engine is not None and flagsmith_engine.is_live:
            event_logged = flagsmith_engine.track_strategy_win(
                session_id=mc_session_id,
                time_saved_seconds=abs(final_delta),
                strategy_variant=variant,
            )
        records.append(
            {
                "race_id": race_idx + 1,
                "session_id": mc_session_id,
                "variant": variant,
                "final_delta_s": final_delta,
                "beat_openf1": beat_openf1,
                "event_logged": event_logged,
                "sim_total_s": round(sim_cum, 2),
                "real_total_s": round(real_cum, 2),
            }
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def reset_simulation(starting_compound: str = "MEDIUM") -> None:
    st.session_state.sim_lap_idx = 0
    st.session_state.sim_compound = starting_compound
    st.session_state.sim_tire_age = 0.0
    st.session_state.sim_cum_time = 0.0
    st.session_state.real_cum_time = 0.0
    st.session_state.sim_history = []
    st.session_state.radio_feed = []
    st.session_state.win_tracked = False
    st.session_state.mc_results = None
    st.session_state.last_flag_snapshot = None


if "sim_lap_idx" not in st.session_state:
    reset_simulation()


# ---------------------------------------------------------------------------
# Sidebar: Race Selection, Flagsmith Overrides & API Status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🏎️ Box Box Flags")
    st.caption("F1 Pit-Wall Strategy & Race Control Simulator")

    sessions, sess_src = load_sessions()
    session_labels = [
        f"{s.get('year', '')} {s.get('country_name', s.get('location', 'GP'))} — {s.get('circuit_short_name', '')}"
        for s in sessions
    ]
    selected_sess_idx = st.selectbox(
        "Select Grand Prix",
        range(len(sessions)),
        format_func=lambda i: session_labels[i],
    )
    selected_session = sessions[selected_sess_idx]
    session_key = int(selected_session["session_key"])

    drivers, drv_src = load_drivers(session_key)
    driver_labels = [
        f"#{d.get('driver_number')} {d.get('name_acronym', '')} — {d.get('team_name', 'Team')}"
        for d in drivers
    ]
    selected_drv_idx = st.selectbox(
        "Select Driver",
        range(len(drivers)),
        format_func=lambda i: driver_labels[i],
    )
    selected_driver = drivers[selected_drv_idx]
    driver_number = int(selected_driver["driver_number"])
    team_color = f"#{str(selected_driver.get('team_colour') or 'E10600').lstrip('#')}"

    sim_context_key = f"{session_key}_{driver_number}"
    if st.session_state.get("active_context") != sim_context_key:
        st.session_state.active_context = sim_context_key
        reset_simulation()

    baseline, base_src = load_baseline(session_key, driver_number)
    total_laps = baseline["total_laps"]

    st.divider()
    st.subheader("🚩 Flagsmith Control")
    default_identity = f"race_{session_key}_drv_{driver_number}"
    identity_id = st.text_input("Flagsmith Identity (session_id)", value=default_identity)

    flagsmith_engine = FlagsmithEngine()
    gemini_engineer = RaceEngineer()

    st.caption(
        f"OpenF1: `{base_src.upper()}` | "
        f"Flagsmith: `{'LIVE' if flagsmith_engine.is_live else 'LOCAL DEFAULT'}` | "
        f"Gemini: `{'LIVE' if gemini_engineer.is_live else 'FALLBACK'}`"
    )
    if flagsmith_engine.last_error:
        st.warning(f"Flagsmith Notice: {flagsmith_engine.last_error}")

    override_mode = st.checkbox("Local Sandbox Overrides", value=not flagsmith_engine.is_live)
    local_overrides: Dict[str, Any] = {}
    if override_mode:
        sc_ov = st.toggle("fia_safety_car_override", value=False)
        rain_ov = st.toggle("weather_chaos_override (Rain)", value=False)
        strat_ov = st.selectbox(
            "ai_pit_wall_strategy",
            ["aggressive_undercut", "tire_whisperer_overcut"],
        )
        crew_ov = st.selectbox(
            "pit_crew_aggression_mode",
            ["SAFE_STOP_2_9S", "HIGH_RISK_2_1S"],
        )
        local_overrides = {
            "fia_safety_car_override": sc_ov,
            "weather_chaos_override": rain_ov,
            "weather_chaos_payload": {"intensity": "heavy"} if rain_ov else {},
            "ai_pit_wall_strategy": strat_ov,
            "pit_crew_aggression_mode": crew_ov,
        }

    auto_ai_pit = st.checkbox("Auto-execute Gemini BOX BOX calls", value=False)


# Evaluate current Flagsmith flags for top bar & next lap
current_flags = flagsmith_engine.get_lap_flags(identity_id, local_overrides=local_overrides)

# ---------------------------------------------------------------------------
# Helper to Advance N Laps
# ---------------------------------------------------------------------------
def advance_laps(
    num_laps: int,
    engine_mode: str,
    pit_on_first: bool = False,
    pit_compound: Optional[str] = None,
) -> None:
    laps = baseline["laps"]
    for step_i in range(num_laps):
        idx = st.session_state.sim_lap_idx
        if idx >= len(laps):
            break

        lap_info = laps[idx]
        lap_flags = flagsmith_engine.get_lap_flags(identity_id, local_overrides=local_overrides)

        # Log Flagsmith flag state changes to the chronological feed
        prev_snapshot = st.session_state.get("last_flag_snapshot")
        curr_snapshot = {
            "fia_safety_car_override": lap_flags.fia_safety_car_override,
            "weather_chaos_override": lap_flags.weather_chaos_override,
            "ai_pit_wall_strategy": lap_flags.ai_pit_wall_strategy,
            "pit_crew_aggression_mode": lap_flags.pit_crew_aggression_mode,
        }
        if prev_snapshot is not None and prev_snapshot != curr_snapshot:
            changed = [f"{k}={curr_snapshot[k]}" for k in curr_snapshot if prev_snapshot[k] != curr_snapshot[k]]
            st.session_state.radio_feed.insert(
                0,
                {
                    "lap": lap_info["lap_number"],
                    "call": "FLAGSMITH",
                    "recommended_compound": st.session_state.sim_compound,
                    "rationale": "Flagsmith live state change: " + ", ".join(changed),
                    "source": "flagsmith",
                    "pitted": False,
                },
            )
        st.session_state.last_flag_snapshot = curr_snapshot

        # Determine if AI auto-pit should trigger
        do_pit = pit_on_first and (step_i == 0)
        chosen_comp = pit_compound

        flag_changed = prev_snapshot is not None and prev_snapshot != curr_snapshot
        is_key_lap = (
            num_laps == 1
            or step_i == 0
            or flag_changed
            or lap_info["lap_number"] % 5 == 0
            or idx == len(laps) - 1
        )
        # Query Gemini Race Engineer (live LLM on single-lap steps & key burst laps)
        current_delta = st.session_state.sim_cum_time - st.session_state.real_cum_time
        radio = gemini_engineer.get_radio_call(
            current_lap=lap_info["lap_number"],
            total_laps=total_laps,
            compound=st.session_state.sim_compound,
            tire_age=int(round(st.session_state.sim_tire_age)),
            gap_delta=current_delta,
            flags=lap_flags.to_dict(),
            driver_acronym=str(selected_driver.get("name_acronym", "DRV")),
            circuit_name=str(selected_session.get("circuit_short_name", "Circuit")),
            use_llm=is_key_lap,
        )

        if auto_ai_pit and not do_pit and radio.call == "BOX BOX":
            do_pit = True
            chosen_comp = radio.recommended_compound

        res = simulate_single_lap(
            lap_info=lap_info,
            median_lap=baseline["median_lap_time"],
            compound=st.session_state.sim_compound,
            tire_age=int(round(st.session_state.sim_tire_age)),
            engine_mode=engine_mode,
            flags=lap_flags,
            pit_now=do_pit,
            new_compound=chosen_comp,
            prev_sim_cum=st.session_state.sim_cum_time,
            prev_real_cum=st.session_state.real_cum_time,
        )

        st.session_state.sim_lap_idx += 1
        st.session_state.sim_compound = res["compound"]
        st.session_state.sim_tire_age = res["tire_age"]
        st.session_state.sim_cum_time = res["sim_cum_time"]
        st.session_state.real_cum_time = res["real_cum_time"]
        st.session_state.sim_history.append(res)
        st.session_state.radio_feed.insert(
            0,
            {
                "lap": lap_info["lap_number"],
                "call": radio.call,
                "recommended_compound": radio.recommended_compound,
                "rationale": radio.rationale,
                "source": radio.source,
                "pitted": do_pit,
            },
        )

    # Track Flagsmith win event if race finished and beat OpenF1 baseline
    if st.session_state.sim_lap_idx >= len(laps) and not st.session_state.win_tracked:
        final_delta = st.session_state.sim_cum_time - st.session_state.real_cum_time
        if final_delta < 0:
            flagsmith_engine.track_strategy_win(
                session_id=identity_id,
                time_saved_seconds=abs(final_delta),
                strategy_variant=current_flags.ai_pit_wall_strategy,
            )
            st.session_state.win_tracked = True


# ---------------------------------------------------------------------------
# Top Telemetry Bar
# ---------------------------------------------------------------------------
current_lap_num = st.session_state.sim_lap_idx
latest_row = st.session_state.sim_history[-1] if st.session_state.sim_history else None
track_rain = current_flags.weather_chaos_override or (
    latest_row["rain_active"] if latest_row else False
)
track_temp = current_flags.override_track_temp or (
    baseline["laps"][min(current_lap_num, total_laps - 1)]["track_temperature"]
    if baseline["laps"]
    else 30.0
)
comp = st.session_state.sim_compound
comp_color = COMPOUND_COLORS.get(comp, "#FFFFFF")
fia_status = "🟡 SAFETY CAR" if current_flags.fia_safety_car_override else "🟢 GREEN FLAG"
weather_str = f"🌧️ WET ({track_temp:.1f}°C)" if track_rain else f"☀️ DRY ({track_temp:.1f}°C)"

st.markdown(
    f"""
    <div class="telemetry-bar" style="border-top: 3px solid {team_color};">
        <div class="tele-cell">
            <span class="tele-label">Grand Prix</span>
            <span class="tele-val">{selected_session.get('circuit_short_name', 'GP')} ({selected_session.get('year', '')})</span>
        </div>
        <div class="tele-cell">
            <span class="tele-label">Driver</span>
            <span class="tele-val" style="color:{team_color};">#{driver_number} {selected_driver.get('name_acronym', '')}</span>
        </div>
        <div class="tele-cell">
            <span class="tele-label">Current Lap</span>
            <span class="tele-val">{current_lap_num} / {total_laps}</span>
        </div>
        <div class="tele-cell">
            <span class="tele-label">Tire & Age</span>
            <span class="tele-val" style="color:{comp_color};">{comp} ({st.session_state.sim_tire_age:.0f}L)</span>
        </div>
        <div class="tele-cell">
            <span class="tele-label">Track Weather</span>
            <span class="tele-val">{weather_str}</span>
        </div>
        <div class="tele-cell">
            <span class="tele-label">FIA Flag Status</span>
            <span class="tele-val">{fia_status}</span>
        </div>
        <div class="tele-cell">
            <span class="tele-label">Flagsmith Strategy</span>
            <span class="tele-val">{current_flags.ai_pit_wall_strategy}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Live Flagsmith Status Badges
sc_badge = (
    '<span class="badge badge-yellow">fia_safety_car_override: ON (11.5s pit)</span>'
    if current_flags.fia_safety_car_override
    else '<span class="badge badge-green">fia_safety_car_override: OFF (22.0s pit)</span>'
)
wx_badge = (
    f'<span class="badge badge-blue">weather_chaos_override: RAIN ({current_flags.rain_intensity})</span>'
    if current_flags.weather_chaos_override
    else '<span class="badge badge-green">weather_chaos_override: DRY</span>'
)
strat_badge = f'<span class="badge badge-purple">ai_pit_wall_strategy: {current_flags.ai_pit_wall_strategy}</span>'
crew_badge = (
    f'<span class="badge badge-red">pit_crew_aggression_mode: {current_flags.pit_crew_aggression_mode}</span>'
    if current_flags.pit_crew_aggression_mode == "HIGH_RISK_2_1S"
    else f'<span class="badge badge-blue">pit_crew_aggression_mode: {current_flags.pit_crew_aggression_mode}</span>'
)
st.markdown(sc_badge + wx_badge + strat_badge + crew_badge, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Simulation Controls & Team Principal Actions
# ---------------------------------------------------------------------------
ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5, ctrl_col6 = st.columns([1.2, 1, 1, 1.2, 1.6, 1])

with ctrl_col1:
    engine_mode = st.radio("Engine Mode", ["Push", "Conserve"], horizontal=True)

with ctrl_col2:
    if st.button("▶ Step +1 Lap", use_container_width=True, disabled=current_lap_num >= total_laps):
        advance_laps(1, engine_mode)
        st.rerun()

with ctrl_col3:
    if st.button("⏩ +5 Laps", use_container_width=True, disabled=current_lap_num >= total_laps):
        advance_laps(5, engine_mode)
        st.rerun()

with ctrl_col4:
    if st.button("🏁 Finish Race", use_container_width=True, disabled=current_lap_num >= total_laps):
        advance_laps(total_laps - current_lap_num, engine_mode)
        st.rerun()

with ctrl_col5:
    if st.button("🧪 Run 30-Race Monte Carlo A/B Experiment", use_container_width=True, type="primary"):
        st.session_state.mc_results = run_monte_carlo_ab(
            baseline,
            current_flags,
            flagsmith_engine=flagsmith_engine,
            n_races=30,
        )

with ctrl_col6:
    if st.button("🔄 Reset Race", use_container_width=True):
        reset_simulation()
        st.rerun()

# ---------------------------------------------------------------------------
# Main Dashboard: Plotly Telemetry Chart + Live Team Radio & Pit-Wall Panel
# ---------------------------------------------------------------------------
chart_col, radio_col = st.columns([1.75, 1.0])

with chart_col:
    st.subheader("📈 Simulated Cumulative Time Delta vs. Real OpenF1 Historical Baseline")
    if st.session_state.sim_history:
        df = pd.DataFrame(st.session_state.sim_history)

        delta_val = df["cum_delta"].iloc[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulated Total", f"{df['sim_cum_time'].iloc[-1]:.2f}s")
        m2.metric("OpenF1 Real Total", f"{df['real_cum_time'].iloc[-1]:.2f}s")
        m3.metric(
            "Cumulative Delta",
            f"{delta_val:+.2f}s",
            delta=f"{'AHEAD' if delta_val < 0 else 'BEHIND'}",
            delta_color="inverse",
        )
        m4.metric("Pit Stops", int(df["pit_event"].sum()))

        fig = go.Figure()
        fig.add_hline(y=0, line_dash="dash", line_color="#8B949E", annotation_text="OpenF1 Baseline (0.0s)")

        fig.add_trace(
            go.Scatter(
                x=df["lap_number"],
                y=df["cum_delta"],
                mode="lines+markers",
                name="Cumulative Delta (s)",
                line=dict(color=team_color, width=3),
                marker=dict(size=6),
                hovertemplate="Lap %{x}<br>Delta: %{y:+.2f}s<extra></extra>",
            )
        )

        # Highlight Pit Stops
        pit_df = df[df["pit_event"]]
        if not pit_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=pit_df["lap_number"],
                    y=pit_df["cum_delta"],
                    mode="markers+text",
                    name="Pit Stop",
                    text=pit_df["compound"],
                    textposition="top center",
                    marker=dict(symbol="diamond", size=12, color="#FFD12E", line=dict(width=1.5, color="#0B0E14")),
                )
            )

        # Highlight Safety Car & Rain zones
        for _, row in df[df["safety_car"]].iterrows():
            fig.add_vrect(
                x0=row["lap_number"] - 0.5,
                x1=row["lap_number"] + 0.5,
                fillcolor="rgba(255, 209, 46, 0.12)",
                line_width=0,
            )
        for _, row in df[df["rain_active"]].iterrows():
            fig.add_vrect(
                x0=row["lap_number"] - 0.5,
                x1=row["lap_number"] + 0.5,
                fillcolor="rgba(0, 144, 255, 0.10)",
                line_width=0,
            )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B0E14",
            plot_bgcolor="#111621",
            xaxis_title="Lap Number",
            yaxis_title="Cumulative Delta vs OpenF1 (s)  [Negative = Faster]",
            height=420,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        if current_lap_num >= total_laps:
            if delta_val < 0:
                st.success(
                    f"🏆 Strategy Win! Beat OpenF1 historical race time by {abs(delta_val):.2f}s "
                    f"(Flagsmith `track_strategy_win` {'sent' if flagsmith_engine.is_live else 'ready'})."
                )
            else:
                st.warning(f"⏱️ Finished {delta_val:+.2f}s behind real OpenF1 historical time.")
    else:
        st.info("Press **Step +1 Lap**, **+5 Laps**, or **Finish Race** to start the live simulation.")

with radio_col:
    st.subheader("🔧 Override & Box Now (Pit-Wall Control)")
    box_cols = st.columns(5)
    for idx, comp_name in enumerate(["SOFT", "MEDIUM", "HARD", "INTER", "WET"]):
        with box_cols[idx]:
            if st.button(
                comp_name,
                key=f"box_{comp_name}",
                use_container_width=True,
                disabled=current_lap_num >= total_laps,
                help=f"Box immediately for {comp_name} ({current_flags.pit_loss_seconds}s pit loss)",
            ):
                advance_laps(1, engine_mode, pit_on_first=True, pit_compound=comp_name)
                st.rerun()

    st.caption(f"Current Pit Transit Loss: **{current_flags.pit_loss_seconds:.2f}s** ({current_flags.pit_crew_aggression_mode})")
    st.divider()

    st.subheader("📻 Live Team Radio (Gemini 2.5 Flash)")
    if st.session_state.radio_feed:
        for item in st.session_state.radio_feed[:8]:
            is_box = item["call"] == "BOX BOX"
            card_cls = "radio-card radio-card-box" if is_box else "radio-card"
            pit_tag = " • [PITTED]" if item["pitted"] else ""
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="radio-meta">LAP {item['lap']} | <b>{item['call']}</b> → {item['recommended_compound']} | {item['source'].upper()}{pit_tag}</div>
                    <div class="radio-msg">"{item['rationale']}"</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.caption("No radio calls yet. Advance at least 1 lap to hear from your AI Race Engineer.")


# ---------------------------------------------------------------------------
# Monte Carlo 30-Race A/B Experiment Results
# ---------------------------------------------------------------------------
if st.session_state.mc_results is not None:
    st.divider()
    st.subheader("🧪 Monte Carlo 30-Race A/B Experiment: Flagsmith Strategy Comparison")
    mc_df: pd.DataFrame = st.session_state.mc_results
    logged_count = int(mc_df["event_logged"].sum()) if "event_logged" in mc_df.columns else 0
    if logged_count > 0:
        st.caption(f"Logged `{logged_count}` `strategy_win` conversion events to Flagsmith Analytics.")

    summary = (
        mc_df.groupby("variant")
        .agg(
            races=("race_id", "count"),
            win_rate=("beat_openf1", lambda s: f"{s.mean() * 100:.1f}%"),
            mean_delta_s=("final_delta_s", "mean"),
            best_delta_s=("final_delta_s", "min"),
            worst_delta_s=("final_delta_s", "max"),
        )
        .reset_index()
    )
    summary["mean_delta_s"] = summary["mean_delta_s"].round(2)
    summary["best_delta_s"] = summary["best_delta_s"].round(2)
    summary["worst_delta_s"] = summary["worst_delta_s"].round(2)

    mc_c1, mc_c2 = st.columns([1.0, 1.4])
    with mc_c1:
        st.dataframe(summary, use_container_width=True, hide_index=True)

    with mc_c2:
        mc_fig = go.Figure()
        for variant_name, color in [
            ("aggressive_undercut", "#FF2E2E"),
            ("tire_whisperer_overcut", "#39B54A"),
        ]:
            sub = mc_df[mc_df["variant"] == variant_name]
            mc_fig.add_trace(
                go.Box(
                    y=sub["final_delta_s"],
                    name=variant_name,
                    boxpoints="all",
                    jitter=0.35,
                    marker_color=color,
                )
            )
        mc_fig.add_hline(y=0, line_dash="dash", line_color="#8B949E")
        mc_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B0E14",
            plot_bgcolor="#111621",
            yaxis_title="Final Race Delta vs OpenF1 (s)",
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(mc_fig, use_container_width=True)
