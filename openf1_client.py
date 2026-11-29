"""
OpenF1 API Client with local JSON caching, rate-limit protection, and graceful fallback data.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

BASE_URL = "https://api.openf1.org/v1"
CACHE_DIR = Path(__file__).parent / ".openf1_cache"
REQUEST_TIMEOUT = 10
MIN_REQUEST_INTERVAL_SEC = 0.40  # <= 2.5 req/s to stay safely under 3 req/s limit


class OpenF1Client:
    """Client for OpenF1 v1 API with disk JSON caching and deterministic fallback data."""

    def __init__(self, cache_dir: Path = CACHE_DIR) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_request_ts: float = 0.0
        self._memory_cache: Dict[str, Any] = {}
        self._http = requests.Session()
        self.last_source: str = "live"  # "live", "cache", or "fallback"

    def _cache_path(self, endpoint: str, params: Dict[str, Any]) -> Path:
        canonical = json.dumps({"endpoint": endpoint, "params": params}, sort_keys=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        safe_ep = endpoint.strip("/").replace("/", "_")
        return self.cache_dir / f"{safe_ep}_{digest}.json"

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < MIN_REQUEST_INTERVAL_SEC:
            time.sleep(MIN_REQUEST_INTERVAL_SEC - elapsed)
        self._last_request_ts = time.monotonic()

    def _get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Optional[List[Dict[str, Any]]]:
        params = params or {}
        cache_key = f"{endpoint}:{json.dumps(params, sort_keys=True)}"

        if cache_key in self._memory_cache:
            self.last_source = "cache"
            return self._memory_cache[cache_key]

        cache_file = self._cache_path(endpoint, params)
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(data, list) and len(data) > 0:
                    self._memory_cache[cache_key] = data
                    self.last_source = "cache"
                    return data
            except (json.JSONDecodeError, OSError):
                pass

        url = f"{BASE_URL}/{endpoint.lstrip('/')}"
        for attempt in range(2):
            try:
                self._respect_rate_limit()
                resp = self._http.get(url, params=params, timeout=REQUEST_TIMEOUT)
                if resp.status_code == 429:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                if resp.status_code in (400, 404):
                    self._memory_cache[cache_key] = []
                    return []
                resp.raise_for_status()
                payload = resp.json()
                if isinstance(payload, list):
                    self._memory_cache[cache_key] = payload
                    if len(payload) > 0:
                        try:
                            cache_file.write_text(json.dumps(payload), encoding="utf-8")
                        except OSError:
                            pass
                    self.last_source = "live"
                    return payload
                return []
            except (requests.RequestException, ValueError):
                return None
        return None

    def get_race_sessions(self, preferred_year: int = 2026) -> List[Dict[str, Any]]:
        """Fetch completed race sessions for preferred_year (2026), falling back to 2025, then local fallback."""
        now_iso = datetime.now(timezone.utc).isoformat()
        for year in (preferred_year, 2025):
            data = self._get("sessions", {"session_type": "Race", "year": year})
            if data:
                completed = [s for s in data if str(s.get("date_start", "")) <= now_iso]
                candidates = completed if completed else data
                return sorted(candidates, key=lambda s: s.get("date_start", ""), reverse=True)

        self.last_source = "fallback"
        return _FALLBACK_SESSIONS

    def get_drivers(self, session_key: int) -> List[Dict[str, Any]]:
        """Fetch drivers for a session_key with graceful fallback."""
        data = self._get("drivers", {"session_key": session_key})
        if data:
            seen = set()
            unique_drivers = []
            for d in data:
                num = d.get("driver_number")
                if num is not None and num not in seen:
                    seen.add(num)
                    unique_drivers.append(d)
            return sorted(unique_drivers, key=lambda d: int(d.get("driver_number", 99)))

        self.last_source = "fallback"
        return _FALLBACK_DRIVERS

    def get_laps(self, session_key: int, driver_number: int) -> List[Dict[str, Any]]:
        """Fetch laps for a session and driver with graceful fallback."""
        data = self._get("laps", {"session_key": session_key, "driver_number": driver_number})
        if data:
            return sorted(data, key=lambda x: int(x.get("lap_number", 0)))

        self.last_source = "fallback"
        return _generate_fallback_laps(session_key, driver_number)

    def get_stints(self, session_key: int, driver_number: int) -> List[Dict[str, Any]]:
        """Fetch tire stints for a session and driver with graceful fallback."""
        data = self._get("stints", {"session_key": session_key, "driver_number": driver_number})
        if data:
            return sorted(data, key=lambda x: int(x.get("stint_number", 0)))

        self.last_source = "fallback"
        return _generate_fallback_stints(session_key)

    def get_weather(self, session_key: int) -> List[Dict[str, Any]]:
        """Fetch weather samples for a session with graceful fallback."""
        data = self._get("weather", {"session_key": session_key})
        if data:
            return data

        self.last_source = "fallback"
        return _FALLBACK_WEATHER

    def build_race_baseline(self, session_key: int, driver_number: int) -> Dict[str, Any]:
        """
        Combine laps, stints, and weather into a clean lap-by-lap baseline dictionary
        for the simulator.
        """
        laps = self.get_laps(session_key, driver_number)
        stints = self.get_stints(session_key, driver_number)
        weather = self.get_weather(session_key)

        # Estimate average valid lap time to fill any missing lap_duration (e.g., lap 1 or outliers)
        valid_durations = [
            float(l["lap_duration"])
            for l in laps
            if l.get("lap_duration") is not None and 50.0 < float(l["lap_duration"]) < 200.0
        ]
        median_lap = sorted(valid_durations)[len(valid_durations) // 2] if valid_durations else 88.5

        # Map lap_number -> stint info
        def find_stint(lap_num: int) -> Dict[str, Any]:
            for s in stints:
                start = int(s.get("lap_start") or 1)
                end = int(s.get("lap_end") or 999)
                if start <= lap_num <= end:
                    return s
            return stints[-1] if stints else {"compound": "MEDIUM", "lap_start": 1, "tyre_age_at_start": 0}

        # Sample weather across race progress
        total_laps = max([int(l.get("lap_number", 0)) for l in laps] or [50])
        baseline_laps: List[Dict[str, Any]] = []
        cumulative_time = 0.0

        for idx, lap in enumerate(laps):
            lap_num = int(lap.get("lap_number") or (idx + 1))
            raw_dur = lap.get("lap_duration")
            if raw_dur is None or float(raw_dur) <= 40.0:
                lap_dur = median_lap + (4.5 if lap_num == 1 else 0.0)
            else:
                lap_dur = float(raw_dur)

            stint = find_stint(lap_num)
            compound = str(stint.get("compound") or "MEDIUM").upper()
            stint_start = int(stint.get("lap_start") or 1)
            tyre_age = int(stint.get("tyre_age_at_start") or 0) + max(0, lap_num - stint_start)

            w_idx = min(len(weather) - 1, int((idx / max(1, len(laps))) * len(weather))) if weather else 0
            w_sample = weather[w_idx] if weather else {}
            rainfall = int(w_sample.get("rainfall") or 0)

            cumulative_time += lap_dur
            baseline_laps.append(
                {
                    "lap_number": lap_num,
                    "lap_duration": round(lap_dur, 3),
                    "cumulative_time": round(cumulative_time, 3),
                    "compound": compound,
                    "tyre_age": tyre_age,
                    "is_pit_out_lap": bool(lap.get("is_pit_out_lap", False)),
                    "rainfall": rainfall,
                    "track_temperature": float(w_sample.get("track_temperature") or 34.0),
                    "air_temperature": float(w_sample.get("air_temperature") or 24.0),
                }
            )

        return {
            "session_key": session_key,
            "driver_number": driver_number,
            "total_laps": len(baseline_laps),
            "median_lap_time": round(median_lap, 3),
            "total_race_time": round(cumulative_time, 3),
            "laps": baseline_laps,
        }


# ---------------------------------------------------------------------------
# Graceful Fallback Data (used when OpenF1 API rate-limits or is unreachable)
# ---------------------------------------------------------------------------

_FALLBACK_SESSIONS: List[Dict[str, Any]] = [
    {
        "session_key": 99001,
        "session_name": "Race",
        "session_type": "Race",
        "year": 2025,
        "country_name": "Great Britain",
        "circuit_short_name": "Silverstone",
        "location": "Silverstone",
        "date_start": "2025-07-06T14:00:00+00:00",
    },
    {
        "session_key": 99002,
        "session_name": "Race",
        "session_type": "Race",
        "year": 2025,
        "country_name": "Monaco",
        "circuit_short_name": "Monte Carlo",
        "location": "Monaco",
        "date_start": "2025-05-25T13:00:00+00:00",
    },
    {
        "session_key": 99003,
        "session_name": "Race",
        "session_type": "Race",
        "year": 2025,
        "country_name": "Italy",
        "circuit_short_name": "Monza",
        "location": "Monza",
        "date_start": "2025-09-07T13:00:00+00:00",
    },
]

_FALLBACK_DRIVERS: List[Dict[str, Any]] = [
    {
        "driver_number": 1,
        "full_name": "Max VERSTAPPEN",
        "name_acronym": "VER",
        "team_name": "Red Bull Racing",
        "team_colour": "3671C6",
    },
    {
        "driver_number": 4,
        "full_name": "Lando NORRIS",
        "name_acronym": "NOR",
        "team_name": "McLaren",
        "team_colour": "FF8000",
    },
    {
        "driver_number": 16,
        "full_name": "Charles LECLERC",
        "name_acronym": "LEC",
        "team_name": "Ferrari",
        "team_colour": "E80020",
    },
    {
        "driver_number": 44,
        "full_name": "Lewis HAMILTON",
        "name_acronym": "HAM",
        "team_name": "Ferrari",
        "team_colour": "E80020",
    },
    {
        "driver_number": 63,
        "full_name": "George RUSSELL",
        "name_acronym": "RUS",
        "team_name": "Mercedes",
        "team_colour": "27F4D2",
    },
]

_FALLBACK_WEATHER: List[Dict[str, Any]] = [
    {"air_temperature": 21.5, "track_temperature": 31.2, "rainfall": 0},
    {"air_temperature": 21.2, "track_temperature": 30.8, "rainfall": 0},
    {"air_temperature": 20.6, "track_temperature": 29.4, "rainfall": 0},
    {"air_temperature": 19.8, "track_temperature": 27.1, "rainfall": 0},
]


def _generate_fallback_stints(session_key: int) -> List[Dict[str, Any]]:
    if session_key == 99002:  # Monaco
        return [
            {"stint_number": 1, "lap_start": 1, "lap_end": 28, "compound": "MEDIUM", "tyre_age_at_start": 0},
            {"stint_number": 2, "lap_start": 29, "lap_end": 58, "compound": "HARD", "tyre_age_at_start": 0},
        ]
    return [
        {"stint_number": 1, "lap_start": 1, "lap_end": 18, "compound": "MEDIUM", "tyre_age_at_start": 0},
        {"stint_number": 2, "lap_start": 19, "lap_end": 37, "compound": "HARD", "tyre_age_at_start": 0},
        {"stint_number": 3, "lap_start": 38, "lap_end": 52, "compound": "SOFT", "tyre_age_at_start": 0},
    ]


def _generate_fallback_laps(session_key: int, driver_number: int) -> List[Dict[str, Any]]:
    import math

    base_pace = {99001: 89.2, 99002: 75.8, 99003: 82.4}.get(session_key, 88.5)
    driver_offset = ((driver_number % 7) - 3) * 0.08
    total_laps = 58 if session_key == 99002 else 52
    stints = _generate_fallback_stints(session_key)

    laps: List[Dict[str, Any]] = []
    for lap in range(1, total_laps + 1):
        is_pit_in = lap in {s["lap_end"] for s in stints[:-1]}
        is_pit_out = lap in {s["lap_start"] for s in stints[1:]}
        fuel_effect = (total_laps - lap) * 0.035
        deg = (lap % 18) * 0.06
        oscillation = 0.25 * math.sin(lap * 0.65 + driver_number)
        dur = base_pace + driver_offset + fuel_effect + deg + oscillation
        if lap == 1:
            dur += 4.8
        if is_pit_in:
            dur += 3.8
        if is_pit_out:
            dur += 18.2
        laps.append(
            {
                "lap_number": lap,
                "driver_number": driver_number,
                "lap_duration": round(dur, 3),
                "is_pit_out_lap": is_pit_out,
            }
        )
    return laps
