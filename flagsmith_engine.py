"""
Flagsmith Feature Flag & Experimentation Engine for Box Box Flags.
Wraps Flagsmith(environment_key=os.getenv("FLAGSMITH_ENV_KEY")) to evaluate
live race-control flags per simulated lap and track strategy wins.
Supports both a single shared FLAGSMITH_ENV_KEY and per-flag environment keys.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from flagsmith import Flagsmith

PER_FLAG_ENV_VARS = {
    "fia_safety_car_override": "FLAGSMITH_SAFETY_CAR_KEY",
    "weather_chaos_override": "FLAGSMITH_WEATHER_KEY",
    "ai_pit_wall_strategy": "FLAGSMITH_STRATEGY_KEY",
    "pit_crew_aggression_mode": "FLAGSMITH_PIT_CREW_KEY",
}


@dataclass
class RaceControlFlags:
    fia_safety_car_override: bool = False
    weather_chaos_override: bool = False
    weather_chaos_payload: Dict[str, Any] = field(default_factory=dict)
    ai_pit_wall_strategy: str = "aggressive_undercut"
    pit_crew_aggression_mode: str = "SAFE_STOP_2_9S"
    source: str = "default"  # "flagsmith" or "default"

    @property
    def pit_loss_seconds(self) -> float:
        base_transit = 11.5 if self.fia_safety_car_override else 22.0
        crew_delta = -0.8 if self.pit_crew_aggression_mode == "HIGH_RISK_2_1S" else 0.0
        return round(base_transit + crew_delta, 2)

    @property
    def rain_intensity(self) -> str:
        if not self.weather_chaos_override:
            return "DRY"
        return str(
            self.weather_chaos_payload.get("condition")
            or self.weather_chaos_payload.get("intensity")
            or "HEAVY_RAIN"
        )

    @property
    def override_track_temp(self) -> Optional[float]:
        if not self.weather_chaos_override:
            return None
        val = self.weather_chaos_payload.get("track_temp")
        try:
            return float(val) if val is not None else None
        except (TypeError, ValueError):
            return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fia_safety_car_override": self.fia_safety_car_override,
            "weather_chaos_override": self.weather_chaos_override,
            "weather_chaos_intensity": self.rain_intensity,
            "weather_chaos_track_temp": self.override_track_temp,
            "weather_chaos_payload": self.weather_chaos_payload,
            "ai_pit_wall_strategy": self.ai_pit_wall_strategy,
            "pit_crew_aggression_mode": self.pit_crew_aggression_mode,
            "pit_loss_seconds": self.pit_loss_seconds,
            "source": self.source,
        }


class FlagsmithEngine:
    """Wrapper around Flagsmith Python SDK with graceful offline/unconfigured fallback."""

    def __init__(self, environment_key: Optional[str] = None) -> None:
        self.environment_key = (environment_key or os.getenv("FLAGSMITH_ENV_KEY", "")).strip()
        self.last_error: Optional[str] = None
        self._client: Optional[Flagsmith] = self._make_client(self.environment_key)
        self._flag_clients: Dict[str, Flagsmith] = {}

        for flag_name, env_var in PER_FLAG_ENV_VARS.items():
            key = os.getenv(env_var, "").strip()
            client = self._make_client(key)
            if client is not None:
                self._flag_clients[flag_name] = client

        if not self.is_live:
            self.last_error = (
                "FLAGSMITH_ENV_KEY is missing or placeholder. Set a valid Flagsmith Server-side "
                "Environment Key (ser.*) in .env or environment variables."
            )

    @staticmethod
    def _make_client(key: str) -> Optional[Flagsmith]:
        if not key or key == "your_flagsmith_environment_key_here":
            return None
        try:
            return Flagsmith(environment_key=key)
        except Exception:
            return None

    @property
    def is_live(self) -> bool:
        return self._client is not None or len(self._flag_clients) > 0

    def _get_flags_for_feature(
        self,
        feature_name: str,
        session_id: str,
        eval_cache: Dict[int, Any],
    ) -> Any:
        client = self._flag_clients.get(feature_name) or self._client
        if client is None:
            return None
        client_id = id(client)
        if client_id not in eval_cache:
            eval_cache[client_id] = client.get_identity_flags(identifier=str(session_id))
        return eval_cache[client_id]

    def get_lap_flags(
        self,
        session_id: str,
        local_overrides: Optional[Dict[str, Any]] = None,
    ) -> RaceControlFlags:
        """
        Call flagsmith.get_identity_flags(identifier=session_id) on every simulated lap
        to read race control, weather chaos, A/B pit-wall strategy, and pit crew mode.
        """
        overrides = local_overrides or {}
        if not self.is_live:
            return self._apply_local_overrides(RaceControlFlags(source="default"), overrides)

        eval_cache: Dict[int, Any] = {}
        result = RaceControlFlags(source="flagsmith")
        any_live = False
        errors: list[str] = []

        try:
            sc_flags = self._get_flags_for_feature("fia_safety_car_override", session_id, eval_cache)
            if sc_flags is not None:
                result.fia_safety_car_override = bool(sc_flags.is_feature_enabled("fia_safety_car_override"))
                any_live = True
        except Exception as exc:
            errors.append(f"fia_safety_car_override: {exc}")

        try:
            wx_flags = self._get_flags_for_feature("weather_chaos_override", session_id, eval_cache)
            if wx_flags is not None:
                result.weather_chaos_override = bool(wx_flags.is_feature_enabled("weather_chaos_override"))
                raw_weather_val = wx_flags.get_feature_value("weather_chaos_override")
                result.weather_chaos_payload = self._parse_json_value(raw_weather_val)
                any_live = True
        except Exception as exc:
            errors.append(f"weather_chaos_override: {exc}")

        try:
            strat_flags = self._get_flags_for_feature("ai_pit_wall_strategy", session_id, eval_cache)
            if strat_flags is not None:
                strategy_val = strat_flags.get_feature_value("ai_pit_wall_strategy")
                if strategy_val in {"aggressive_undercut", "tire_whisperer_overcut"}:
                    result.ai_pit_wall_strategy = str(strategy_val)
                any_live = True
        except Exception as exc:
            errors.append(f"ai_pit_wall_strategy: {exc}")

        try:
            crew_flags = self._get_flags_for_feature("pit_crew_aggression_mode", session_id, eval_cache)
            if crew_flags is not None:
                crew_val = crew_flags.get_feature_value("pit_crew_aggression_mode")
                if crew_val in {"HIGH_RISK_2_1S", "SAFE_STOP_2_9S"}:
                    result.pit_crew_aggression_mode = str(crew_val)
                any_live = True
        except Exception as exc:
            errors.append(f"pit_crew_aggression_mode: {exc}")

        if not any_live:
            result.source = "default"
        self.last_error = "; ".join(errors) if errors else None

        return self._apply_local_overrides(result, overrides)

    def track_strategy_win(
        self,
        session_id: str,
        time_saved_seconds: float = 0.0,
        strategy_variant: str = "aggressive_undercut",
    ) -> bool:
        """
        Report a strategy win to Flagsmith via flagsmith.track_event(...) when the
        simulated race beats the driver's real OpenF1 historical total race time.
        """
        client = self._client or self._flag_clients.get("ai_pit_wall_strategy")
        if client is None:
            return False

        try:
            track_fn = getattr(client, "track_event", None)
            if callable(track_fn):
                track_fn(
                    event_name="strategy_win",
                    user_id=str(session_id),
                    metadata={
                        "time_saved_seconds": round(time_saved_seconds, 3),
                        "ai_pit_wall_strategy": strategy_variant,
                    },
                )
                return True
        except TypeError:
            try:
                client.track_event("strategy_win", str(session_id))
                return True
            except Exception:
                return False
        except Exception:
            return False
        return False

    @staticmethod
    def _parse_json_value(raw_val: Any) -> Dict[str, Any]:
        if isinstance(raw_val, dict):
            return raw_val
        if isinstance(raw_val, str) and raw_val.strip():
            try:
                parsed = json.loads(raw_val)
                if isinstance(parsed, dict):
                    return parsed
                return {"value": parsed}
            except json.JSONDecodeError:
                return {"intensity": raw_val.strip()}
        return {}

    @staticmethod
    def _apply_local_overrides(
        flags: RaceControlFlags,
        overrides: Dict[str, Any],
    ) -> RaceControlFlags:
        if "fia_safety_car_override" in overrides and overrides["fia_safety_car_override"] is not None:
            flags.fia_safety_car_override = bool(overrides["fia_safety_car_override"])
        if "weather_chaos_override" in overrides and overrides["weather_chaos_override"] is not None:
            flags.weather_chaos_override = bool(overrides["weather_chaos_override"])
        if "weather_chaos_payload" in overrides and isinstance(overrides["weather_chaos_payload"], dict):
            flags.weather_chaos_payload = overrides["weather_chaos_payload"]
        if "ai_pit_wall_strategy" in overrides and overrides["ai_pit_wall_strategy"]:
            flags.ai_pit_wall_strategy = str(overrides["ai_pit_wall_strategy"])
        if "pit_crew_aggression_mode" in overrides and overrides["pit_crew_aggression_mode"]:
            flags.pit_crew_aggression_mode = str(overrides["pit_crew_aggression_mode"])
        return flags
