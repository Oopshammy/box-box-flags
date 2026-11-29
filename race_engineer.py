"""
AI Race Engineer powered by Google Gemini (models/gemini-2.5-flash).
Provides concise pit-wall radio calls ("BOX BOX" or "STAY OUT", recommended compound,
and a 1-sentence tactical rationale) with deterministic fallback when offline/unconfigured.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

from google import genai
from google.genai import types


MODEL_ID = "models/gemini-2.5-flash"
FALLBACK_MODEL_ID = "models/gemini-3.8-flash"


@dataclass
class RadioCall:
    call: str  # "BOX BOX" or "STAY OUT"
    recommended_compound: str  # "SOFT", "MEDIUM", "HARD", "INTER", "WET"
    rationale: str
    source: str = "gemini"  # "gemini" or "fallback"


class RaceEngineer:
    """AI Race Engineer wrapping google.genai.Client."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self._client: Optional[genai.Client] = None
        self._active_model: str = MODEL_ID
        if self.api_key and self.api_key != "your_gemini_api_key_here":
            try:
                self._client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(timeout=6000),
                )
            except Exception:
                self._client = None

    @property
    def is_live(self) -> bool:
        return self._client is not None

    def get_radio_call(
        self,
        current_lap: int,
        total_laps: int,
        compound: str,
        tire_age: int,
        gap_delta: float,
        flags: Dict[str, Any],
        driver_acronym: str = "DRV",
        circuit_name: str = "Circuit",
        use_llm: bool = True,
    ) -> RadioCall:
        """
        Generate a concise F1 race engineer radio call based on live telemetry and Flagsmith flags.
        """
        safety_car = bool(flags.get("fia_safety_car_override", False))
        rain_active = bool(flags.get("weather_chaos_override", False))
        rain_intensity = flags.get("weather_chaos_intensity", "heavy" if rain_active else "dry")
        strategy_variant = str(flags.get("ai_pit_wall_strategy", "aggressive_undercut"))
        pit_crew_mode = str(flags.get("pit_crew_aggression_mode", "SAFE_STOP_2_9S"))

        if self._client is None or not use_llm:
            return self._fallback_call(
                current_lap=current_lap,
                total_laps=total_laps,
                compound=compound,
                tire_age=tire_age,
                gap_delta=gap_delta,
                safety_car=safety_car,
                rain_active=rain_active,
                strategy_variant=strategy_variant,
            )

        prompt = (
            f"You are {driver_acronym}'s Formula 1 Race Engineer at {circuit_name}.\n"
            f"Telemetry:\n"
            f"- Lap: {current_lap}/{total_laps}\n"
            f"- Current Tire: {compound} (Age: {tire_age} laps)\n"
            f"- Cumulative Delta vs Real OpenF1 Baseline: {gap_delta:+.2f}s (negative means ahead/faster)\n"
            f"- FIA Safety Car Override: {safety_car} (Pit loss 11.5s if True, else 22.0s)\n"
            f"- Track Rain Override: {rain_active} (Intensity: {rain_intensity}; slicks lose +8.5s/lap in rain)\n"
            f"- Active Flagsmith Strategy: {strategy_variant}\n"
            f"- Pit Crew Mode: {pit_crew_mode}\n\n"
            "Respond ONLY with valid JSON containing exactly these keys:\n"
            '  "call": "BOX BOX" or "STAY OUT",\n'
            '  "recommended_compound": one of "SOFT", "MEDIUM", "HARD", "INTER", "WET",\n'
            '  "rationale": one concise F1 pit-wall sentence explaining the tactical call.'
        )

        try:
            response = None
            models_to_try = (
                (self._active_model,)
                if self._active_model == FALLBACK_MODEL_ID
                else (MODEL_ID, FALLBACK_MODEL_ID)
            )
            for model_name in models_to_try:
                try:
                    response = self._client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.25,
                            max_output_tokens=140,
                            response_mime_type="application/json",
                        ),
                    )
                    self._active_model = model_name
                    break
                except Exception as model_err:
                    if model_name == MODEL_ID and "NOT_FOUND" in str(model_err):
                        self._active_model = FALLBACK_MODEL_ID
                        continue
                    raise
            raw_text = (response.text or "").strip() if response is not None else ""
            data = json.loads(raw_text)
            call_str = str(data.get("call", "STAY OUT")).upper()
            if "BOX" in call_str:
                call_str = "BOX BOX"
            else:
                call_str = "STAY OUT"

            rec_compound = str(data.get("recommended_compound", compound)).upper()
            if rec_compound not in {"SOFT", "MEDIUM", "HARD", "INTER", "WET"}:
                rec_compound = "INTER" if rain_active else "MEDIUM"

            rationale = str(data.get("rationale", "Holding track position on current stint.")).strip()
            return RadioCall(
                call=call_str,
                recommended_compound=rec_compound,
                rationale=rationale,
                source="gemini",
            )
        except Exception:
            return self._fallback_call(
                current_lap=current_lap,
                total_laps=total_laps,
                compound=compound,
                tire_age=tire_age,
                gap_delta=gap_delta,
                safety_car=safety_car,
                rain_active=rain_active,
                strategy_variant=strategy_variant,
            )

    @staticmethod
    def _fallback_call(
        current_lap: int,
        total_laps: int,
        compound: str,
        tire_age: int,
        gap_delta: float,
        safety_car: bool,
        rain_active: bool,
        strategy_variant: str,
    ) -> RadioCall:
        laps_remaining = max(0, total_laps - current_lap)
        is_slick = compound in {"SOFT", "MEDIUM", "HARD"}
        is_wet = compound in {"INTER", "WET"}

        if rain_active and is_slick and laps_remaining >= 2:
            return RadioCall(
                call="BOX BOX",
                recommended_compound="INTER",
                rationale="Track is wet and slicks are bleeding 8.5s per lap—box immediately for Intermediates.",
                source="fallback",
            )

        if not rain_active and is_wet and laps_remaining >= 3:
            target = "SOFT" if laps_remaining <= 16 else "MEDIUM"
            return RadioCall(
                call="BOX BOX",
                recommended_compound=target,
                rationale=f"Track has dried out; switch back to {target}s to stop losing pace on wet rubber.",
                source="fallback",
            )

        if safety_car and tire_age >= 10 and laps_remaining >= 5:
            target = "HARD" if laps_remaining > 22 else ("MEDIUM" if laps_remaining > 12 else "SOFT")
            return RadioCall(
                call="BOX BOX",
                recommended_compound=target,
                rationale=f"Cheap 11.5s Safety Car pit window open—take fresh {target}s to attack after the restart.",
                source="fallback",
            )

        deg_threshold = 15 if strategy_variant == "aggressive_undercut" else 24
        if compound == "SOFT" and tire_age >= deg_threshold - 3 and laps_remaining >= 6:
            target = "HARD" if laps_remaining > 22 else "MEDIUM"
            return RadioCall(
                call="BOX BOX",
                recommended_compound=target,
                rationale=f"Softs are hitting the cliff at {tire_age} laps; execute {strategy_variant.replace('_', ' ')} onto {target}s.",
                source="fallback",
            )

        if compound in {"MEDIUM", "HARD"} and tire_age >= deg_threshold + 6 and laps_remaining >= 6:
            target = "SOFT" if laps_remaining <= 15 else "MEDIUM"
            return RadioCall(
                call="BOX BOX",
                recommended_compound=target,
                rationale=f"Tire deg is costing delta ({gap_delta:+.2f}s); pit for fresh {target}s to finish strong.",
                source="fallback",
            )

        return RadioCall(
            call="STAY OUT",
            recommended_compound=compound,
            rationale=f"Pace is holding on {tire_age}-lap {compound}s with {laps_remaining} laps left—keep pushing.",
            source="fallback",
        )
