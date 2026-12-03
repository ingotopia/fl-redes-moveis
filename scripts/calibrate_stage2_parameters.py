"""Recompute the calibrated values of the Stage II parameter configuration and compare them with the stored ones.

Run from the project root, with the project's virtual environment active::

    python scripts/calibrate_stage2_parameters.py
    python scripts/calibrate_stage2_parameters.py --config config/stage2/eq40_offline_v1.json --write

The calibrated values are the energy scale E* of the harvest (mean energy per
TTI at which the energy-limited capacity is the configured share of the radio
capacity), the mean arrivals of every Stage I user on the exploration range,
the packet size ell and the buffer capacities. They depend only on the rest of
the configuration and on the Stage I training series. Without ``--write`` the
script reports and exits 1 when a stored value differs. ``--write`` updates
the file in place; any change of a calibrated value is a new configuration
version, so bump ``version`` and record the reason.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fl_downlink import config as stage1  # noqa: E402
from fl_downlink import stage2_scenario as sc  # noqa: E402


def recompute(params: sc.ParameterSet) -> dict:
    """Calibrated values derived from ``params`` (see the module docstring)."""

    cal = sc.calibrate_energy_scale(params)
    loads = sc.station_loads(params)
    ell = sc.packet_size_bits(params, loads)
    stations = {s: sum(loads[(s, u)] for u in (1, 2, 3)) for s in stage1.STATION_IDS}
    target = float(params.data["calibration"]["target_capacity_fraction"])
    capacity = cal["radio_capacity_bits_per_tti"]
    delay = params.value("buffer_capacity")["delay_ttis"]
    tau = float(params.value("tti_tau"))
    return {
        "e_star_j": cal["e_star_j"],
        "mean_harvest_power_w": cal["mean_harvest_power_w"],
        "peak_harvest_power_w": cal["peak_harvest_power_w"],
        "battery_capacity_j": float(params.entry("battery_capacity")["ratio_to_peak_harvest"])
        * cal["peak_harvest_power_w"] * tau,
        "radio_capacity_bits_per_tti": capacity,
        "capacity_fraction_check": cal["capacity_fraction"],
        "user_mean_arrivals": {s: {str(u): loads[(s, u)] for u in (1, 2, 3)} for s in stage1.STATION_IDS},
        "station_mean_arrivals": stations,
        "load_ratio": {s: stations[s] * ell / (target * capacity) for s in stage1.STATION_IDS},
        f"buffer_capacity_d{int(delay)}": {s: [math.ceil(delay * loads[(s, u)] - 1e-9) for u in (1, 2, 3)]
                                           for s in stage1.STATION_IDS},
        "packet_size_bits": ell,
    }


def _differs(stored, new, rel=1e-9) -> bool:
    if isinstance(new, dict):
        return not isinstance(stored, dict) or any(_differs(stored.get(k), v, rel) for k, v in new.items())
    if isinstance(new, list):
        return stored != new
    if isinstance(new, (int, float)) and isinstance(stored, (int, float)):
        return not math.isclose(float(stored), float(new), rel_tol=rel, abs_tol=0.0)
    return stored != new


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=sc.DEFAULT_CONFIG)
    parser.add_argument("--write", action="store_true", help="store the recomputed values in the file")
    args = parser.parse_args(argv)
    params = sc.load_parameters(args.config)
    values = recompute(params)
    stored = dict(params.data["calibration"], packet_size_bits=params.value("packet_size"))
    changed = [key for key, value in values.items() if _differs(stored.get(key), value)]
    print(f"Configuration {params.version} ({params.status}), digest {params.digest[:16]}...")
    for key, value in values.items():
        mark = "CHANGED" if key in changed else "ok"
        shown = value if not isinstance(value, float) else f"{value:.10g}"
        print(f"  {mark:>7}  {key}: {shown}")
    if not changed:
        print("All calibrated values match the configuration.")
        return 0
    if not args.write:
        print("Calibrated values differ from the configuration; rerun with --write and bump the version.")
        return 1
    data = json.loads(args.config.read_text(encoding="utf-8"))
    ell = values.pop("packet_size_bits")
    data["calibration"].update(values)
    data["parameters"]["packet_size"]["value"] = ell
    args.config.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Written {args.config}. Bump 'version' and record the reason for the change.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
