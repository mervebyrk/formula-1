"""Domain mappings for F1 constructors and circuits (2014-2026 Hybrid Era)."""

from __future__ import annotations

# Unify constructor lineages across rebrands/ownership changes so rolling team
# performance remains continuous across seasons.
CONSTRUCTOR_LINEAGE: dict[str, str] = {
    "force_india": "aston_martin",
    "racing_point": "aston_martin",
    "aston_martin": "aston_martin",
    "toro_rosso": "racing_bulls",
    "alphatauri": "racing_bulls",
    "rb": "racing_bulls",
    "racing_bulls": "racing_bulls",
    "lotus_f1": "alpine",
    "renault": "alpine",
    "alpine": "alpine",
    "sauber": "sauber_audi",
    "alfa": "sauber_audi",
    "kick_sauber": "sauber_audi",
    "audi": "sauber_audi",
    "marussia": "manor",
    "manor": "manor",
    "caterham": "caterham",
    "mercedes": "mercedes",
    "ferrari": "ferrari",
    "red_bull": "red_bull",
    "mclaren": "mclaren",
    "williams": "williams",
    "haas": "haas",
    "cadillac": "cadillac",
}

# Street / semi-street circuits (1 = street/semi-street, 0 = permanent race circuit)
STREET_CIRCUITS: set[str] = {
    "monaco",
    "baku",
    "marina_bay",
    "jeddah",
    "miami",
    "vegas",
    "albert_park",
    "villeneuve",
    "sochi",
    "madrid",
    "madring",
}

# Approximate circuit lap lengths in kilometers (2014-2026 calendar)
CIRCUIT_LENGTH_KM: dict[str, float] = {
    "albert_park": 5.278,
    "americas": 5.513,
    "bahrain": 5.412,
    "baku": 6.003,
    "catalunya": 4.657,
    "hockenheimring": 4.574,
    "hungaroring": 4.381,
    "imola": 4.909,
    "interlagos": 4.309,
    "istanbul": 5.338,
    "jeddah": 6.174,
    "losail": 5.419,
    "madrid": 5.470,
    "madring": 5.470,
    "marina_bay": 4.940,
    "miami": 5.412,
    "monaco": 3.337,
    "monza": 5.793,
    "mugello": 5.245,
    "nurburgring": 5.148,
    "portimao": 4.653,
    "red_bull_ring": 4.318,
    "ricard": 5.842,
    "rodriguez": 4.304,
    "sepang": 5.543,
    "shanghai": 5.451,
    "silverstone": 5.891,
    "sochi": 5.848,
    "spa": 7.004,
    "suzuka": 5.807,
    "vegas": 6.201,
    "villeneuve": 4.361,
    "yas_marina": 5.281,
    "zandvoort": 4.259,
}

# Mechanical / reliability DNF status keywords (used strictly with shift(1) for prior reliability)
MECHANICAL_DNF_KEYWORDS: tuple[str, ...] = (
    "engine",
    "gearbox",
    "transmission",
    "hydraulics",
    "electrical",
    "power unit",
    "turbo",
    "ers",
    "brakes",
    "suspension",
    "oil",
    "water",
    "overheating",
    "fuel",
    "exhaust",
    "drivetrain",
    "clutch",
    "radiator",
    "vibrations",
    "mechanical",
    "battery",
    "steering",
    "wheel",
    "driveshaft",
    "differential",
    "throttle",
    "pneumatics",
    "cooling",
)


def map_constructor_lineage(constructor_id: str | None) -> str:
    """Map constructor_id to its unified historical lineage."""
    if not constructor_id:
        return "unknown"
    key = str(constructor_id).strip().lower()
    return CONSTRUCTOR_LINEAGE.get(key, key)


def is_street_circuit(circuit_id: str | None) -> int:
    """Return 1 if circuit is a street/semi-street circuit, else 0."""
    if not circuit_id:
        return 0
    return 1 if str(circuit_id).strip().lower() in STREET_CIRCUITS else 0


def get_circuit_length_km(circuit_id: str | None) -> float | None:
    """Return approximate circuit lap length in km."""
    if not circuit_id:
        return None
    return CIRCUIT_LENGTH_KM.get(str(circuit_id).strip().lower())


def is_mechanical_dnf(status: str | None) -> int:
    """Return 1 if race status indicates a mechanical/reliability failure."""
    if not status:
        return 0
    s = str(status).strip().lower()
    if s == "finished" or s.startswith("+") or "lap" in s:
        return 0
    return 1 if any(k in s for k in MECHANICAL_DNF_KEYWORDS) else 0


def is_dnf(status: str | None) -> int:
    """Return 1 if driver did not finish (neither 'Finished' nor '+N Lap(s)')."""
    if not status:
        return 0
    s = str(status).strip().lower()
    if s == "finished" or s.startswith("+") or "lap" in s:
        return 0
    return 1
