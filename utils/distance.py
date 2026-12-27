"""Small, dependency-free geographic distance helpers."""

import math


# Mean Earth radius in kilometres. This is used consistently for every call.
EARTH_RADIUS_KM = 6371.0088


def _coordinate(value, name, minimum, maximum):
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.")

    if not math.isfinite(numeric_value) or not minimum <= numeric_value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")

    return numeric_value


def calculate_distance_km(latitude1, longitude1, latitude2, longitude2):
    """Return straight-line geographic distance between two coordinates.

    This is a Haversine distance in kilometres. It is not road distance,
    driving distance, travel time, or traffic-aware distance.
    """
    latitude1 = _coordinate(latitude1, "Latitude", -90, 90)
    longitude1 = _coordinate(longitude1, "Longitude", -180, 180)
    latitude2 = _coordinate(latitude2, "Latitude", -90, 90)
    longitude2 = _coordinate(longitude2, "Longitude", -180, 180)

    latitude_delta = math.radians(latitude2 - latitude1)
    longitude_delta = math.radians(longitude2 - longitude1)
    latitude1_radians = math.radians(latitude1)
    latitude2_radians = math.radians(latitude2)

    haversine = (
        math.sin(latitude_delta / 2) ** 2
        + math.cos(latitude1_radians)
        * math.cos(latitude2_radians)
        * math.sin(longitude_delta / 2) ** 2
    )
    haversine = min(1.0, max(0.0, haversine))
    central_angle = 2 * math.asin(math.sqrt(haversine))
    return EARTH_RADIUS_KM * central_angle
