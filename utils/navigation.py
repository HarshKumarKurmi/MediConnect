"""External map navigation links for selected hospitals.

This module only builds a user-initiated Google Maps directions URL.  It does
not call a routing service, calculate road distance, or persist coordinates.
"""

import math
from urllib.parse import urlencode


MAPS_DIRECTIONS_BASE_URL = "https://www.google.com/maps/dir/"


def _coordinate(value, name, minimum, maximum):
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.")

    if not math.isfinite(numeric_value) or not minimum <= numeric_value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")

    return numeric_value


def build_directions_url(
    destination_latitude,
    destination_longitude,
    origin_latitude=None,
    origin_longitude=None,
):
    """Build a Google Maps directions URL for a hospital destination.

    A destination is required.  An origin is included only when both patient
    coordinates are provided; otherwise the resulting URL is destination-only
    and lets the map service ask the user for an origin.  Coordinates are
    validated and URL-encoded before being placed in the query string.
    """
    destination_latitude = _coordinate(
        destination_latitude, "Destination latitude", -90, 90
    )
    destination_longitude = _coordinate(
        destination_longitude, "Destination longitude", -180, 180
    )

    origin_provided = origin_latitude is not None or origin_longitude is not None
    if origin_provided and (origin_latitude is None or origin_longitude is None):
        raise ValueError("Both origin latitude and longitude are required.")

    params = {
        "api": "1",
        "destination": f"{destination_latitude},{destination_longitude}",
    }
    if origin_provided:
        origin_latitude = _coordinate(
            origin_latitude, "Origin latitude", -90, 90
        )
        origin_longitude = _coordinate(
            origin_longitude, "Origin longitude", -180, 180
        )
        params["origin"] = f"{origin_latitude},{origin_longitude}"

    return f"{MAPS_DIRECTIONS_BASE_URL}?{urlencode(params)}"
