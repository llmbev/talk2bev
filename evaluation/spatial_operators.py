"""Spatial operators over Talk2BEV scene objects.

Coordinate frame (as written by data/generate_base.py):
- `bev_centroid` is [x, y] in meters, with the ego vehicle at (0, 0).
- The ego vehicle faces +Y; +X is to its right, -X to its left.
- Object id 0 means the ego vehicle.

These are the operators listed in SPATIAL_OPERATORS_LIST in chatgptinterface.py,
with the same names and arguments.
"""
import math

EGO_ID = 0
MAIN_COVERAGE_ANGLE = 90  # degrees covered by each of front / left / right / rear


def _position(json_list, object_id):
    """Centroid of an object, or (0, 0) for the ego vehicle. None if the id is not in the list."""
    if object_id == EGO_ID:
        return 0.0, 0.0
    for obj in json_list:
        if obj["object_id"] == object_id:
            x, y = obj["bev_centroid"]
            return float(x), float(y)
    return None


def calculate_angle(obj_x, obj_y, org_x=0.0, org_y=0.0):
    """Bearing of (obj_x, obj_y) seen from (org_x, org_y), in degrees.

    0 = straight ahead (+Y), +90 = left (-X), -90 = right (+X), +-180 = behind.
    Returns None when the two points coincide.
    """
    dx, dy = obj_x - org_x, obj_y - org_y
    if dx == 0 and dy == 0:
        return None
    return math.degrees(math.atan2(-dx, dy))


def direction_of(angle):
    half = MAIN_COVERAGE_ANGLE / 2
    if angle is None:
        return None
    if -half <= angle <= half:
        return "FRONT"
    if 90 - half <= angle <= 90 + half:
        return "LEFT"
    if -90 - half <= angle <= -90 + half:
        return "RIGHT"
    return "REAR"


def _filter_direction(json_list, object_id, direction):
    origin = _position(json_list, object_id)
    if origin is None:
        return []
    result = []
    for obj in json_list:
        if obj["object_id"] == object_id:
            continue
        x, y = obj["bev_centroid"]
        if direction_of(calculate_angle(x, y, *origin)) == direction:
            result.append(obj)
    return result


def filter_front(json_list, object_id=EGO_ID):
    return _filter_direction(json_list, object_id, "FRONT")


def filter_left(json_list, object_id=EGO_ID):
    return _filter_direction(json_list, object_id, "LEFT")


def filter_right(json_list, object_id=EGO_ID):
    return _filter_direction(json_list, object_id, "RIGHT")


def filter_rear(json_list, object_id=EGO_ID):
    return _filter_direction(json_list, object_id, "REAR")


def find_distance(json_list, object_id1, object_id2):
    """Distance in meters between two objects (id 0 = ego). None if either id is missing."""
    p1, p2 = _position(json_list, object_id1), _position(json_list, object_id2)
    if p1 is None or p2 is None:
        return None
    return math.dist(p1, p2)


def find_objects_within_distance(json_list, object_id, distance):
    result = []
    for obj in json_list:
        if obj["object_id"] == object_id:
            continue
        d = find_distance(json_list, object_id, obj["object_id"])
        if d is not None and d <= distance:
            result.append(obj)
    return result


def _sorted_by_distance(json_list, object_id, reverse):
    pairs = []
    for obj in json_list:
        if obj["object_id"] == object_id:
            continue
        d = find_distance(json_list, object_id, obj["object_id"])
        if d is not None:
            pairs.append((obj, d))
    return sorted(pairs, key=lambda pair: pair[1], reverse=reverse)


def get_k_closest_objects(json_list, object_id, k):
    """Up to k nearest objects and their distances, nearest first."""
    pairs = _sorted_by_distance(json_list, object_id, reverse=False)[:k]
    return [obj for obj, _ in pairs], [d for _, d in pairs]


def get_k_farthest_objects(json_list, object_id, k):
    """Up to k farthest objects and their distances, farthest first."""
    pairs = _sorted_by_distance(json_list, object_id, reverse=True)[:k]
    return [obj for obj, _ in pairs], [d for _, d in pairs]


def filter_objects_with_tag(json_list, object_id, tagname, distance=1000):
    return [obj for obj in find_objects_within_distance(json_list, object_id, distance) if obj.get("tag") == tagname]


def filter_color(json_list, object_id, color, distance=1000):
    return [obj for obj in find_objects_within_distance(json_list, object_id, distance) if obj.get("color") == color]


def filter_size(json_list, object_id, distance, min_size, max_size):
    return [
        obj for obj in find_objects_within_distance(json_list, object_id, distance)
        if "size" in obj and min_size <= obj["size"] <= max_size
    ]


def find_direction_of_object(json_list, object_id1, object_id2):
    """Direction of object_id2 as seen from object_id1: FRONT, LEFT, RIGHT or REAR (None if missing)."""
    p1, p2 = _position(json_list, object_id1), _position(json_list, object_id2)
    if p1 is None or p2 is None:
        return None
    return direction_of(calculate_angle(*p2, *p1))


##############################
######### Evaluation #########
##############################

# The BEV covers 100 m x 100 m, so no two objects are more than 100*sqrt(2) m apart.
MAX_DISTANCE_M = 100 * math.sqrt(2)


def object_key(obj):
    """Identity that is shared between GT and predicted scenes: the matched nuScenes annotation token.

    object_id cannot be used for this, because it is just the connected-component number in each BEV.
    """
    token = obj["token"] if "token" in obj else obj["annotation"]["token"]
    return token[0] if isinstance(token, (list, tuple)) else token


def dist_score(d1, d2):
    """1 when two distances (meters) agree, falling linearly to 0 at MAX_DISTANCE_M apart. 0 if either is missing."""
    if d1 is None or d2 is None:
        return 0.0
    return max(0.0, 1 - abs(d1 - d2) / MAX_DISTANCE_M)


def iou(query_result, ground_truth):
    """IoU of two object lists, compared by object_key. Two empty lists score 1."""
    a = {object_key(obj) for obj in query_result}
    b = {object_key(obj) for obj in ground_truth}
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
