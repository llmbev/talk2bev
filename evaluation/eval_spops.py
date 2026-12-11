"""Score spatial operators on predicted BEV objects against ground-truth BEV objects.

Each sample folder of a Talk2BEV-Base directory (see data/format.md) must hold
scene/answer_gt.json and scene/answer_pred_both.json. Objects are matched between
the two by their nuScenes annotation token.

    python eval_spops.py --data_path <talk2bev-base-folder>
"""
import argparse
import json
import os

from spatial_operators import (
    EGO_ID,
    dist_score,
    filter_front,
    filter_rear,
    find_distance,
    find_objects_within_distance,
    get_k_closest_objects,
    iou,
    object_key,
)

NEAR_M = 20  # radius used by the "objects within" questions


def by_key(objs, key):
    for obj in objs:
        if object_key(obj) == key:
            return obj
    return None


def distance_from_ego(objs, key):
    obj = by_key(objs, key)
    return None if obj is None else find_distance(objs, EGO_ID, obj["object_id"])


def distance_between(objs, key1, key2):
    o1, o2 = by_key(objs, key1), by_key(objs, key2)
    if o1 is None or o2 is None:
        return None
    return find_distance(objs, o1["object_id"], o2["object_id"])


def score_sample(gt, pd):
    """Return (distance scores, IoU scores) for one sample; needs at least 2 GT objects."""
    k0, k1 = object_key(gt[0]), object_key(gt[1])
    dist = [
        # Q1-Q2: distance of a given object from the ego vehicle
        dist_score(distance_from_ego(gt, k0), distance_from_ego(pd, k0)),
        dist_score(distance_from_ego(gt, k1), distance_from_ego(pd, k1)),
        # Q3: distance between two given objects
        dist_score(distance_between(gt, k0, k1), distance_between(pd, k0, k1)),
    ]
    # Q4: distance between the two objects closest to the ego vehicle
    cgt, _ = get_k_closest_objects(gt, EGO_ID, 2)
    cpd, _ = get_k_closest_objects(pd, EGO_ID, 2)
    d_gt = find_distance(gt, cgt[0]["object_id"], cgt[1]["object_id"])
    d_pd = find_distance(pd, cpd[0]["object_id"], cpd[1]["object_id"]) if len(cpd) == 2 else None
    dist.append(dist_score(d_gt, d_pd))

    def near(objs):
        return find_objects_within_distance(objs, EGO_ID, NEAR_M)

    def closest(objs, k):
        return get_k_closest_objects(objs, EGO_ID, k)[0]

    # the direction filters return sub-lists; ids stay valid in them because the ego is id 0
    ious = [
        iou(near(pd), near(gt)),                                    # Q5: objects within 20 m
        iou(closest(pd, 3), closest(gt, 3)),                        # Q6: 3 closest objects
        iou(near(filter_front(pd)), near(filter_front(gt))),        # Q7: objects in front within 20 m
        iou(closest(filter_rear(pd), 3), closest(filter_rear(gt), 3)),  # Q8: 3 closest objects behind
    ]
    return dist, ious


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_path", required=True, help="Talk2BEV-Base folder")
    parser.add_argument("--gt_json", default="answer_gt.json")
    parser.add_argument("--pred_json", default="answer_pred_both.json")
    args = parser.parse_args()

    dist_scores, iou_scores, skipped = [], [], []
    for sample in sorted(os.listdir(args.data_path)):
        scene = os.path.join(args.data_path, sample, "scene")
        gt_path, pd_path = os.path.join(scene, args.gt_json), os.path.join(scene, args.pred_json)
        if not (os.path.exists(gt_path) and os.path.exists(pd_path)):
            continue
        gt, pd = json.load(open(gt_path)), json.load(open(pd_path))
        if len(gt) < 2:
            skipped.append(sample)
            continue
        d, i = score_sample(gt, pd)
        dist_scores += d
        iou_scores += i

    n = len(dist_scores) // 4
    if n == 0:
        raise SystemExit(f"No samples with both {args.gt_json} and {args.pred_json} and at least 2 GT objects.")
    print(f"Samples scored: {n} (skipped {len(skipped)} with fewer than 2 GT objects)")
    print(f"IoU: {sum(iou_scores) / len(iou_scores):.2f}")
    print(f"Distance Score: {sum(dist_scores) / len(dist_scores):.2f}")


if __name__ == "__main__":
    main()
