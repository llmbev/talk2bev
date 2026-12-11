# Talk2BEV-Base Format

`Talk2BEV` consists 3 parts: `crops`, `cam_imgs`, and `scene`. The folder structure should look like this:

```bash
- Talk2BEV/
    - TOKEN_NUM
        - cam_imgs/
            - 1_cimg.npy: perspective 1
            - 2_cimg.npy: perspective 2
            - ...
        - crops/
            - 1_matched_img.npy: object 1 crop (ground-truth BEV)
            - 1_matched_img_pred.npy: object 1 crop (predicted BEV)
            - ...
        - scene/
            - answer_gt.json: ground-truth BEV objects, with <model>_* caption keys once captioned
            - answer_pred_both.json: predicted BEV objects, with <model>_* caption keys once captioned
        - CAM_FRONT.png, CAM_BACK.png, ...: the six camera images
        - bev_gt.png: ground truth bev
        - bev_pred.png: predicted bev
```
`TOKEN` is the first character of the nuScenes scene token and `NUM` is the six-digit sample index, as written by `generate_base.py`.
The folder `crops` contains the crop images of the objects. The folder `cam_imgs` contains the perspective images. The folder `scene` contains the ground truth and predicted scene objects. The files `bev_gt.png` and `bev_pred.png` are the ground truth and predicted BEV images: RGB, 200 × 200 pixels at 0.5 m per pixel, with objects in blue (0, 0, 255) and drivable area in white.

## Scene-Object

This is how a scene is encoded within an object:

```python
[
    {
        "object_id": 1, # ID of this object (connected component in this sample's BEV)
        "bev_centroid": [5, -5], # BEV centroid in meters, ego vehicle at (0, 0)
        "bev_area": 10, # BEV area of this object in square meters
        "matched_coords": [[60, 61, ...], [98, 98, ...]], # BEV pixel rows and columns of this object
        "matched_cam": "CAM_FRONT", # camera the object was matched to
        "matched_point": [[800.2], [450.7], [1.0]], # projected lidar point in that camera image
        "annotation": {...}, # nuscenes annotation for this object - containing token ID, category etc.
        "minigpt4_crop_brief": "A white sedan ...", # caption keys: <model>_crop_brief, _crop_lights1,
        "minigpt4_bg_weather": "It is daytime ...", # _crop_lights2, _crop_text, _bg_description, _bg_unusual, _bg_weather
    },
    ...
]
```
