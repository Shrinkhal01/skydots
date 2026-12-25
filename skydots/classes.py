"""The six classes that exist both in VisDrone and in COCO."""

CLASS_NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]

# VisDrone category number -> our label
FROM_VISDRONE = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2, 10: 3, 9: 4, 6: 5}

# VisDrone categories without a partner in COCO: ignored regions, tricycle, awning-tricycle, others
IGNORED_IN_VISDRONE = {0, 7, 8, 11}

# COCO class number (0 to 79) -> our label
FROM_COCO = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}
