"""RoboTwin 2.0 task place_mug_cardbox_tilt45_rim2robot: the 45 deg leaning mug of place_mug_cardbox_tilt45, with the
lean direction (and the handle and cradle with it) turned 90 deg about the vertical axis through the mug's bottom
centre so that the top and rim lean towards the robot (world -y) instead of away from the box (world +-x).

Deployment test scene only (no scripted expert). The turn is -90 deg for a mug right of the box and +90 deg for a mug
left of it (LEAN_YAW_DEG = -90, mirrored per side), so the lean direction is (0, -1, 0) on both sides and the handle
lies along world x, pointing away from the box. Same layout draw, cradle, settling and success check as place_mug_cardbox_tilt45.
"""

from .place_mug_cardbox_tilt45 import *


class place_mug_cardbox_tilt45_rim2robot(place_mug_cardbox_tilt45):
    LEAN_YAW_DEG = -90.0
