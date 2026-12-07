"""Hand plug-in point for the upper-body layer.

The bundled G1 models have fixed rubber hands, so the default hand is `none` and arm gestures stop at
the wrist. To add articulated hands later (e.g. Dex3-1, 7 joints per hand, `rt/dex3/<side>/cmd`):

  1. add a hand model to the MJCF (joints + position/motor actuators named e.g. left_hand_*),
  2. subclass `Hand`, list its joint names and map shape names ("open", "fist", "point", ...) to angles,
  3. register it with `@register_hand("dex3")` and pass `--hand dex3`.

Gestures in gestures.yaml can already request a shape per side (`hand: {right: point}`); with `none`
the request is accepted and ignored. Controllers hold every actuated joint that the walking policy does
not drive with PD, and use `Hand.targets()` as the hold target for joints the hand names.
"""

HANDS = {}


def register_hand(name):
    def deco(cls):
        HANDS[name] = cls
        cls.name = name
        return cls
    return deco


class Hand:
    """One hand. `targets()` returns {mujoco joint name: angle in rad} for the current shape."""

    name = "base"
    shapes = {}          # shape name -> {joint suffix: angle}; joint names are f"{side}_{suffix}"

    def __init__(self, model, side):
        self.side = side
        self.shape = None

    @property
    def joint_names(self):
        suffixes = {s for pose in self.shapes.values() for s in pose}
        return sorted(f"{self.side}_{s}" for s in suffixes)

    def command(self, shape):
        """Request a named shape (None = release to the default)."""
        if shape is not None and self.shapes and shape not in self.shapes:
            raise ValueError(f"{self.name} hand has no shape '{shape}' (have: {', '.join(self.shapes)})")
        self.shape = shape

    def targets(self):
        if not self.shape:
            return {}
        return {f"{self.side}_{k}": v for k, v in self.shapes[self.shape].items()}


@register_hand("none")
class NoHand(Hand):
    """Fixed rubber hand: every shape request is accepted and has no effect."""

    def command(self, shape):
        self.shape = shape

    def targets(self):
        return {}


def make_hand(name, model, side):
    if name not in HANDS:
        raise ValueError(f"unknown hand '{name}' (registered: {', '.join(HANDS)})")
    return HANDS[name](model, side)
