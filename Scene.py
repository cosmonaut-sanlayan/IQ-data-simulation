# Scene.py
import numpy as np
from Target import Target
from RADAR_config import RADARConfig


class Scene:
    """
    Collection of targets in the radar's field of view.
    Provides the interface between targets and the IQ generator.
    """

    def __init__(self, name: str = "scene"):
        self.name    = name
        self.targets = []

    # ── add targets ───────────────────────────────────────────────────────────
    def add_target(self, target: Target):
        self.targets.append(target)

    def add_targets(self, targets: list):
        for t in targets:
            self.targets.append(t)

    # ── factory methods ───────────────────────────────────────────────────────
    @classmethod
    def free_space(cls, targets: list, name: str = "free_space") -> "Scene":
        """
        Build a free space scene from a list of point targets.
        No clutter, no interference — just targets.
        """
        scene = cls(name=name)
        scene.add_targets(targets)
        return scene

    '''
    # ── validation ────────────────────────────────────────────────────────────
    def validate(self, cfg: RADARConfig):
        assert len(self.targets) > 0, "scene has no targets"
        print(f"\n[Scene: {self.name}]  {len(self.targets)} target(s)")
        for t in self.targets:
            t.validate(cfg)
    '''

    # ── summary ───────────────────────────────────────────────────────────────
    def summary(self):
        print(f"\n[Scene: {self.name}]  {len(self.targets)} target(s)")
        print(f"  {'name':<12} {'range(m)':<12} {'vel(m/s)':<12} {'RCS(m²)':<12}")
        print(f"  {'-'*48}")
        for t in self.targets:
            print(f"  {t.name:<12} {t.R:<12.1f} {t.vr:<12.1f} {t.sigma:<12.3f}")


def main():
    cfg = RADARConfig()

    scene = Scene.free_space(
        targets=[],
        name="free_space_test"
    )

    scene.summary()
    scene.validate(cfg)


if __name__ == "__main__":
    main()