"""Vehicle state container."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CarState:
    """State of the player car. Angles are radians; screen y grows downward so
    a positive heading rotation is clockwise on screen."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    steer: float = 0.0  # current front steering angle (radians)
    crashed: bool = False

    def forward_speed(self) -> float:
        """Signed speed along the heading (negative when reversing)."""
        return self.vx * math.cos(self.heading) + self.vy * math.sin(self.heading)

    def lateral_speed(self) -> float:
        """Signed slip speed to the car's right."""
        return -self.vx * math.sin(self.heading) + self.vy * math.cos(self.heading)

    def speed(self) -> float:
        """Speed magnitude (always >= 0)."""
        return math.hypot(self.vx, self.vy)

    def copy(self) -> "CarState":
        return CarState(
            x=self.x,
            y=self.y,
            heading=self.heading,
            vx=self.vx,
            vy=self.vy,
            steer=self.steer,
            crashed=self.crashed,
        )
