"""Keyboard, mouse-wheel and window event handling for the driving view.

The handler translates raw Pygame events into high-level command strings for
the application loop while also mutating the shared :class:`GameSettings`
(debug overlays, camera mode / zoom) that the renderer and camera consume.
"""
from __future__ import annotations

from typing import List, Tuple

import pygame

from rl_racing.config.game_config import GameSettings

# Debug overlay hotkeys -> (settings attribute, human readable label).
TOGGLE_KEYS = {
    pygame.K_F1: ("debug_panel", "Debug panel"),
    pygame.K_F2: ("sensors", "Sensor rays"),
    pygame.K_F3: ("checkpoints", "Checkpoints"),
    pygame.K_F4: ("centerline", "Centerline"),
    pygame.K_F5: ("boundaries", "Boundaries"),
    pygame.K_F6: ("minimap", "Minimap"),
}


class InputHandler:
    """Maps keys to driving controls and view commands."""

    def __init__(self, settings: GameSettings) -> None:
        self.settings = settings

    def reset(self) -> None:
        """Called when entering a new driving session (state is stateless)."""
        return None

    # ------------------------------------------------------------------
    def controls(self) -> Tuple[float, float]:
        """Current ``(steer, throttle)`` from the held movement keys."""
        keys = pygame.key.get_pressed()
        left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
        up = keys[pygame.K_w] or keys[pygame.K_UP]
        down = keys[pygame.K_s] or keys[pygame.K_DOWN]
        steer = float(bool(right)) - float(bool(left))
        throttle = float(bool(up)) - float(bool(down))
        return steer, throttle

    # ------------------------------------------------------------------
    def process_events(self, events, camera=None) -> List[str]:
        """Process one frame of events and return commands for the app.

        Commands: ``"quit"``, ``"pause"``, ``"restart"``, ``"toggle:<attr>:on|off"``,
        ``"camera:<mode>"``.
        """
        commands: List[str] = []
        for event in events:
            etype = event.type
            if etype == pygame.QUIT:
                commands.append("quit")
            elif etype == pygame.KEYDOWN:
                key = event.key
                if key in (pygame.K_ESCAPE, pygame.K_p):
                    commands.append("pause")
                elif key == pygame.K_r:
                    commands.append("restart")
                elif key in TOGGLE_KEYS:
                    attr, _label = TOGGLE_KEYS[key]
                    value = not bool(getattr(self.settings, attr))
                    setattr(self.settings, attr, value)
                    commands.append(f"toggle:{attr}:{'on' if value else 'off'}")
                elif key == pygame.K_h:
                    value = not bool(self.settings.hints)
                    self.settings.hints = value
                    commands.append(f"toggle:hints:{'on' if value else 'off'}")
                elif key == pygame.K_TAB:
                    if camera is not None:
                        mode = camera.cycle_mode()
                        self.settings.camera_mode = mode
                        commands.append(f"camera:{mode}")
                elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    if camera is not None:
                        camera.add_user_zoom(0.06)
                        self.settings.camera_zoom = float(camera.user_zoom)
                        commands.append(f"zoom:{int(round(camera.user_zoom * 100))}")
                elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    if camera is not None:
                        camera.add_user_zoom(-0.06)
                        self.settings.camera_zoom = float(camera.user_zoom)
                        commands.append(f"zoom:{int(round(camera.user_zoom * 100))}")
            elif etype == pygame.MOUSEWHEEL:
                if camera is not None:
                    camera.add_user_zoom(0.06 * float(event.y))
                    self.settings.camera_zoom = float(camera.user_zoom)
                    commands.append(f"zoom:{int(round(camera.user_zoom * 100))}")
        return commands
