"""
game/agent_sprite.py — Agent character sprite with walk animation and smooth movement.

Spritesheet layout (LPC format):
  Rows 0-3: up / left / down / right  (each 4 rows of 64px)
  Cols 0-8: 9 animation frames per direction

  Walk cycle uses frames 0,1,2,1 (4-frame loop).
  Idle uses frame 1 (mid-stride neutral pose).
"""
import math
import pygame

TILE_SIZE   = 32
FRAME_W     = 64    # LPC spritesheet frame size
FRAME_H     = 64
RENDER_SIZE = 64    # Character height in screen pixels
WALK_SPEED  = 1.5   # world pixels per game frame at 60 fps

DIRECTION_ROW = {'up': 0, 'left': 1, 'down': 2, 'right': 3}
WALK_FRAMES   = [0, 1, 2, 1]   # 4-frame loop
ANIM_SPEED    = 8               # game frames between animation steps


class AgentSprite:
    def __init__(self, name: str, sheet: pygame.Surface,
                 start_wx: int, start_wy: int, color: tuple = (0, 255, 136)):
        self.name  = name
        self.sheet = sheet
        self.color = color          # name-tag colour

        # World-pixel position (float for sub-pixel smoothness)
        self.wx = float(start_wx)
        self.wy = float(start_wy)

        self.target_wx = float(start_wx)
        self.target_wy = float(start_wy)

        self.direction  = 'down'
        self.frame_idx  = 0
        self.anim_timer = 0
        self.is_moving  = False

        # Name font — initialised lazily after pygame.init()
        self._font = None

    # ── Target ───────────────────────────────────────────────────────────

    def set_target(self, wx: int, wy: int) -> None:
        self.target_wx = float(wx)
        self.target_wy = float(wy)

    # ── Update ───────────────────────────────────────────────────────────

    def update(self) -> None:
        dx = self.target_wx - self.wx
        dy = self.target_wy - self.wy
        dist = math.hypot(dx, dy)

        if dist > WALK_SPEED:
            self.is_moving = True
            # Facing direction
            if abs(dx) >= abs(dy):
                self.direction = 'right' if dx > 0 else 'left'
            else:
                self.direction = 'down' if dy > 0 else 'up'

            self.wx += (dx / dist) * WALK_SPEED
            self.wy += (dy / dist) * WALK_SPEED

            self.anim_timer += 1
            if self.anim_timer >= ANIM_SPEED:
                self.anim_timer = 0
                self.frame_idx = (self.frame_idx + 1) % len(WALK_FRAMES)
        else:
            self.wx = self.target_wx
            self.wy = self.target_wy
            self.is_moving = False
            self.frame_idx = 1  # neutral idle frame

    # ── Frame extraction ─────────────────────────────────────────────────

    def _get_frame(self) -> pygame.Surface:
        row = DIRECTION_ROW[self.direction]
        col = WALK_FRAMES[self.frame_idx]
        rect = pygame.Rect(col * FRAME_W, row * FRAME_H, FRAME_W, FRAME_H)
        # Guard against sheets smaller than expected
        sw, sh = self.sheet.get_size()
        if rect.right > sw or rect.bottom > sh:
            # Return a coloured placeholder rect
            surf = pygame.Surface((FRAME_W, FRAME_H), pygame.SRCALPHA)
            surf.fill((*self.color, 180))
            return surf
        return self.sheet.subsurface(rect)

    # ── Draw ─────────────────────────────────────────────────────────────

    def draw(self, screen: pygame.Surface, camera_x: int, camera_y: int) -> None:
        frame  = self._get_frame()
        scaled = pygame.transform.scale(frame, (RENDER_SIZE, RENDER_SIZE))

        # Screen position: centre sprite on world tile
        sx = int(self.wx - camera_x) + TILE_SIZE // 2 - RENDER_SIZE // 2
        sy = int(self.wy - camera_y) - 8   # slightly above tile top

        screen.blit(scaled, (sx, sy))

        # Name tag
        if self._font is None:
            self._font = pygame.font.SysFont('monospace', 10, bold=True)
        first_name = self.name.split()[0]
        label = self._font.render(first_name, True, self.color)
        lw = label.get_width()
        screen.blit(label, (sx + RENDER_SIZE // 2 - lw // 2, sy - 13))
