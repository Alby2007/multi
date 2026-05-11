"""
game/speech_bubble.py — Fading speech bubble drawn above an agent sprite.
"""
import pygame

BUBBLE_MAX_W    = 220
BUBBLE_PADDING  = 7
DEFAULT_FRAMES  = 300   # 5 seconds at 60 fps
FADE_FRAMES     = 60    # start fading in final second


class SpeechBubble:
    def __init__(self, text: str, sprite, duration_frames: int = DEFAULT_FRAMES):
        self.text      = text[:80] + '…' if len(text) > 80 else text
        self.sprite    = sprite
        self.remaining = duration_frames
        self._font     = None

    # ── Internal helpers ─────────────────────────────────────────────────

    def _ensure_font(self) -> None:
        if self._font is None:
            self._font = pygame.font.SysFont('monospace', 11)

    def _wrap(self) -> list:
        self._ensure_font()
        words  = self.text.split()
        lines, cur = [], ''
        inner_w = BUBBLE_MAX_W - BUBBLE_PADDING * 2
        for word in words:
            test = (cur + ' ' + word).strip()
            if self._font.size(test)[0] <= inner_w:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines or ['']

    # ── Draw ─────────────────────────────────────────────────────────────

    def draw(self, screen: pygame.Surface, camera_x: int, camera_y: int) -> None:
        if self.remaining <= 0:
            return
        self._ensure_font()

        lines  = self._wrap()
        line_h = self._font.get_linesize()
        bw     = BUBBLE_MAX_W
        bh     = line_h * len(lines) + BUBBLE_PADDING * 2

        # Anchor above agent sprite
        sx = int(self.sprite.wx - camera_x) + 16 - bw // 2
        sy = int(self.sprite.wy - camera_y) - bh - 54

        # Clamp to screen edges
        sx = max(4, min(sx, 1280 - bw - 4))
        sy = max(4, sy)

        # Alpha fade in final FADE_FRAMES
        alpha = min(255, int(self.remaining * (255 / FADE_FRAMES)))

        # Bubble background + border
        bubble = pygame.Surface((bw, bh), pygame.SRCALPHA)
        pygame.draw.rect(bubble, (248, 248, 248, min(230, alpha)),
                         (0, 0, bw, bh), border_radius=6)
        pygame.draw.rect(bubble, (80, 80, 80, alpha),
                         (0, 0, bw, bh), 2, border_radius=6)
        screen.blit(bubble, (sx, sy))

        # Text lines
        for i, line in enumerate(lines):
            surf = self._font.render(line, True, (20, 20, 20))
            # Fade text too
            surf.set_alpha(alpha)
            screen.blit(surf, (sx + BUBBLE_PADDING,
                               sy + BUBBLE_PADDING + i * line_h))

        # Pointer triangle pointing down toward agent
        ax = int(self.sprite.wx - camera_x) + 16
        tip_y = int(self.sprite.wy - camera_y) - 20
        tip_y = max(sy + bh + 2, tip_y)
        pts = [(ax - 7, sy + bh), (ax + 7, sy + bh), (ax, tip_y)]
        ptr_surf = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        pygame.draw.polygon(ptr_surf, (248, 248, 248, min(230, alpha)), pts)
        screen.blit(ptr_surf, (0, 0))

        self.remaining -= 1

    @property
    def expired(self) -> bool:
        return self.remaining <= 0
