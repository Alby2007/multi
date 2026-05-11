"""
game/hud.py — Top clock bar and bottom event log overlay.
"""
import pygame

SCREEN_W = 1280
SCREEN_H = 720
TOP_BAR_H = 36
LOG_LINE_H = 16
LOG_MAX = 8


class HUD:
    def __init__(self):
        self._font_large = None
        self._font_small = None
        self.events: list[str] = []

    def _ensure_fonts(self) -> None:
        if self._font_large is None:
            self._font_large = pygame.font.SysFont('monospace', 17, bold=True)
            self._font_small = pygame.font.SysFont('monospace', 11)

    # ── Event log ────────────────────────────────────────────────────────

    def add_event(self, text: str) -> None:
        self.events.insert(0, text)
        self.events = self.events[:LOG_MAX]

    # ── Draw ─────────────────────────────────────────────────────────────

    def draw(self, screen: pygame.Surface, time_str: str,
             tick: int, agents: dict) -> None:
        self._ensure_fonts()

        # ── Top bar ───────────────────────────────────────────────────
        pygame.draw.rect(screen, (12, 12, 12), (0, 0, SCREEN_W, TOP_BAR_H))
        pygame.draw.line(screen, (30, 30, 30), (0, TOP_BAR_H), (SCREEN_W, TOP_BAR_H))

        # Sim time (green)
        time_surf = self._font_large.render(
            f'  {time_str}   tick {tick}', True, (0, 255, 136))
        screen.blit(time_surf, (8, 9))

        # Agent status chips — right side
        x = 480
        agent_colors = {
            'John Lin':   (0, 200, 255),
            'Mei Lin':    (255, 180, 0),
            'Tom Moreno': (200, 100, 255),
        }
        for name, data in agents.items():
            action_text = data.get('action', '')[:24]
            chip = f"{name.split()[0]}: {action_text}"
            color = agent_colors.get(name, (160, 160, 160))
            surf = self._font_small.render(chip, True, color)
            screen.blit(surf, (x, 12))
            x += 270

        # ── Bottom event log ──────────────────────────────────────────
        if not self.events:
            return

        log_h = len(self.events) * LOG_LINE_H + 8
        log_y = SCREEN_H - log_h

        bg = pygame.Surface((480, log_h), pygame.SRCALPHA)
        bg.fill((10, 10, 10, 190))
        screen.blit(bg, (0, log_y))

        for i, event in enumerate(self.events):
            if 'CONVO' in event:
                color = (0, 140, 255)
            elif 'REFLECT' in event:
                color = (255, 100, 0)
            else:
                color = (100, 100, 100)
            surf = self._font_small.render(event[:62], True, color)
            screen.blit(surf, (8, log_y + 4 + i * LOG_LINE_H))
