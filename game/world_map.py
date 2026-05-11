"""
game/world_map.py — Draw-based world renderer.

Ground zones and buildings drawn with pygame.draw (no atlas tile slicing).
Atlas sheets are kept loaded for future object stamp placement.

World: 40 cols × 30 rows of 32×32 tiles = 1280×960 pixels.
"""
import pygame

TILE_SIZE = 32
W, H = 40, 30   # world dimensions in tiles

COLORS = {
    'grass':        ( 52,  88,  44),
    'grass_dark':   ( 40,  72,  34),
    'road':         ( 90,  85,  75),
    'pavement':     (140, 130, 110),
    'building':     ( 70,  58,  48),
    'building_wall':( 95,  80,  65),
    'roof':         (110,  60,  40),
    'park':         ( 38, 110,  38),
    'water':        ( 40,  90, 140),
    'college':      ( 75,  75,  95),
    'college_roof': ( 55,  55,  75),
}

LOCATION_PIXELS = {
    'the_lin_house/bedroom':       ( 3 * TILE_SIZE,  4 * TILE_SIZE),
    'the_lin_house/kitchen':       ( 3 * TILE_SIZE,  7 * TILE_SIZE),
    'the_lin_house/dining_room':   ( 6 * TILE_SIZE,  7 * TILE_SIZE),
    'the_lin_house/bathroom':      ( 7 * TILE_SIZE,  4 * TILE_SIZE),
    'the_lin_house/hallway':       ( 4 * TILE_SIZE,  9 * TILE_SIZE),
    'the_lin_house/front_door':    ( 4 * TILE_SIZE, 10 * TILE_SIZE),
    'the_lin_house/living_room':   ( 6 * TILE_SIZE,  4 * TILE_SIZE),
    'willow_pharmacy/shop_floor':  (22 * TILE_SIZE,  4 * TILE_SIZE),
    'willow_pharmacy/front_door':  (25 * TILE_SIZE, 10 * TILE_SIZE),
    'willow_pharmacy/back_office': (22 * TILE_SIZE,  8 * TILE_SIZE),
    'tom_house/bedroom':           (33 * TILE_SIZE,  4 * TILE_SIZE),
    'tom_house/kitchen':           (33 * TILE_SIZE,  7 * TILE_SIZE),
    'tom_house/living_room':       (36 * TILE_SIZE,  4 * TILE_SIZE),
    'tom_house/front_door':        (34 * TILE_SIZE, 10 * TILE_SIZE),
    'usp_college/classroom':       ( 3 * TILE_SIZE, 21 * TILE_SIZE),
    'usp_college/office':          ( 8 * TILE_SIZE, 21 * TILE_SIZE),
    'usp_college/staff_room':      ( 3 * TILE_SIZE, 25 * TILE_SIZE),
    'usp_college/front_door':      (10 * TILE_SIZE, 27 * TILE_SIZE),
    'town_park/main_area':         (13 * TILE_SIZE, 17 * TILE_SIZE),
    'town_park/bench':             (10 * TILE_SIZE, 16 * TILE_SIZE),
}


class WorldMap:
    def __init__(self, sheets: dict):
        self.sheets = sheets   # kept for future sprite stamps
        self._font_label = None
        self._font_room  = None

    # ── Font helpers ──────────────────────────────────────────────────────

    def _label_font(self) -> pygame.font.Font:
        if self._font_label is None:
            self._font_label = pygame.font.SysFont('monospace', 9)
        return self._font_label

    def _room_font(self) -> pygame.font.Font:
        if self._font_room is None:
            self._font_room = pygame.font.SysFont('monospace', 8)
        return self._font_room

    # ── Building helper ───────────────────────────────────────────────────

    def _draw_building(self, screen, cx, cy, cw, ch,
                       cam_x, cam_y, label=None, style='house'):
        T = TILE_SIZE
        sx, sy = cx * T - cam_x, cy * T - cam_y
        w,  h  = cw * T,         ch * T

        wall_col  = COLORS['college_roof'] if style == 'college' else COLORS['roof']
        floor_col = COLORS['college']      if style == 'college' else COLORS['building']

        pygame.draw.rect(screen, wall_col,  (sx,   sy,   w,    h))
        pygame.draw.rect(screen, floor_col, (sx+6, sy+6, w-12, h-12))
        pygame.draw.rect(screen, (30, 20, 15), (sx, sy, w, h), 3)

        # Door centred on south wall
        dx = sx + w // 2 - 8
        dy = sy + h - 10
        pygame.draw.rect(screen, (160, 100,  40), (dx, dy, 16, 10))
        pygame.draw.rect(screen, ( 80,  50,  20), (dx, dy, 16, 10), 1)

        # Two windows
        for wx in [sx + 8, sx + w - 24]:
            pygame.draw.rect(screen, (180, 220, 240), (wx, sy + 8, 16, 12))
            pygame.draw.rect(screen, ( 60,  60,  80), (wx, sy + 8, 16, 12), 1)

        if label:
            surf = self._label_font().render(label, True, (220, 220, 180))
            screen.blit(surf, (sx + w // 2 - surf.get_width() // 2, sy - 14))

    def _room_label(self, screen, col, row, text, cam_x, cam_y):
        T  = TILE_SIZE
        sx = col * T - cam_x + 2
        sy = row * T - cam_y + 10
        surf = self._room_font().render(text, True, (180, 160, 130))
        screen.blit(surf, (sx, sy))

    # ── Tree helper ───────────────────────────────────────────────────────

    def _draw_tree(self, screen, col, row, cam_x, cam_y):
        T  = TILE_SIZE
        sx = col * T - cam_x
        sy = row * T - cam_y
        pygame.draw.circle(screen, ( 30, 100,  30), (sx + 16, sy + 12), 14)
        pygame.draw.circle(screen, ( 20,  80,  20), (sx + 16, sy + 10), 10)
        pygame.draw.rect  (screen, ( 80,  50,  20), (sx + 13, sy + 22,  6, 10))

    # ── Main draw ─────────────────────────────────────────────────────────

    def draw(self, screen: pygame.Surface, cam_x: int, cam_y: int) -> None:
        T  = TILE_SIZE
        sw, sh = screen.get_size()

        # ── Checkerboard grass ground ─────────────────────────────────
        for row in range(H):
            for col in range(W):
                sx = col * T - cam_x
                sy = row * T - cam_y
                if sx > sw or sy > sh or sx < -T or sy < -T:
                    continue
                c = COLORS['grass'] if (col + row) % 2 == 0 else COLORS['grass_dark']
                pygame.draw.rect(screen, c, (sx, sy, T, T))

        # ── Horizontal road — rows 13-14 ─────────────────────────────
        for row in [13, 14]:
            for col in range(W):
                sx = col * T - cam_x
                sy = row * T - cam_y
                pygame.draw.rect(screen, COLORS['road'], (sx, sy, T, T))

        # ── Vertical road — cols 18-19 ───────────────────────────────
        for col in [18, 19]:
            for row in range(H):
                sx = col * T - cam_x
                sy = row * T - cam_y
                pygame.draw.rect(screen, COLORS['road'], (sx, sy, T, T))

        # ── Road centre dashes ────────────────────────────────────────
        for col in range(0, W, 4):
            sx = col * T + 8 - cam_x
            sy = 13 * T + 10 - cam_y
            pygame.draw.rect(screen, (200, 190, 120), (sx, sy, 24, 4))
        for row in range(0, H, 4):
            sx = 18 * T + 10 - cam_x
            sy = row * T +  8 - cam_y
            pygame.draw.rect(screen, (200, 190, 120), (sx, sy, 4, 24))

        # ── Park zone — cols 8-17, rows 15-19 ────────────────────────
        for row in range(15, 20):
            for col in range(8, 18):
                sx = col * T - cam_x
                sy = row * T - cam_y
                pygame.draw.rect(screen, COLORS['park'], (sx, sy, T, T))
        # Park cross-paths
        for col in range(8, 18):
            sx = col * T - cam_x
            sy = 17 * T - cam_y
            pygame.draw.rect(screen, COLORS['pavement'], (sx, sy, T, T))
        for row in range(15, 20):
            sx = 13 * T - cam_x
            sy = row * T - cam_y
            pygame.draw.rect(screen, COLORS['pavement'], (sx, sy, T, T))
        # Park bench
        pygame.draw.rect(screen, (100, 70, 40),
                         (10 * T - cam_x, 16 * T - cam_y, 32, 12))
        # Park label
        psurf = self._room_font().render('TOWN PARK', True, (20, 80, 20))
        screen.blit(psurf, (8 * T - cam_x + 10, 15 * T - cam_y + 4))

        # ── Buildings ─────────────────────────────────────────────────
        # Lin house
        self._draw_building(screen, 2, 2, 7, 9, cam_x, cam_y, 'Lin House')
        self._room_label(screen,  3,  4, 'bedroom',  cam_x, cam_y)
        self._room_label(screen,  3,  7, 'kitchen',  cam_x, cam_y)
        self._room_label(screen,  6,  7, 'dining',   cam_x, cam_y)

        # Willow Pharmacy
        self._draw_building(screen, 21, 2, 9, 9, cam_x, cam_y, 'Willow Pharmacy')
        self._room_label(screen, 22,  4, 'shop floor',  cam_x, cam_y)
        self._room_label(screen, 22,  8, 'back office', cam_x, cam_y)
        self._room_label(screen, 25, 10, 'front door',  cam_x, cam_y)

        # Tom's house
        self._draw_building(screen, 32, 2, 7, 8, cam_x, cam_y, "Tom's House")
        self._room_label(screen, 33,  4, 'bedroom', cam_x, cam_y)
        self._room_label(screen, 33,  7, 'kitchen', cam_x, cam_y)

        # USP College
        self._draw_building(screen, 2, 19, 15, 9, cam_x, cam_y,
                            'USP College', style='college')
        self._room_label(screen,  3, 21, 'classroom', cam_x, cam_y)
        self._room_label(screen,  8, 21, 'office',    cam_x, cam_y)
        self._room_label(screen,  3, 25, 'staff room',cam_x, cam_y)

        # ── Trees ─────────────────────────────────────────────────────
        for tc, tr in [
            (10, 2), (11, 2), (10, 11), (11, 11),
            (20, 15), (21, 20), (30, 15),
            (38, 14), (38, 16), (1, 14), (1, 16),
            (9, 15), (9, 19), (17, 15), (17, 19),
        ]:
            self._draw_tree(screen, tc, tr, cam_x, cam_y)

    # ── Coordinate helpers ────────────────────────────────────────────────

    def location_to_world(self, area: str, subarea: str) -> tuple:
        key = f'{area}/{subarea}'
        return LOCATION_PIXELS.get(key, (20 * TILE_SIZE, 15 * TILE_SIZE))

    def location_to_screen(self, area: str, subarea: str,
                            cam_x: int, cam_y: int) -> tuple:
        wx, wy = self.location_to_world(area, subarea)
        return wx - cam_x, wy - cam_y
