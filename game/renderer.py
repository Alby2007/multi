"""
game/renderer.py — Main Pygame game loop.

Reads live state from simulation.state (sim_state) every frame.
Must be called from the main thread (required on Windows/macOS).
"""
import pygame
from game.assets import extract_all, load_spritesheet
from game.world_map import WorldMap, TILE_SIZE
from game.agent_sprite import AgentSprite
from game.speech_bubble import SpeechBubble
from game.hud import HUD
from simulation.state import sim_state, state_lock

SCREEN_W, SCREEN_H = 1280, 720
WORLD_W,  WORLD_H  = 40 * TILE_SIZE, 30 * TILE_SIZE   # 1280 × 960
FPS = 60
CAM_SPEED = 5

# Exact paths inside extracted/ after zip extraction
SPRITE_FILES = {
    'John Lin':   'base/LPC Base Assets/sprites/people/male_walkcycle.png',
    'Mei Lin':    'base/LPC Base Assets/sprites/people/female_walkcycle.png',
    'Tom Moreno': 'base/LPC Base Assets/sprites/people/male_pants.png',
}

AGENT_COLORS = {
    'John Lin':   (0,   200, 255),
    'Mei Lin':    (255, 180,   0),
    'Tom Moreno': (200, 100, 255),
}

# Starting locations for sprite initialisation
AGENT_STARTS = {
    'John Lin':   ('the_lin_house', 'bedroom'),
    'Mei Lin':    ('the_lin_house', 'bedroom'),
    'Tom Moreno': ('tom_house',     'bedroom'),
}


def run_game(runner) -> None:
    """Launch Pygame window and run the render loop until window is closed."""
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption('Generative Agents — Smallville')
    clock = pygame.time.Clock()

    # ── Extract assets once ───────────────────────────────────────────
    print('[GAME] Extracting assets...')
    extract_all()

    # ── Load tilesheet surfaces ───────────────────────────────────────
    print('[GAME] Loading tile sheets...')
    sheets = {
        'terrain':  load_spritesheet('atlas/terrain_atlas.png'),
        'base_out': load_spritesheet('atlas/base_out_atlas.png'),
        'build':    load_spritesheet('atlas2/build_atlas.png'),
        'obj_misc': load_spritesheet('atlas2/obj_misk_atlas.png'),
        'interior': load_spritesheet('interior/LPC_house_interior/interior.png'),
    }

    world = WorldMap(sheets)
    hud   = HUD()

    # ── Initialise agent sprites ──────────────────────────────────────
    print('[GAME] Loading agent sprites...')
    agent_sprites: dict[str, AgentSprite] = {}
    for name, sheet_path in SPRITE_FILES.items():
        try:
            sheet = load_spritesheet(sheet_path)
        except Exception as e:
            print(f'[GAME] WARNING: could not load sprite for {name}: {e}')
            # Fallback: 4×3 coloured block
            sheet = pygame.Surface((64 * 4, 64 * 3))
            sheet.fill(AGENT_COLORS.get(name, (128, 128, 128)))

        area, sub = AGENT_STARTS[name]
        wx, wy = world.location_to_world(area, sub)
        agent_sprites[name] = AgentSprite(
            name, sheet, wx, wy, color=AGENT_COLORS.get(name, (0, 255, 136)))

    # ── Camera ───────────────────────────────────────────────────────
    camera_x, camera_y = 0, 0

    # ── Conversation / reflection tracking ───────────────────────────
    speech_bubbles: list[SpeechBubble] = []
    seen_convo_count   = 0
    seen_reflect_count = 0

    print('[GAME] Window ready. WASD to pan, ESC to quit.')

    # ── Main loop ─────────────────────────────────────────────────────
    while True:
        # ── Events ───────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                pygame.quit()
                return

        # ── Camera pan ───────────────────────────────────────────────
        keys = pygame.key.get_pressed()
        if keys[pygame.K_w] or keys[pygame.K_UP]:    camera_y -= CAM_SPEED
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:  camera_y += CAM_SPEED
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:  camera_x -= CAM_SPEED
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]: camera_x += CAM_SPEED
        camera_x = max(0, min(camera_x, WORLD_W - SCREEN_W))
        camera_y = max(0, min(camera_y, WORLD_H - SCREEN_H))

        # ── Read sim state ────────────────────────────────────────────
        with state_lock:
            current_time  = sim_state.time_str
            current_tick  = sim_state.tick
            agents        = dict(sim_state.agents)
            convos        = list(sim_state.recent_conversations)
            reflections   = list(sim_state.recent_reflections)

        # ── Move sprites to sim locations ─────────────────────────────
        for name, sprite in agent_sprites.items():
            if name in agents:
                loc = agents[name].get('location', '')
                if '/' in loc:
                    area, subarea = loc.split('/', 1)
                    wx, wy = world.location_to_world(area, subarea)
                    sprite.set_target(wx, wy)
            sprite.update()

        # ── Spawn speech bubbles for new conversations ────────────────
        if len(convos) > seen_convo_count:
            new_count = len(convos) - seen_convo_count
            for convo in convos[:new_count]:
                dialogue = convo.get('dialogue', [])
                if dialogue:
                    first = dialogue[0]
                    speaker = first.get('speaker', '')
                    text    = first.get('text', '')
                    if speaker in agent_sprites and text:
                        bubble = SpeechBubble(text, agent_sprites[speaker], 300)
                        speech_bubbles.append(bubble)
                hud.add_event(
                    f"CONVO {convo.get('time','')} — "
                    f"{' & '.join(convo.get('agents', []))}")
            seen_convo_count = len(convos)

        # ── Log new reflections ───────────────────────────────────────
        if len(reflections) > seen_reflect_count:
            new_count = len(reflections) - seen_reflect_count
            for r in reflections[:new_count]:
                hud.add_event(
                    f"REFLECT {r.get('time','')} "
                    f"{r.get('agent','').split()[0]}: "
                    f"{r.get('insight','')[:38]}")
            seen_reflect_count = len(reflections)

        # ── Draw world ────────────────────────────────────────────────
        screen.fill((34, 48, 28))   # dark-green fallback
        world.draw(screen, camera_x, camera_y)

        # ── Draw agents (painter's sort by y) ─────────────────────────
        for sprite in sorted(agent_sprites.values(), key=lambda s: s.wy):
            sprite.draw(screen, camera_x, camera_y)

        # ── Draw speech bubbles ───────────────────────────────────────
        speech_bubbles = [b for b in speech_bubbles if not b.expired]
        for bubble in speech_bubbles:
            bubble.draw(screen, camera_x, camera_y)

        # ── HUD overlay ───────────────────────────────────────────────
        hud.draw(screen, current_time, current_tick, agents)

        pygame.display.flip()
        clock.tick(FPS)
