"""
game/assets.py — Zip extractor and image loader.
Extracts each zip once into assets/extracted/<folder>/ on first run.
"""
import os
import zipfile
import pygame

ASSETS_DIR = os.path.join(os.path.dirname(__file__), '..', 'assets')
EXTRACTED_DIR = os.path.join(ASSETS_DIR, 'extracted')

# zip filename -> extraction subfolder name
ZIPS = {
    'Atlas.zip':              'atlas',
    'Atlas2.zip':             'atlas2',
    'LPC_house_interior.zip': 'interior',
    'lpc_base_assets.zip':    'base',
}


def extract_all() -> None:
    """Extract all asset zips on first run (skips if already done)."""
    os.makedirs(EXTRACTED_DIR, exist_ok=True)
    for zipname, folder in ZIPS.items():
        dest = os.path.join(EXTRACTED_DIR, folder)
        if not os.path.exists(dest):
            src = os.path.join(ASSETS_DIR, zipname)
            if not os.path.exists(src):
                print(f'[ASSETS] WARNING: {zipname} not found, skipping.')
                continue
            print(f'[ASSETS] Extracting {zipname} -> extracted/{folder}/ ...')
            with zipfile.ZipFile(src) as z:
                z.extractall(dest)
    print('[ASSETS] All assets ready.')


def load_image(rel_path: str, scale=None) -> pygame.Surface:
    """Load an image from extracted/<rel_path>, with optional pixel scaling."""
    full = os.path.join(EXTRACTED_DIR, rel_path)
    img = pygame.image.load(full)
    # convert_alpha() requires a display surface — skip if none is open yet
    try:
        img = img.convert_alpha()
    except pygame.error:
        pass
    if scale:
        img = pygame.transform.scale(img, scale)
    return img


def load_spritesheet(rel_path: str) -> pygame.Surface:
    """Load a spritesheet surface (no scaling)."""
    return load_image(rel_path)
