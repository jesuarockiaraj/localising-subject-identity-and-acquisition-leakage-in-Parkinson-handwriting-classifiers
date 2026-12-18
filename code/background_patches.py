"""Background regions that contain no handwriting (Reviewer 2, Major
Comment 1): a view built only from paper tiles that lie well away from any
ink, rearranged so that no stroke shape or drawing layout survives.

Procedure (per image):
  1. dilate the ink mask M (pen stroke and any printed guide) by a margin of
     max(15 px, 3% of the image height), so tiles touching a stroke's
     neighbourhood are excluded;
  2. cut the image into a square grid of tiles of side h // 16;
  3. keep only tiles with no dilated-ink pixel;
  4. shuffle the kept tiles (seeded from the image content, so the result
     is deterministic) and tile them into an 8 x 8 mosaic, sampling with
     replacement when fewer than 64 tiles are available.

Because the tiles are ink-free and their positions are scrambled, the
mosaic carries paper/scan texture and colour only: no silhouette, no
stroke geometry and no spatial layout of the drawing.
"""
import cv2
import numpy as np

GRID = 8          # mosaic is GRID x GRID tiles
TILES_PER_H = 16  # tile side = h // TILES_PER_H


def ink_free_tiles(rgb, ink):
    h, w = ink.shape
    margin = max(15, int(round(0.03 * h)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    dil = cv2.dilate(ink.astype(np.uint8), k) > 0
    t = max(8, h // TILES_PER_H)
    tiles = []
    for y in range(0, h - t + 1, t):
        for x in range(0, w - t + 1, t):
            if not dil[y:y + t, x:x + t].any():
                tiles.append(rgb[y:y + t, x:x + t])
    return tiles, t


def background_patches(rgb, ink):
    tiles, t = ink_free_tiles(rgb, ink)
    if not tiles:
        # no ink-free tile at this margin: fall back to a uniform mid-grey
        # canvas (counted and reported by the calling scripts)
        return np.full((GRID * t, GRID * t, 3), 128, np.uint8), 0
    rng = np.random.default_rng(int(rgb[::7, ::7].sum()) % (2 ** 32))
    n = GRID * GRID
    idx = rng.permutation(len(tiles))[:n] if len(tiles) >= n else rng.integers(0, len(tiles), n)
    rows = [np.concatenate([tiles[i] for i in idx[r * GRID:(r + 1) * GRID]], axis=1)
            for r in range(GRID)]
    return np.concatenate(rows, axis=0), len(tiles)
