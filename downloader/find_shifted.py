import json
from pathlib import Path
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

def find_shifted_tiles(tile_dir: str) -> list[str]:
    """Zoekt oude oblique-afbeeldingen waarvan de tiles waarschijnlijk zijn opgeschoven.

    Met de oude downloadcode bleef bij een mislukte tile het laatste vakje rechtsonder
    zwart, en schoof de rest op. Deze functie zoekt naar dat zwarte vakje.

    Args:
        tile_dir: Map met de gedownloade afbeeldingen ({image_id}.jpeg).

    Returns:
        De imageIds waarvan het vakje rechtsonder (bijna) helemaal zwart is.
    """
    suspect = []
    for path in sorted(Path(tile_dir).glob("*.jpeg")):
        if (path.parent / f"{path.stem}_missing.json").exists():
            continue  # al bekend als onvolledig, wordt vanzelf opnieuw geprobeerd
        with Image.open(path) as img:
            w, h = img.size
            x0, y0 = (int(np.ceil(w / 512)) - 1) * 512, (int(np.ceil(h / 512)) - 1) * 512
            corner = np.asarray(img.crop((x0, y0, w, h)).convert("L"))
        if corner.max() <= 10:
            suspect.append(path.stem)
    return suspect
