import zipfile
from pathlib import Path
from typing import List
import logging

from .dxt1_encoder import convert_to_dds_bc1

logger = logging.getLogger("pys4_avatar_maker.utils")

def zip_files(file_paths: List[Path], zip_path: Path):
    try:
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for file_path in file_paths:
                zipf.write(file_path, arcname=file_path.name)
        logger.info(f"Created zip archive at {zip_path} with files: {[str(f) for f in file_paths]}")
    except Exception as e:
        logger.error(f"Failed to create zip archive {zip_path}: {e}", exc_info=True)
        raise RuntimeError(f"Error zipping files: {e}") from e

def convert_to_dds(image_path: Path, dds_path: Path, size: int):
    """Writes a DXT1-compressed, legacy-header DDS matching the format
    real PS4 .xavatar files use (verified byte-for-byte against a file
    pulled from a jailbroken console's /data/AVATARS/ folder).

    The previous implementation wrote an uncompressed ARGB8888 DDS via
    imageio with no FourCC at all — a completely different, almost
    certainly incompatible format. See dxt1_encoder.py for details.
    """
    try:
        convert_to_dds_bc1(image_path, dds_path, size)
        logger.info(f"Converted {image_path} to DXT1 DDS {dds_path} at size {size}x{size}")
    except Exception as e:
        logger.error(f"Failed to convert {image_path} to DDS {dds_path}: {e}", exc_info=True)
        raise RuntimeError(f"Error converting to DDS: {e}") from e 