"""Simple command-line interface for pyS4 Avatar Maker.

Lets you convert one image (or a whole folder of images) straight to a
PS4 Avatar Changer .xavatar and, optionally, upload it to the console over
FTP (GoldHEN's FTP server) in one go - no Qt GUI needed.

Examples:
    # Build a .xavatar next to the source image
    python -m pys4_avatar_maker.cli --image kratos.png

    # Build and upload directly to the PS4's Avatar Changer folder
    python -m pys4_avatar_maker.cli --image kratos.png --ps4-ip 192.168.2.163

    # Whole folder of jpg/png files, uploaded straight to the PS4
    python -m pys4_avatar_maker.cli --image-dir ./my_avatars --ps4-ip 192.168.2.163
"""
import argparse
import sys
import tempfile
import shutil
from pathlib import Path

from .models import UserType, FTPConfig
from .controllers import create_avatar_package
from .services import process_batch_avatars, upload_via_ftp

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pys4-avatar-maker",
        description="Convert PNG/JPG images into PS4 Avatar Changer .xavatar files, "
                    "optionally uploading them straight to your PS4 over FTP.",
    )
    img_group = parser.add_mutually_exclusive_group(required=True)
    img_group.add_argument("--image", "-i", type=Path, help="Path to a single .png/.jpg/.jpeg image")
    img_group.add_argument("--image-dir", "-d", type=Path, help="Folder of .png/.jpg/.jpeg images (batch mode)")

    parser.add_argument("--output", "-o", type=Path, default=None,
                         help="Where to save the .xavatar (single image) or output folder (batch). "
                              "Not needed if --ps4-ip is given and you don't also want a local copy.")
    parser.add_argument("--keep-local-copy", action="store_true",
                         help="With --ps4-ip: also keep a local copy of the .xavatar (in --output, or next to the image by default)")

    parser.add_argument("--ps4-ip", "--host", dest="ps4_ip", default=None,
                         help="Your PS4's IP address (e.g. 192.168.2.163). If given, the .xavatar is "
                              "uploaded via GoldHEN's FTP server.")
    parser.add_argument("--port", type=int, default=2121, help="FTP port (GoldHEN default: 2121)")
    parser.add_argument("--ftp-dir", default="/data/AVATARS/",
                         help="Folder on the PS4 to upload into (default: /data/AVATARS/, where Avatar Changer reads from)")
    parser.add_argument("--ftp-user", default=None, help="FTP username (leave empty for anonymous, the GoldHEN default)")
    parser.add_argument("--ftp-pass", default=None, help="FTP password (leave empty for anonymous)")

    parser.add_argument("--offline-activated", action="store_true",
                         help="Mark the avatar for an 'offline activated' (no real PSN) account instead of a local one")
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    user_type = UserType.OFFLINE_ACTIVATED if args.offline_activated else UserType.LOCAL

    ftp_cfg = None
    if args.ps4_ip:
        ftp_cfg = FTPConfig(
            host=args.ps4_ip,
            port=args.port,
            username=args.ftp_user,
            password=args.ftp_pass,
            upload_dir=args.ftp_dir,
        )

    if args.image_dir:
        if not args.image_dir.is_dir():
            print(f"Error: {args.image_dir} is not a folder", file=sys.stderr)
            return 1
        images = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            print(f"Error: no .png/.jpg/.jpeg images found in {args.image_dir}", file=sys.stderr)
            return 1

        keep_local = args.keep_local_copy or ftp_cfg is None
        output_dir = args.output or args.image_dir
        if keep_local:
            output_dir.mkdir(parents=True, exist_ok=True)
        result = process_batch_avatars(images, user_type, output_dir if keep_local else None, ftp_cfg)
        print(f"Fertig: {result.total} Avatare, {result.ftp_transferred} per FTP hochgeladen.")
        if keep_local:
            for f in result.output_files:
                print(f"  -> {f}")
        return 0

    # single image
    image_path = args.image
    if not image_path.is_file():
        print(f"Error: {image_path} not found", file=sys.stderr)
        return 1
    if image_path.suffix.lower() not in IMAGE_SUFFIXES:
        print(f"Error: {image_path} is not a .png/.jpg/.jpeg", file=sys.stderr)
        return 1

    keep_local = args.keep_local_copy or ftp_cfg is None
    if keep_local:
        out_file = args.output or image_path.with_suffix(".xavatar")
        if out_file.is_dir():
            out_file = out_file / (image_path.stem + ".xavatar")
        tmp_dir = Path(tempfile.mkdtemp())
        create_avatar_package(image_path, user_type, out_file, tmp_dir)
        print(f"Avatar gespeichert: {out_file}")
        if ftp_cfg:
            upload_via_ftp(ftp_cfg, out_file)
            print(f"Hochgeladen nach {ftp_cfg.host}:{ftp_cfg.port}{ftp_cfg.upload_dir}")
    else:
        work_dir = Path(tempfile.mkdtemp())
        try:
            out_file = work_dir / (image_path.stem + ".xavatar")
            tmp_dir = work_dir / "build"
            create_avatar_package(image_path, user_type, out_file, tmp_dir)
            upload_via_ftp(ftp_cfg, out_file)
            print(f"Hochgeladen nach {ftp_cfg.host}:{ftp_cfg.port}{ftp_cfg.upload_dir} (keine lokale Kopie behalten)")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
