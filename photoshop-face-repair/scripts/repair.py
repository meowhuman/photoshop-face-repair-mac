# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "opencv-python-headless", "pillow", "psd-tools"]
# ///
"""Prepare local face patches and check a Photoshop-produced PSD."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageOps
from psd_tools import PSDImage


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rgb(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if 'icc_profile' in image.info:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(image.info['icc_profile']))
            image = ImageCms.profileToProfile(
                image, profile, ImageCms.createProfile('sRGB'), outputMode='RGB'
            )
        return image.convert('RGB')


def crop(image, coords):
    if (
        len(coords) != 4 or any(type(value) is not int for value in coords)
        or not (0 <= coords[0] < coords[2] <= image.width)
        or not (0 <= coords[1] < coords[3] <= image.height)
    ):
        raise ValueError(f'Crop lies outside image: {coords}')
    return image.crop(coords)


def points(values, image, count=None):
    data = np.asarray(values, dtype=np.float32)
    if (
        data.ndim != 2 or data.shape[1] != 2 or len(data) < 3
        or (count is not None and len(data) != count) or not np.isfinite(data).all()
        or np.any(data < 0) or np.any(data >= [image.width, image.height])
    ):
        raise ValueError('Landmarks or mask polygon fall outside their crop')
    return data


def align_and_match(source, target, source_points, target_points, mask):
    transform, _ = cv2.estimateAffinePartial2D(
        source_points, target_points, method=cv2.LMEDS
    )
    if transform is None or abs(np.linalg.det(transform[:, :2])) < 1e-5:
        raise ValueError('Unable to fit a rotation, translation and uniform scale')
    reprojection = cv2.transform(source_points[None], transform)[0]
    error = np.linalg.norm(reprojection - target_points, axis=1)
    eye_spacing = np.linalg.norm(target_points[0] - target_points[1])
    if eye_spacing < 10 or float(max(error)) > eye_spacing * .24:
        raise ValueError('Source pose or landmark positions differ too much')
    size = target.size
    warped = cv2.warpAffine(np.asarray(source), transform, size, flags=cv2.INTER_LANCZOS4)
    coverage = cv2.warpAffine(
        np.ones((source.height, source.width), np.uint8), transform, size,
        flags=cv2.INTER_NEAREST,
    )
    if np.any((mask > 0) & (coverage == 0)):
        raise ValueError('Face mask extends beyond the aligned source crop')
    src = cv2.cvtColor(warped.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    dst = cv2.cvtColor(np.asarray(target).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    support = (mask > 32).astype(np.float32)
    sigma = max(5, .3 * float(eye_spacing))
    weight = cv2.GaussianBlur(support, (0, 0), sigma)
    difference = cv2.GaussianBlur((dst - src) * support[..., None], (0, 0), sigma)
    displacement = difference / np.maximum(weight[..., None], .035)
    lab = src + displacement * np.array([.70, .90, .90], dtype=np.float32)
    rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255 + .5, 0, 255)
    return rgb.astype(np.uint8)


def prepare(request_path, job):
    request = json.loads(request_path.read_text())
    assets = request_path.parent
    poster = load_rgb(assets / request['poster'])
    if poster.width * poster.height > 40_000_000:
        raise ValueError('Use a poster under 40 megapixels')
    faces = request['faces']
    if not 1 <= len(faces) <= 8:
        raise ValueError('Provide one to eight face requests')
    accepted = []
    occupied = np.zeros((poster.height, poster.width), dtype=bool)
    for number, face in enumerate(faces, start=1):
        source = crop(load_rgb(assets / face['source']), face['source_box'])
        target = crop(poster, face['target_box'])
        polygon = points(face['polygon'], target)
        if not isinstance(face['label'], str) or not 1 <= len(face['label'].strip()) <= 48:
            raise ValueError('Each face requires a short label')
        feather = face.get('feather', 5)
        if type(feather) is not int or not 1 <= feather <= 32:
            raise ValueError('Feather must be an integer from 1–32 px')
        inside = cv2.fillPoly(
            np.zeros((target.height, target.width), np.uint8),
            [np.rint(polygon).astype(np.int32)], 1
        )
        distance = cv2.distanceTransform(inside, cv2.DIST_L2, cv2.DIST_MASK_5)
        weight = np.clip(distance / feather, 0, 1)
        mask = np.uint8(255 * weight * weight * (3 - 2 * weight) + .5)
        if not np.any(mask == 255):
            raise ValueError('Face mask is too small for this feather width')
        left, top, right, bottom = face['target_box']
        existing = occupied[top:bottom, left:right]
        if np.any(existing & (mask > 0)):
            raise ValueError('Face masks overlap')
        existing |= mask > 0
        patch = align_and_match(
            source, target, points(face['source_points'], source, 5),
            points(face['target_points'], target, 5), mask
        )
        accepted.append((number, face, source, target, patch, mask))

    job.mkdir(parents=True, exist_ok=False)
    poster.save(job / 'poster.png')
    layers = []
    for number, face, source, target, patch, mask in accepted:
        source.save(job / f'{number}-reference.png')
        target.save(job / f'{number}-before.png')
        Image.fromarray(patch).save(job / f'{number}-aligned-tone.png')
        patch.tofile(job / f'{number}-rgb.raw')
        mask.tofile(job / f'{number}-mask.raw')
        layers.append({
            'index': number, 'name': f"{number} - {face['label'].strip()} - Face Repair",
            'left': face['target_box'][0], 'top': face['target_box'][1],
            'width': target.width, 'height': target.height,
        })
    (job / 'job.json').write_text(json.dumps({
        'version': 1, 'width': poster.width, 'height': poster.height,
        'poster_sha256': digest(job / 'poster.png'), 'layers': layers,
    }, indent=2) + '\n')


def check(job):
    spec = json.loads((job / 'job.json').read_text())
    poster_path = job / 'poster.png'
    if digest(poster_path) != spec['poster_sha256']:
        raise ValueError('Prepared poster changed after preparation')
    original = load_rgb(poster_path)
    result = job / 'repaired.psd'
    doc = PSDImage.open(result)
    if doc.size != original.size or not spec['layers']:
        raise ValueError('Photoshop output size or layer manifest is invalid')
    after = doc.composite().convert('RGB')
    delta = np.any(np.asarray(after) != np.asarray(original), axis=2)
    allowed = np.zeros(delta.shape, dtype=bool)
    changes = []
    for item in spec['layers']:
        matching = [layer for layer in doc if layer.name == item['name']]
        if len(matching) != 1 or not matching[0].has_mask() or matching[0].mask.disabled:
            raise ValueError(f"Missing active editable mask: {item['name']}")
        layer_mask = matching[0].mask
        mask_pixels = Image.new('L', original.size, layer_mask.background_color)
        mask_pixels.paste(layer_mask.topil(), layer_mask.bbox[:2])
        x, y, w, h = (item[k] for k in ('left', 'top', 'width', 'height'))
        expected = np.fromfile(job / f"{item['index']}-mask.raw", np.uint8).reshape(h, w)
        expected_canvas = np.zeros(delta.shape, np.uint8)
        expected_canvas[y:y+h, x:x+w] = expected
        if not np.array_equal(np.asarray(mask_pixels), expected_canvas):
            raise ValueError(f"Saved Photoshop mask differs from prepared mask: {item['name']}")
        mask = expected_canvas > 0
        count = int(np.count_nonzero(delta & mask))
        if count == 0:
            raise ValueError(f"No change inside {item['name']}")
        allowed |= mask
        changes.append({'name': item['name'], 'changed_pixels': count})
    if np.any(delta & ~allowed):
        raise ValueError('Pixels changed outside the prepared face masks')
    after.save(job / 'repaired.png')
    board = Image.new('RGB', (780, 280 * len(changes)), '#f6f3fb')
    draw = ImageDraw.Draw(board)
    for row, item in enumerate(spec['layers']):
        num = item['index']
        x, y, w, h = (item[k] for k in ('left', 'top', 'width', 'height'))
        final = after.crop((x, y, x+w, y+h))
        final.save(job / f'{num}-after.png')
        for col, (label, image) in enumerate((
            ('Source', load_rgb(job / f'{num}-reference.png')),
            ('Before', load_rgb(job / f'{num}-before.png')),
            ('After', final),
        )):
            left, top = col*260, row*280
            image.thumbnail((244, 238), Image.Resampling.LANCZOS)
            draw.text((left+8, top+6), f'Face {num} · {label}', fill='#2a2438')
            board.paste(image, (left+(260-image.width)//2, top+27))
    board.save(job / 'comparison.png')
    report = {'psd_sha256': digest(result), 'outside_mask_changes': 0, 'faces': changes}
    (job / 'pixel-check.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('request', type=Path)
    prep.add_argument('job', type=Path)
    audit = sub.add_parser('check')
    audit.add_argument('job', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            prepare(args.request.resolve(), args.job)
        else:
            check(args.job)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f'Face repair: {error}\n')


if __name__ == '__main__':
    main()
