# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["opencv-python-headless", "numpy", "insightface", "onnxruntime"]
# ///
"""Score the selected faces using operator-supplied local InsightFace models."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from geometry import compare_shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('job', type=Path)
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    required = ('det_10g.onnx', 'w600k_r50.onnx', '2d106det.onnx')
    if not all((model_dir / file).is_file() for file in required):
        parser.error('Supply local detection, ArcFace and 106-point ONNX model files')
    photo = args.job / 'repaired.psd'
    audit = json.loads((args.job / 'pixel-check.json').read_text())
    if hashlib.sha256(photo.read_bytes()).hexdigest() != audit['psd_sha256']:
        parser.error('PSD changed after the pixel check')
    spec = json.loads((args.job / 'job.json').read_text())
    app = FaceAnalysis(name=str(model_dir), providers=['CPUExecutionProvider'],
                       allowed_modules=['detection', 'recognition', 'landmark_2d_106'])
    app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=.35)
    output = []
    for item in spec['layers']:
        rows = {}
        for label in ('reference', 'before', 'after'):
            path = args.job / f"{item['index']}-{label}.png"
            image = cv2.imread(str(path))
            faces = app.get(image)
            if len(faces) != 1:
                parser.error(f'Expected exactly one detected face in {path.name}')
            rows[label] = faces[0]

        def shape(label):
            face = rows[label]
            return np.concatenate((face.kps[:2], face.landmark_2d_106))

        reference = rows['reference']
        output.append({
            'name': item['name'],
            'arcface_cosine': {
                label: float(rows[label].normed_embedding @ reference.normed_embedding)
                for label in ('before', 'after')
            },
            'shape_vs_reference': {
                label: compare_shapes(shape(label), shape('reference'))
                for label in ('before', 'after')
            },
        })
    report = {
        'psd_sha256': audit['psd_sha256'], 'faces': output,
        'note': 'Comparative metrics. Review pose, expression and composites before approval.',
    }
    out = args.job / 'face-scores.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
