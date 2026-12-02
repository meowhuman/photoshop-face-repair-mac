---
name: photoshop-face-repair
description: Use source portraits to repair selected faces on a poster with Photoshop on a Mac. Prepare aligned patches, run a Photoshop UXP script, verify the layered PSD and compare close-ups, with optional ArcFace and 106-point shape checks.
---

# Photoshop face repair

Read [START-HERE.md](START-HERE.md) for installation and the manual Photoshop step.
Use the supplied originals and work in a fresh local job folder. Start by checking pose,
expression, eyeglass alignment and instrument occlusions. A badly mismatched angle needs
a better source photo. Keep approved artwork and names outside the face selections.

## Prepare

Create a request JSON file with these fields. Inspect the actual images to locate the
points, and show an overlay for the user's approval if a target or occlusion is ambiguous.

| Field | Value |
| --- | --- |
| `poster` | Path to one raster poster, relative to the request file or absolute |
| `faces` | List of one to eight face objects |
| `label`, `source` | Face label and path to the corresponding reference image |
| `source_box`, `target_box` | Integer `[left, top, right, bottom]` crop boxes in the full reference and full poster |
| `source_points`, `target_points` | Five `[x, y]` points local to each crop, in the same order: image-left eye, image-right eye, nose tip, image-left mouth corner, image-right mouth corner |
| `polygon` | Mask boundary as ordered `[x, y]` points local to the poster crop. Avoid hair, glasses boundaries that do not align, props, and neighbouring faces |
| `feather` | Optional integer radius in pixels, default 5. The feather stays inside the boundary |

Run the helper from the skill folder:

```sh
uv run scripts/repair.py prepare /full/path/request.json /full/path/new-job
```

The helper writes a local aligned and tone-matched preview per face. Inspect these before
asking the user to run `Photoshop-Face-Repair.psjs` and select the new job folder. Photoshop
places each patch and creates the editable layer mask. Wait for the actual `repaired.psd`.

## Verify and deliver

```sh
uv run scripts/repair.py check /full/path/new-job
uv run scripts/score.py --model-dir /full/path/licensed-models /full/path/new-job
```

Run the second command only if the user has supplied a suitable licensed local model
directory. It compares before and after with the same reference, keeping ArcFace cosine
separate from 106-point shape measurements. If no model or exactly one detected face is
available in every crop, report the score as unavailable. Review visual similarity and
seams in `comparison.png`. Deliver the layered PSD and full PNG only after the Photoshop
write and the independent pixel check have succeeded. Report any attempted check failure.
