# Photoshop Face Repair for Mac · Preview

Use your own copy of desktop Adobe Photoshop and your own photos. The job is processed on
your Mac. This package contains the workflow and scripts only.

## First use

1. Install [uv](https://docs.astral.sh/uv/) and use a Photoshop version that supports
   [UXP scripting and Imaging](https://developer.adobe.com/photoshop/uxp/2022/ps-reference/media/imaging).
   Requiring Photoshop 24.4 or later is a starting point. Your installed release needs the
   `createImageDataFromBuffer`, `putPixels` and `putLayerMask` APIs.
2. Open this unzipped folder in Claude Code or Codex. Say:
   > Read SKILL.md in this folder. Use these original photos to repair the specified faces
   > on my poster. Prepare the local Photoshop job and tell me when to run the UXP script.
3. The agent prepares `request.json` and a fresh job folder. In Photoshop, choose
   **File → Scripts → Browse…**, select **Photoshop-Face-Repair.psjs**, then choose that job
   folder. Leave Photoshop open until completion. See [Adobe’s script quickstart](https://developer.adobe.com/photoshop/uxp/2022/scripting/getting-started/).
4. Tell the agent the PSD is saved. It checks the masks and the pixels, then shows
   `comparison.png` and returns the layered PSD and full PNG.

For reuse, copy the complete `photoshop-face-repair` folder to your client's project skills
directory (`.claude/skills/` for Claude Code, `.agents/skills/` for Codex).
The initial Photoshop click is part of this preview workflow.

## Optional ArcFace and face shape

If you have permission to use local InsightFace weights, pass the folder containing
`det_10g.onnx`, `w600k_r50.onnx` and `2d106det.onnx` to the score script.
The package contains no weights and performs no model download. InsightFace's public
weights have [separate usage terms](https://github.com/deepinsight/insightface#license).
The first run of the Python scripts may install their declared dependencies through uv.
Images are read from local paths and are processed locally by the helper scripts.

## Preview status

Local image preparation and independent PSD inspection were exercised with real images.
The UXP script is syntax-checked. The Mac Photoshop execution step requires a smoke test
on your installed Adobe version. Try one copied poster first and require a passing pixel
check before using the result. Your original poster file is never used as a save target.
