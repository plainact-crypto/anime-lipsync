# Anime Lip Sync Studio v0.1

Experimental browser prototype for single-character anime speech animation. Upload an image and clean speech audio, verify or drag the mouth rectangle, preview, then record WebM. All processing is local to the browser.

## GitHub Pages
Settings > Pages > Deploy from a branch > main > /(root) > Save.

## Limitations
Mouth movement is driven by RMS audio amplitude, not phonemes or voice activity classification. Automatic face detection uses the experimental browser FaceDetector API if available; otherwise a rough estimate is used. Mouth interior is a procedural overlay, not a learned or image-adaptive mouth warp. No eye or eyebrow animation yet. Browser preview and export have not been end-to-end tested. Best for front-facing portraits with clean dialogue. Export is WebM, not MP4.
