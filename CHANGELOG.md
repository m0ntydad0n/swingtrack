# Changelog

Versions follow [semantic versioning](https://semver.org); the JSON schemas carry their own version in their names.

## 0.0.1 (unreleased)

Skeleton. No model weights yet.

- `swingtrack/track.v1`: per-frame clubhead, grip, hands and shaft with state (observed / inferred / end_on /
  occluded / unavailable), score and uncertainty; JSON schema and validator.
- Model machinery: bundled manifest (`swingtrack/manifest.v1`, one placeholder entry), cache directory,
  `SWINGTRACK_MODEL` / `SWINGTRACK_CACHE` overrides, download with a pinned SHA-256 and atomic move,
  `ModelNotReleased` while no weights are published.
- ONNX Runtime interface (`ClubTracker`) with tested heatmap decoding; `track_video` and `swingtrack track` stop
  with "model not yet released".
- Hand-reach gate for clubhead candidates (bounds are explicit arguments).
- CLI (`track`, `model`, `validate`, `schema`, `guide`, `doctor`, `serve`, `mcp`), local JSON HTTP API and MCP
  stdio server, standard library only.
