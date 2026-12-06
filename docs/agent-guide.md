# swingtrack: guide for AI agents

swingtrack is the clubhead tracker for down-the-line golf swing video. **No model weights are released yet.** Be
straight with the user about that: it cannot track a video today.

## What works now

```sh
swingtrack doctor --json
swingtrack model --json
swingtrack schema track.v1
swingtrack validate track.json --json
```

- `swingtrack doctor --json`: exit 0 means installed correctly. The `model` check is a warning ("model not yet
  released") until weights are published; that is expected.
- `swingtrack model --json`: `{name, version, released, path, cached, override, message}`.
- `swingtrack validate FILE --json`: checks a track.v1 document and counts each point's states.

## What doesn't work yet

`swingtrack track VIDEO --out track.json` exits 4 with kind `model_not_released`. Don't retry it or look for
weights elsewhere. For club information today, swingpositions' own motion-based club line is what swingevents and
coachbrain use (`swingpositions track VIDEO --out swing.npz`).

Once a model is released: `swingtrack model download` fetches it once (checked against a pinned SHA-256) and
`swingtrack track VIDEO --out track.json` runs offline after that.

## Reading a track.v1 document

Per frame: `clubhead`, `grip`, `hands` (each `{state, x, y, score, uncertainty}`) and `shaft`
(`{state, angle_deg, length_px, score, uncertainty_deg}`). States: `observed` (seen), `inferred` (filled in),
`end_on` (shaft pointing at the camera), `occluded`, `unavailable`. Only `observed` is a direct measurement; say
so when you report anything built on `inferred` frames.

## Troubleshooting

| symptom | exit / kind | fix |
|---|---|---|
| `model not yet released` | 4 `model_not_released` | Expected for now; nothing to fix. |
| `SWINGTRACK_MODEL points to a missing file` | 4 `model_missing` | Fix or unset SWINGTRACK_MODEL. |
| `does not match track.v1` | 2 `invalid_input` | The listed fields are wrong; see `swingtrack schema track.v1`. |
| `model checksum mismatch` | 5 `checksum` | Retry `swingtrack model download --force`. |

Other commands: `swingtrack serve --port 8767` (local HTTP API), `swingtrack mcp` (MCP server), `swingtrack guide`.
