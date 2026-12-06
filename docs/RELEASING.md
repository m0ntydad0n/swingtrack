# Releasing

`.github/workflows/release.yml` handles two kinds of release: the Python package (PyPI) and the clubhead model's
weights (a GitHub release asset). They are independent: a package release does not touch the weights, and a model
release publishes nothing to PyPI. Release the model before the first package version whose manifest points at it,
so `swingtrack model download` works for everyone who installs that version. swingevents (a dependency) must be on
PyPI before swingtrack can be.

## One-time setup

1. **GitHub environment.** In the repository: Settings, Environments, New environment, name it `pypi`. Add yourself
   under "Required reviewers" so every publish waits for an approval click, and restrict deployment to tags matching
   `v*`.
2. **PyPI trusted publisher.** Before the first release the project does not exist on PyPI, so add a *pending*
   publisher: on pypi.org, Your account, Publishing, "Add a new pending publisher", with
   - PyPI project name: `swingtrack`
   - Owner: `m0ntydad0n`
   - Repository name: `swingtrack`
   - Workflow name: `release.yml`
   - Environment name: `pypi`

   After the first upload it becomes a normal publisher under the project's settings. A pending publisher does not
   reserve the name, so tag the first release soon after adding it.

## Model weights (tags `model-v*`)

The weights are never committed. The bundled manifest (`src/swingtrack/data/models.json`) pins each released model's
URL, size, SHA-256, licence, model card and contract, so the manifest change ships in a package release and the file
goes up as a release asset whose tag matches the manifest URL.

1. Put the new entry (or new version) in `models.json`: `url` =
   `https://github.com/m0ntydad0n/swingtrack/releases/download/model-vX.Y.Z/<file>`, `sha256`, `size_bytes`,
   `license`, `model_card`, contract. Update `docs/MODEL_CARD.md` and `tests/data/model_reference.json` (the
   training-side outputs on `swingtrack.testing.synthetic_crops()`) if the model changed.
2. Check locally with the file: `SWINGTRACK_MODEL=/path/to/<file> python -m pytest -q tests/test_model.py` (no skips).
3. Commit and push `main`, then create the release with the file attached (this also creates the tag):

   ```sh
   gh release create model-v0.1.0 /path/to/swingtrack-clubhead-dtl-v0.1.0.onnx --target main \
     --title "swingtrack model v0.1.0" --notes-file docs/MODEL_CARD.md
   ```

4. The `model-asset` job downloads the attached file, checks it against the manifest at that tag (URL, size,
   SHA-256), runs `tests/test_model.py` and `tests/test_fixture.py` with it (a skip fails the job), then attaches
   `<file>.sha256` and `MODEL_CARD.md` to the release.
5. Check `swingtrack model download` from a fresh install, then `swingtrack track ...` with the network off.

Never replace an asset in a published model release: the SHA-256 in released packages points at it. A changed model
gets a new file name or a new `model-v*` tag and a new manifest entry.

## Package (tags `v*`)

1. Update the version in both `pyproject.toml` (`version`) and `src/swingtrack/__init__.py` (`__version__`), and date
   the `CHANGELOG.md` section. When swingevents is on PyPI, drop the `[tool.uv.sources]` entry and the
   install-from-GitHub lines in the README and the workflows.
2. Check locally:

   ```sh
   ruff check . && ruff format --check .
   python -m build && python -m twine check --strict dist/*
   python -m venv /tmp/rel && /tmp/rel/bin/pip install "git+https://github.com/m0ntydad0n/swingevents" "$(ls dist/*.whl)[test,onnx]"
   /tmp/rel/bin/python -m pytest -q tests
   ```

3. Commit, then tag and push:

   ```sh
   git tag -a v0.1.0 -m "swingtrack 0.1.0"
   git push origin main v0.1.0
   ```

4. The workflow checks that the tag (without the leading `v`) equals both version strings, builds the sdist and
   wheel, runs `twine check --strict`, checks no weights or media ended up in them, runs the tests against the built
   wheel, then waits for approval in the `pypi` environment and uploads with `pypa/gh-action-pypi-publish`.

Tags containing `-rc` (for example `v0.2.0-rc1`) do not trigger a publish. A version uploaded to PyPI can never be
uploaded again, even after deleting it, so a broken release needs a new version number.
