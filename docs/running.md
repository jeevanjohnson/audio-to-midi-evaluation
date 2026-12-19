# Run the preliminary experiment

Use Python 3.12 in a fresh virtual environment. The recorded local runs used
Windows and an NVIDIA GPU. Install the CUDA build of PyTorch first.

```sh
python -m pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-pilot.txt
python -m pip install --no-deps basic-pitch
python -m pytest tests
```

Basic Pitch uses ONNX here. Installing it without dependencies avoids its
incompatible TensorFlow requirements on Windows.

## Data and models

Set `A2M_WORK_DIR` or copy [the example config](../configs/local.example.yaml)
to `configs/local.yaml` and set `work_dir`. The default is `work/` in the repo.
This directory holds downloads, model caches and predictions.

The fetch command **replaces** `datasets/slakh_test_16k/` inside that directory.
It selects 20 songs shared by two Slakh2100 test splits and converts the audio
to 16 kHz mono. Compare the generated `tracks.json` with the
[recorded track list](heldout-tracks.json).

```sh
python -m scripts.fetch_slakh_test
python -m scripts.run_pilot --dataset slakh_test_16k --run-id local
python -m scripts.analyze_pilot local
```

Use a fresh run ID for each comparison. Predictions and per-song scores go to
`runs/<id>/` in the work directory. Summary CSVs and tables go to
`results/<id>/` in the repo. Check the log for skipped models.

The local run includes a PyTorch port of MT3. Its predictions were sparse,
poorly timed and missing drums, so the paper excludes those rows. YourMT3+
is a separate model. The earlier BabySlakh pilot overlaps model training
data and is useful only for checking the pipeline.

## Optional hosted run

This sends excerpt audio to NVIDIA. Set `NVIDIA_API_KEY` in the environment
or in a local `.env` file. The code calls Omni `nemotron`.

```sh
python -m scripts.run_pilot --dataset slakh_test_16k --run-id omni --systems e2e-nemotron mod-nemotron modfilter-nemotron oracle-nemotron
python -m scripts.analyze_pilot omni
```

## Other tools

- Run `python -m streamlit run src/gui/app.py` for the local experiment dashboard.
- To check rendering and separation, install [MuseScore Studio 4](https://musescore.org)
  and run `python -m scripts.phase0_smoke`. Set `MUSESCORE_PATH` if needed.
  The test uses the bundled MusicXML score and writes to `data/renders/smoke/`.
  [requirements.txt](../requirements.txt) lists the CPU setup for this check.
