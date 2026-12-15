# Bad Apple!!, one Vietnamese food photo per frame

This project recreates the *Bad Apple!!* silhouette video by finding a crop from a Vietnamese food photo to represent every frame. It can also render a comparison video showing the original frame, the selected crop, its source photo and crop box, and some matching statistics.

The matching pipeline uses small grayscale thumbnails to search many random crops efficiently. `match_stream.py` can optionally use a CUDA-capable GPU and avoids saving the full candidate pool; `match.py` is an alternative that caches its candidate crops on disk.

## Requirements

- Python 3.10 or newer
- The Python packages in [`requirements.txt`](requirements.txt)
- The input video and food-photo dataset described below

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```sh
source .venv/bin/activate
```

PyTorch runs on the CPU by default where supported. For CUDA acceleration, install the PyTorch build appropriate for your CUDA version using the official PyTorch installation selector. Matching the full dataset on a CPU can take considerably longer.

## Input files

The large media and dataset files are intentionally excluded by `.gitignore`; they are not redistributed by this repository. Before running the scripts, provide:

- `bad_apple.mp4` — the source video used for frame matching and rendering.
- `archive/Images/` — food photos in subfolders. The scripts search recursively and recognize `.jpg`, `.jpeg`, and `.png` files. The expected dataset layout is typically `archive/Images/<split>/<dish>/<photo>`.
- `wing_girl.jpg` — a silhouette image, needed only to make thumbnail variants.

Keep the directory structure (or pass the appropriate paths on the command line). Check the source and usage terms for every video, image, and dataset you use.

## Make the video

Run a short test first:

```sh
python match_stream.py bad_apple.mp4 archive/Images --test
```

For the full matching run:

```sh
python match_stream.py bad_apple.mp4 archive/Images
```

This writes `matches.csv` and `matches.meta.json`. To use the cached-candidate alternative instead:

```sh
python match.py bad_apple.mp4 archive/Images --test
python match.py bad_apple.mp4 archive/Images
```

The full run may take a long time and use substantial compute resources. `match.py` also writes a `candidates_*.npz` cache, which can require significant disk space.

Render the result from the matching files:

```sh
python render.py bad_apple.mp4 --matches matches.csv --out output_food.mp4
```

`render.py` downloads the Vietnam map outline to `vietnam.geo.json` the first time it runs; if the download is unavailable, the map still displays the dish markers.

## Make thumbnail variants

With the silhouette and food photos in place:

```sh
python make_thumbnails.py wing_girl.jpg archive/Images
```

The script writes variants and a contact sheet into `thumbs/` by default. See `python make_thumbnails.py --help` for options.

## Credits and usage

The output includes *Bad Apple!!* audio/video and photos from the selected dataset. Their rights and licenses are separate from this code; verify that you have permission to use and redistribute them, and provide the required attribution. The dataset credit currently shown in `render.py` is a placeholder—replace it with accurate, verified attribution before publishing a rendered video. This repository does not currently specify a license for its code.
