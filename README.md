<h1 align="center">When Provenance Changes the Edit</h1>

<p align="center"><strong>Exact Noninterference for Signed Image Transactions</strong></p>

<h3 align="center">Accepted to <a href="https://aaai.org/conference/aaai/aaai-27/">AAAI 2027</a> (Main&nbsp;Technical&nbsp;Track)</h3>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="one_bit.ipynb">Notebook</a> ·
  <a href="experiments/README.md">Experiments</a>
</p>

We edited each photo, its signed copy, and a matched control with the same prompt and seed.
Across three editors, the signed copy reproduced the original edit byte for byte in **54/54 trials**.
The control did so in **0/54**.

![Both copies differ from the original in 1,320 RGB values. After resizing, the signed copy differs in 0 values and the control in 261.](assets/changes.png)

Cyan dots mark differences from the original at each size. Both copies change 1,320 RGB values by ±1.
The [encoder](fiber/codec.py) keeps a change only if it leaves the 512 × 512 Lanczos resize untouched.
The control skips this check.

## Quick start

Python 3.11 or 3.12 on CPU. The examples use a fixed test key.

```bash
pip install -r requirements.txt
python demo.py
python demo.py --verify
```

[`demo.py`](demo.py) embeds a 96-byte signed payload in the coffee photo and saves both copies
and their difference maps in `runs/demo/`. The `--verify` command checks all three
[signed PNGs](examples/signed).

### Try your own photo

```bash
python demo.py --input photo.jpg --id edit-42 --out runs/photo
python demo.py --verify runs/photo/signed.png --id edit-42
```

## Python

```python
from fiber import embed, preprocess, read_photo, verify

image = read_photo("examples/original/coffee.png")
signed = embed(image, "edit-01")

assert verify(signed, "edit-01")
assert (preprocess(signed) == preprocess(image)).all()
```

The [notebook](one_bit.ipynb) traces a single bit through the encoder and compares Lanczos
with bicubic resizing. It also uses [Matplotlib](experiments/README.md#readme-figure).

## Evaluate a folder

```bash
python evaluate.py examples/original --id edit-01
```

`runs/resize.csv` compares the signed images and their controls under Lanczos, bicubic,
and bilinear resizing. By default, the edit ID is the filename.

[Sample images](https://scikit-image.org/docs/stable/api/skimage.data.html) · [MIT License](LICENSE)
