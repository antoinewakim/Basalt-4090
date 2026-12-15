# Basalt-4090

**An unofficial fork of [Basalt](https://github.com/jesdga95/basalt) 0.7.2, tuned for the NVIDIA GeForce RTX 4090.** It runs
**Qwen3.8-Flash-Next**, a 125B mixture-of-experts model, on one 24 GB card and 64 GB of RAM, behind an OpenAI- and
Anthropic-compatible API.

Official Basalt targets the RTX 50-series (Blackwell). This fork builds its kernels for Ada Lovelace (`sm_89`) and rewrites the ones
that need Blackwell hardware. It is not affiliated with or endorsed by the Basalt project, NVIDIA or Qwen. **Please report problems with
this fork here, not to Basalt.**

| | Status |
|---|---|
| RTX 4090 (24 GB) | **Developed, tuned and tested on this card** |
| Other RTX 40-series cards | **Untested.** Same architecture, so they should run, but every choice here was made on a 4090: expect lower speed and possibly problems, above all under 16 GB of VRAM |
| RTX 50-series | Use [official Basalt](https://github.com/jesdga95/basalt) |
| RTX 30-series and older, AMD, Intel | Not supported. [Strata](https://github.com/Niko1221/Strata) supports many of these |
| Qwen3.8-Flash-Next, GSQ-RCO IQ3_XXS | **Tested** |
| Its other IQ and K-quant packs | Should work, untested |
| NVFP4 / FP4 / MXFP8 packs, every other model | Not supported in this release |

## Speed

RTX 4090 (450 W), Ryzen 9 7950X, 64 GB RAM, Windows 11, CUDA 13.5. Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS, int8 KV, default settings,
greedy, MTP drafting on. `basalt-bench -r 3`, mean and deviation:

| Test | Tokens/s |
|---|---:|
| Prefill, 16K prompt | **6,341** ± 1,026 (the first run 5,156, then 6,930) |
| Writing: structured text | **368** ± 5 |
| Writing: conversation | **177** ± 1 |
| Writing: prose | **163** ± 3 |

Writing speed depends on how many drafted tokens are accepted, which depends on the text. Without drafting it is about 105 tokens/s.

### Compared with Strata

Both on the PC above, with the same IQ3_XXS weights and the same prompts. Median of nine runs (Strata: twelve), tokens/s:

| Test | Basalt-4090 | Strata | Difference |
|---|---:|---:|---:|
| Prefill, 4K prompt | **3,441** | 2,977 | +16% |
| Prefill, 16K prompt | **7,304** | 5,279 | +38% |
| Prefill, 64K prompt | **7,802** | 6,048 | +29% |
| Writing: structured text | **372** | 309 | +20% |
| Writing: conversation | **174** | 162 | +7% |
| Writing: prose | 150 | 147 | +2% (a tie) |

[Strata](https://github.com/Niko1221/Strata) ran with the settings of an existing install. Retuned, its conversation speed is level with this
fork's. [How it was measured](docs/rtx-4090.md#compared-with-strata).

<details>
<summary><b>Next to other forks' published numbers</b></summary>

These are copied from each project's README on 10 December 2026. **They were not run side by side**: the cards, models and machines differ,
so they do not rank the projects.

| | Card | Pack | Prefill | Conversation | Structured | Prose |
|---|---|---|---:|---:|---:|---:|
| **Basalt-4090** | 4090 | GSQ-RCO IQ3_XXS | **6,341** | 177 | 368 | 163 |
| [Adamant](https://github.com/nixcat-dev/adamant) | 4090 | GSQ-RCO IQ3_S (larger) | not given | **190** | **372** | **169** |
| [Basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) 0.3.5 | 4080 | UD-IQ3_XXS | 2,705 | up to 164 (its best of the three) | | |

</details>

## Quality

Speed work must not change answers. The same 3,000 tokens of text were scored by this fork and by a reference build that keeps Basalt's own
decode kernels:

| Text | Divergence (KLD) | Same top token | The reference against itself* |
|---|---:|---:|---:|
| Conversation | 0.00080 | 98.9% | 0.00086 |
| Prose | 0.00137 | 98.8% | 0.00120 |
| Structured | 0.000003 | 100% | 0.000003 |

\* with a different share of the model in VRAM, which Basalt's CPU and GPU round differently. The fork's difference is the size of that
existing one. How this was measured, and what it does not show: [docs/rtx-4090.md](docs/rtx-4090.md#quality).

## What you need

- **GPU:** RTX 4090, with a current NVIDIA driver (R580 or newer).
- **RAM:** 64 GB. Close other heavy programs first: the engine holds about 25 GB, page-locked.
- **Disk:** 80 GB for the model on an NVMe SSD, and 160 GB in all while converting.
- **Windows** 10 (1903+) or 11, x64. Linux should build too, but is untested here.
- **[CUDA Toolkit 13](https://developer.nvidia.com/cuda-downloads).**
- **[Python 3.12](https://www.python.org/downloads/)** or newer.
- **CPU:** AVX2 (AVX-512 is used when present).

## Install

**1. Get the program.** Download the Windows zip from [Releases](../../releases/latest) and extract it, to a short path such as
`C:\basalt-4090`. (Or [build it](#build-from-source).)

**2. Install the Python packages.** In that folder:

```bat
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

**3. Get a model,** either way:

- **You already have the GGUF** (from Strata or llama.cpp): convert it. This downloads only the draft layer, 4.9 GB, and leaves your files
  as they are. The vision file (`mmproj`) is optional and lets the model read pictures.

  ```bat
  convert-flash-next.bat "D:\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "D:\models\mmproj-Qwen3.8-Flash-Next-BF16.gguf"
  ```

- **You have nothing yet:** download a ready-made pack, 88 GB, and set its name in `basalt_config.json`. (Its quantization differs from the
  one measured above.)

  ```bat
  .venv\Scripts\pip install huggingface_hub
  .venv\Scripts\hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-IQ3_XXS.basalt --local-dir models
  ```

**4. Start it:**

```bat
start-basalt.bat
```

Open <http://127.0.0.1:8081> once it says `ready`, about a minute later. The API is at `http://127.0.0.1:8081/v1`.

### If it does not start

| What you see | What to do |
|---|---|
| It closes at once with no message | The CUDA 13 libraries are not found. Install the CUDA Toolkit, and start it with `start-basalt.bat`, which looks for them |
| `no kernel image is available` | The pack is an NVFP4, FP4 or MXFP8 one, or the card is not an RTX 40-series |
| It runs out of memory | Close other programs, games and engines. Lower `max-context` in `basalt_config.json` |
| It is much slower than above | Check that nothing else uses the GPU, and that the start log shows 0% of the experts on `file (SSD)` |

## Build from source

Visual Studio 2022 Build Tools (*Desktop development with C++*), CUDA 13, CMake 3.24+ and Ninja:

```bat
git clone https://github.com/antoinewakim/Basalt-4090 && cd Basalt-4090
build-4090.bat
```

Clone to a short path: a long one breaks the CUDA compiler on Windows. Details: [docs/rtx-4090.md](docs/rtx-4090.md#building).

## Known limits

- **One night's work.** It passed the tests above, not weeks of use. Expect bugs.
- **Tested on one PC, with one model.** Everything else is a guess.
- **The draft layer is untuned.** Packs converted from a GGUF lack the tuned draft layer of Basalt's own packs, which costs writing speed.
- **Some of Basalt's GPU tests do not pass on Ada.** [Which, and why](docs/rtx-4090.md#tests).
- The other pages in [docs](docs) are Basalt's own. They describe the RTX 50-series version.

## Contributors

- **[antoinewakim](https://github.com/antoinewakim)**: author and maintainer.
- **[Claude](https://github.com/claude)** (Anthropic): contributor; wrote the Ada port's code through Claude Code.

## Credits

Nearly all of this is other people's work:

- **[Basalt](https://github.com/jesdga95/basalt)** by Jesús Gulfo and contributors (MIT): the engine. If you like it,
  [support its author](https://github.com/sponsors/jesdga95).
- **[Strata](https://github.com/Niko1221/Strata)** (MIT): the project Basalt forks.
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Ian Ranson and contributors, Apache-2.0) and
  **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT): kernels and formats Basalt adapts.
- **[Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**: the model, under the
  [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE). No model is included here.
- **IST Austria DAS Lab**: the GSQ-RCO quantization ([GSQ](https://arxiv.org/abs/2604.18556), [RCO](https://arxiv.org/abs/2605.00649)).

## License

[MIT](LICENSE), as Basalt. Third-party licenses: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
