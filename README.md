# Basalt-4090

**An unofficial fork of [Basalt](https://github.com/jesdga95/basalt) 0.11.0, by way of
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), tuned for the NVIDIA GeForce RTX 4090.** One 24 GB card and 64 GB of RAM run

- **Qwen3.8-Flash-Next**, a 125B mixture-of-experts model, and
- **Muse Glimmer 1.5 30B**, Meta's dense model,

behind an OpenAI- and Anthropic-compatible API, with a web page to chat in.

Official Basalt targets the RTX 50-series (Blackwell). Basalt-Ada brought it to the 40-series (Ada Lovelace, `sm_89`). This fork rewrites
the parts that hold a 4090 back. It is not affiliated with or endorsed by Basalt, Basalt-Ada, NVIDIA, Qwen or Meta. **Please report
problems with this fork here, not to them.**

| | Status |
|---|---|
| RTX 4090 (24 GB) | **Developed, tuned and tested on this card** |
| Other RTX 40-series cards | **Untested.** Same architecture, so they should run, slower. With less than 16 GB of VRAM expect problems |
| RTX 50-series | Use [official Basalt](https://github.com/jesdga95/basalt) |
| RTX 30-series and older, AMD, Intel | Not supported. [Strata](https://github.com/Niko1221/Strata) supports many of these |
| Qwen3.8-Flash-Next, GSQ-RCO IQ3_XXS | **Tested** |
| Its other IQ packs, IQ3_S among them | Should work, untested as whole packs. A third of the IQ3_XXS pack's layers are IQ3_S already |
| Muse Glimmer 1.5 30B, NVFP4 | **Tested** |
| Qwen4-35B-A3B | Runs on Flash-Next's code; not tuned here |
| Basalt's other models | Not built into this release. Use Basalt-Ada |

## Speed

Both versions ran on the same PC: RTX 4090 (450 W), Ryzen 9 7950X, 64 GB RAM, Windows 11, CUDA 13.5. All figures are tokens per second.
They compare with **Basalt-Ada 0.10.0**. This version is built on 0.11.0, which was not measured, so part of the gain may come from there.

### Qwen3.8-Flash-Next (125B, GSQ-RCO IQ3_XXS)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-flash-next-dark.svg">
  <img alt="Flash-Next before and after: a real chat writes 165 to 194 tokens per second, a new 32K prompt is read at 5,908 to 7,691" src="docs/assets/speed/speed-flash-next-light.svg" width="860">
</picture>

| | Basalt-Ada 0.10.0 | Basalt-4090 | Gain |
|---|---:|---:|---:|
| **Writing** in a real chat, 2K tokens long | 165 | **194** | +17% |
| Writing in a real chat, 90K tokens long | 150 | **177** | +18% |
| Writing, bench: conversation | 160 | **211** | +32% |
| Writing, bench: prose | 148 | **186** | +26% |
| Writing, bench: a long JSON list | 331 | **404** | +22% |
| **Reading** a new prompt of 500 tokens | 907 | **1,068** | +18% |
| Reading a new prompt of 2K | 2,340 | **2,973** | +27% |
| Reading a new prompt of 8K | 5,106 | **6,491** | +27% |
| Reading a new prompt of 32K | 5,908 | **7,691** | +30% |
| Reading a new prompt of 90K | 7,256 | **9,142** | +26% |

**In daily use expect the real-chat rows,** about 175 to 195. They are six different questions one after another, and every new topic needs
other experts on the card. The bench writes one text at a time, so it gains more. In the first minutes after a start it can be slower still.

### Muse Glimmer 1.5 (30B, NVFP4, with its drafter)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-muse-glimmer-dark.svg">
  <img alt="Muse Glimmer before and after: conversation 105 to 170 tokens per second, an 8K prompt is read at 1,863 to 5,111" src="docs/assets/speed/speed-muse-glimmer-light.svg" width="860">
</picture>

| | Basalt-Ada 0.10.0 | Basalt-4090 | Gain |
|---|---:|---:|---:|
| **Writing**, bench: conversation | 105 | **170** | 1.6 times |
| Writing, bench: prose | 73 | **127** | 1.7 times |
| Writing, bench: a long JSON list | 387 | **1,048** | 2.7 times |
| **Reading** a prompt of 512 tokens | 1,365 | **3,570** | 2.6 times |
| Reading a prompt of 2K | 1,716 | **4,515** | 2.6 times |
| Reading a prompt of 8K | 1,863 | **5,111** | 2.7 times |
| Reading a prompt of 32K | 1,810 | **4,858** | 2.7 times |
| Reading a prompt of 64K | 1,682 | **4,355** | 2.6 times |

**1,048 is a best case, not what a chat feels like.** The drafter guesses a long, regular JSON list almost word for word; ordinary conversation runs at
170, and slows to about 125 at 120K tokens of context.

### How it was measured

- Bench rows are medians of three runs of `basalt-bench`. The chat rows are the mean of two rounds at temperature 0.6, the new-prompt rows
  the mean of two texts.
- Writing speed depends on how many of the drafted tokens the text accepts: regular JSON the most, prose the fewest.
- The page's large number is the speed of the last two seconds and jumps with the text. **Average decode** in its Stats tab is the fairer one.
- The bench's repeated Flash-Next prompts, which read faster (9,038 at 64K), every spread, and what was tried without gain:
  [docs/rtx-4090.md](docs/rtx-4090.md).

Flash-Next is ready 28 to 34 seconds after the start, Muse Glimmer after 12.

## Quality

Speed work must not change answers. Both models scored the same texts before and after, word by word:

- **Flash-Next:** replies differ from release 4090.2's by a KLD of 0.0007 (conversation), 0.0013 (prose) and 0.00001 (structured). Nine
  documents after prompts of 1K to 6K tokens move by 0.001 to 0.017 and are predicted equally well; 4090.2 moves as much against itself
  when the CPU and the GPU split its experts another way.
- **Muse Glimmer 1.5:** its new 8-bit prompt path is as close to a full-precision reading as the 4-bit path it replaces (median KLD
  0.0015 against 0.0014), and the new writing path gives the old one's predictions (0.00005).

No weights were made smaller for speed. The method and the limits of these figures: [docs/rtx-4090.md](docs/rtx-4090.md#quality).

## What you need

- **GPU:** RTX 4090 with a current NVIDIA driver (R580 or newer).
- **RAM:** 64 GB for Flash-Next: the engine holds about 30 GB, and what is left free speeds up prompts. 32 GB run it from the SSD, slowly.
  Muse Glimmer fits on the card and needs 16 GB.
- **Disk:** an NVMe SSD with 80 GB for Flash-Next or 18 GB for Muse Glimmer.
- **Windows** 10 (1903+) or 11, x64. Linux should build too, but is untested here.
- **[CUDA Toolkit 13](https://developer.nvidia.com/cuda-downloads).**
- **[Python](https://www.python.org/downloads/) 3.12, 3.13 or 3.14** (or [uv](https://docs.astral.sh/uv/), which brings its own).
- **CPU:** AVX2. AVX-512 is used when present.

## Install

1. **Download** the Windows zip from [Releases](../../releases/latest) and extract it to a short path such as `C:\basalt-4090`.
   (Or [build it](#build-from-source).)
2. **Put a model** in its `models` folder:
   - **Muse Glimmer 1.5 30B**, 18 GB: `Muse-Glimmer-1.5-30B-NVFP4.basalt` from
     [jesdga/Muse-Glimmer-1.5-Basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt).
   - **Qwen3.8-Flash-Next**, ready-made, 88 GB: an IQ pack from
     [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt). Its quantization differs from the one
     measured above. Not the NVFP4 pack: its experts do not fit 64 GB.
   - **Qwen3.8-Flash-Next from a GGUF you have** (from Strata or llama.cpp), the way the measured pack was made. It downloads the draft
     layer, 4.9 GB, and leaves your files as they are. The vision file (`mmproj`) is optional and lets the model see pictures:

     ```bat
     convert-flash-next.bat "D:\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "D:\models\mmproj-Qwen3.8-Flash-Next-BF16.gguf"
     ```
3. **Double-click `start-basalt.bat`.** The first start installs the Python packages (about 100 MB). With several models it asks which one.
   You can also drop a `.basalt` file on it.

When it says `loaded`, open <http://127.0.0.1:8080>. Programs connect to `http://127.0.0.1:8080/v1`. Close the window to stop it.

`start-basalt.bat MODEL.basalt --port 8081` and every other flag of `basalt serve` work too, or put your settings in a
`basalt_config.json` beside it ([configuration](docs/configuration/index.md)).

### If it does not start

| What you see | What to do |
|---|---|
| `The CUDA 13 libraries were not found` | Install the CUDA Toolkit 13 and start again |
| `no kernel image is available` | The card is not an RTX 40-series |
| It runs out of memory | Close other programs, games and engines, or add `--max-context 65536` |
| It is much slower than above | Check that nothing else uses the GPU, and that the start log shows 0% of the experts on `file (SSD)` |
| Something else | Run `bin\basalt.exe doctor`: it names what is missing |

## Build from source

Visual Studio 2022 Build Tools (*Desktop development with C++*) and CUDA 13; CMake and Ninja come with Visual Studio:

```bat
git clone https://github.com/antoinewakim/Basalt-4090 && cd Basalt-4090
build-4090.bat
```

Clone to a short path: a long one breaks the CUDA compiler on Windows. It builds Flash-Next (with Qwen4-35B-A3B) and Muse Glimmer.

## Known limits

- **Tested on one PC.** It adapts to the card's free memory, the RAM, the processor and the PCIe link, but other machines are untried.
- **A new prompt is read slower the first time,** above all in the first quarter minute after a start: Flash-Next looks up 16 rows of a 27 GB
  table for every token, from the SSD until free RAM holds most of it.
- **Some of Basalt's GPU tests do not pass on Ada,** here as in Basalt-Ada. [Which, and why](docs/rtx-4090.md#tests).
- The other pages in [docs](docs) are Basalt's own. They describe the RTX 50-series version, and models this release does not build.

## Contributors

- **[antoinewakim](https://github.com/antoinewakim)**: author and maintainer.
- **[Claude](https://github.com/claude)** (Anthropic): contributor; wrote this fork's code through Claude Code.

## Credits

Nearly all of this is other people's work:

- **[Basalt](https://github.com/jesdga95/basalt)** by Jesús Gulfo and [contributors](https://github.com/jesdga95/basalt/graphs/contributors)
  (MIT): the engine. If you like it, [support its author](https://github.com/sponsors/jesdga95).
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** by [KurrynDev13](https://github.com/KurrynDev13) and contributors (MIT): the
  40-series port this version is built on. [Support its author](https://github.com/sponsors/KurrynDev13).
- **[Strata](https://github.com/Niko1221/Strata)** (MIT): the project Basalt started from.
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Ian Ranson and contributors, Apache-2.0),
  **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) and **[NInfer](https://github.com/Neroued/ninfer)** (Neroued and
  contributors, Apache-2.0): kernels and formats Basalt adapts.
- **[Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** and **[Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)**: the models, each under its
  own license. No model is included here.
- **IST Austria DAS Lab**: the GSQ-RCO quantization ([GSQ](https://arxiv.org/abs/2604.18556), [RCO](https://arxiv.org/abs/2605.00649)).

## License

[MIT](LICENSE), as Basalt. Third-party licenses: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
