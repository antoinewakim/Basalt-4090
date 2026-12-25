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
| Qwen4-35B-A3B | Should run on Flash-Next's code; not tuned or tested yet. Hopefully next |
| Basalt's other models | Not built into this release. Use Basalt-Ada |

## Speed

All three versions ran on the same PC with the same model files: RTX 4090 (450 W), Ryzen 9 7950X, 64 GB RAM, Windows 11, CUDA 13.5.
Charts and gains compare with the faster of the two Basalt-Ada versions; 0.11.0 is the one this fork is built on. Flash-Next's prefill is
of text it has not read before.

### Qwen3.8-Flash-Next (125B, GSQ-RCO IQ3_XXS, 256K context)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-flash-next-dark.svg">
  <img alt="Flash-Next: a real chat writes at 194 tokens per second against 165, a new 32K prompt is read at 7,691 against 5,908" src="docs/assets/speed/speed-flash-next-light.svg" width="860">
</picture>

| Tokens per second | Basalt-Ada 0.10.0 | Basalt-Ada 0.11.0 | Basalt-4090 | Gain |
|---|---:|---:|---:|---:|
| **Decode**, real chat, 2K | 165 | 164 | **194** | +17% |
| Decode, real chat, 90K | 150 | 148 | **177** | +18% |
| Decode, bench, conversation | 160 | 167 | **211** | +26% |
| Decode, bench, prose | 148 | 165 | **186** | +13% |
| Decode, bench, a long JSON list | 331 | 337 | **404** | +20% |
| **Prefill**, 500 tokens | 907 | 879 | **1,068** | +18% |
| Prefill, 2K | 2,340 | 2,267 | **2,973** | +27% |
| Prefill, 8K | 5,106 | 5,108 | **6,491** | +27% |
| Prefill, 32K | 5,908 | 5,838 | **7,691** | +30% |
| Prefill, 90K | 7,256 | 7,251 | **9,142** | +26% |

**In daily use expect the real-chat rows,** about 175 to 195. They are six different questions one after another, and every new topic needs
other experts on the card. The bench writes one text at a time, so it gains more. In the first minutes after a start it can be slower still.

### Muse Glimmer 1.5 (30B, NVFP4, 128K context, all of it on the card)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-muse-glimmer-dark.svg">
  <img alt="Muse Glimmer: conversation at 173 tokens per second against 105, an 8K prompt is read at 5,132 against 1,990" src="docs/assets/speed/speed-muse-glimmer-light.svg" width="860">
</picture>

| Tokens per second | Basalt-Ada 0.10.0 | Basalt-Ada 0.11.0 | Basalt-4090 | Gain |
|---|---:|---:|---:|---:|
| **Decode**, real chat | 91 | - | **153** | 1.7 times |
| Decode, bench, conversation | 105 | 54 | **173** | 1.6 times |
| Decode, bench, prose | 73 | 54 | **130** | 1.8 times |
| Decode, bench, a long JSON list | 387 | 53 | **1,054** | 2.7 times |
| **Prefill**, 512 tokens | 1,381 | 1,723 | **3,484** | 2.0 times |
| Prefill, 2K | 1,717 | 1,933 | **4,543** | 2.4 times |
| Prefill, 8K | 1,861 | 1,990 | **5,132** | 2.6 times |
| Prefill, 32K | 1,809 | 1,900 | **4,881** | 2.6 times |
| Prefill, 64K | 1,682 | 1,754 | **4,372** | 2.5 times |
| Prefill, 120K | 1,464 | 1,518 | **3,673** | 2.4 times |

- **Basalt-Ada 0.11.0 ran without its drafter,** the small model that guesses ahead: with it, the engine stops on this card at the first
  reply (`window gemm: occupancy: invalid argument`). Its decode figures are therefore low; 0.10.0 is the fair comparison there.
- **In daily use expect 130 to 160 on average.** In the real chats a reply ran at 114 (a travel plan) to 308 (code). It gets slower as a
  chat grows: about 125 at 120K tokens in the bench's conversation.
- **1,054 is a best case.** The drafter guesses a long, regular JSON list almost word for word.

### What the page shows

Taken after the last reply, not at a peak: six ordinary questions in one chat, then a documentation text of about 30K tokens to summarize.
**Average decode** at the bottom right is the figure to look at.

Flash-Next, 193 tokens/s on average:

<img alt="The Basalt-4090 page with Flash-Next: average decode 193.4 tokens per second over seven requests, last prompt 32,269 tokens in 5.29 seconds" src="docs/assets/speed/page-flash-next.webp" width="860">

Muse Glimmer, 133 tokens/s on average:

<img alt="The Basalt-4090 page with Muse Glimmer: average decode 133.3 tokens per second over seven requests, last prompt 30,377 tokens in 6.12 seconds" src="docs/assets/speed/page-muse-glimmer.webp" width="860">

### How it was measured

- Bench rows are medians of three runs of `basalt-bench` (one run for Glimmer's 120K prompt). Chat rows are the mean of two rounds of six
  questions at temperature 0.6 (Glimmer 0.7), Flash-Next's prefill rows the mean of two texts.
- Decode speed depends on how many of the drafted tokens the text accepts: regular JSON the most, prose the fewest.
- While a reply runs, the page's large number is the speed of the last two seconds and jumps with the text.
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
