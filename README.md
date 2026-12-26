# Basalt-4090

**An unofficial fork of [Basalt](https://github.com/jesdga95/basalt) 0.11.0, by way of
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), tuned for one card: the NVIDIA GeForce RTX 4090.** With 24 GB of VRAM and 64 GB
of RAM it runs

- **Qwen3.8-Flash-Next**, a 125B mixture-of-experts model,
- **Mistral 5 Nano**, a 95B mixture-of-experts model with a context of 1 million tokens, and
- **Muse Glimmer 1.5 30B**, Meta's dense model,

behind an OpenAI- and Anthropic-compatible API, with a web page to chat in. All three read pictures.

<img alt="The Basalt-4090 page with Mistral 5 Nano: 390.7 tokens per second at that moment, 216.6 on average over 35 requests, in a chat of 107,040 tokens" src="docs/assets/speed/page-mistral-5-nano.webp" width="860">

*Mistral 5 Nano in daily use: 216.6 tokens/s on average over 35 requests, the last of them in a chat of 107,000 tokens.*

It is not affiliated with or endorsed by Basalt, Basalt-Ada, NVIDIA, Qwen, Meta or Mistral AI. **Please report problems with this fork
here, not to them.**

## Speed

Tokens per second on an RTX 4090 with a Ryzen 9 7950X, 64 GB RAM and Windows 11. Decode is writing, prefill is reading a new prompt.

### Mistral 5 Nano (95B, MXFP4, 1M context)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-mistral-5-nano-dark.svg">
  <img alt="Mistral 5 Nano in tokens per second. Decode: conversation 205, prose 212, a long JSON list 998. Prefill: 1K tokens 1,628, 4K 4,495, 8K 6,308, 16K 9,090, 64K 10,661" src="docs/assets/speed/speed-mistral-5-nano-light.svg" width="860">
</picture>

A long chat stays quick. Eight facts were hidden in each of these texts, and all were found:

| Text | First word | Prefill | Decode | Facts found |
|---|---:|---:|---:|---:|
| 120K tokens | 12 s | 10,130 | 195 | 8 of 8 |
| 254K | 26 s | 9,740 | 217 | 8 of 8 |
| 509K | 60 s | 8,560 | 191 | 8 of 8 |
| 1,019K | 204 s | 5,000 | 161 | 8 of 8 |

### Qwen3.8-Flash-Next (125B, GSQ-RCO IQ3_XXS, 256K context)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-flash-next-dark.svg">
  <img alt="Flash-Next in tokens per second. Decode: real chat 194 at 2K and 177 at 90K, conversation 211, prose 186, a long JSON list 404. Prefill: 500 tokens 1,068, 2K 2,973, 8K 6,491, 32K 7,691, 90K 9,142" src="docs/assets/speed/speed-flash-next-light.svg" width="860">
</picture>

In daily use expect about 175 to 195 tokens/s. The first minutes after a start can be slower.

### Muse Glimmer 1.5 (30B, NVFP4, 128K context)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-muse-glimmer-dark.svg">
  <img alt="Muse Glimmer in tokens per second. Decode: real chat 152, conversation 168, prose 126, a long JSON list 1,047. Prefill: 512 tokens 3,630, 2K 4,491, 8K 5,066, 32K 4,747, 64K 4,291, 120K 3,606" src="docs/assets/speed/speed-muse-glimmer-light.svg" width="860">
</picture>

In daily use expect about 130 to 160 tokens/s. All of it fits on the card.

The JSON lists are a best case: the engine guesses most of such text ahead. Flash-Next and Muse Glimmer were measured with release 4090.3;
checked again, this version is as fast. Every run and the method: [docs/rtx-4090.md](docs/rtx-4090.md#measured).

## Quality

Speed work must not change answers, and no weights were made smaller for it. The models scored the same texts word by word. KLD measures how
far two predictions are apart; 0 is identical.

| Model | Compared | KLD | Noise of the test itself |
|---|---|---:|---:|
| Flash-Next | this version with 4090.3's kernels, ten documents | 0.012 | 0.011 |
| Mistral 5 Nano | a prompt read at once with the same prompt read word by word | 0.090 | 0.095 |
| Muse Glimmer | this version with a full-precision reading, 24 chats | 0.0095 (4090.3: 0.0092) | ± 0.0004 |

How it was done, and the comparisons with earlier versions: [docs/rtx-4090.md](docs/rtx-4090.md#quality).

## What works

| | Status |
|---|---|
| RTX 4090 (24 GB) | **Developed, tuned and tested on this card** |
| Qwen3.8-Flash-Next, GSQ-RCO IQ3_XXS | **Tested** |
| Its other IQ packs, IQ3_S among them | Should work, untested as whole packs. A third of the IQ3_XXS pack's layers are IQ3_S already |
| Mistral 5 Nano Preview, MXFP4 | **Tested** |
| Muse Glimmer 1.5 30B, NVFP4 | **Tested** |
| Qwen4-35B-A3B | Runs on Flash-Next's code; not tuned yet. Hopefully next |
| Basalt's other models, other RTX 40-series cards | Use [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) |
| RTX 50-series | Use [official Basalt](https://github.com/jesdga95/basalt) |
| RTX 30-series and older, AMD, Intel | Not supported. [Strata](https://github.com/Niko1221/Strata) supports many of these |

## What you need

- **GPU:** RTX 4090 with a current NVIDIA driver (R580 or newer).
- **RAM and disk** (an NVMe SSD):

  | Model | RAM | Disk |
  |---|---|---:|
  | Mistral 5 Nano | 64 GB, about 47 GB of it free at the start. With less free it runs much slower | 59 GB |
  | Flash-Next | 64 GB. With 32 GB a long prompt takes 10 seconds and more | 80 to 88 GB |
  | Muse Glimmer | 16 GB should do | 18 GB |
- **Windows** 10 (1903+) or 11, x64. Linux should build too, but is untested here.
- **[CUDA Toolkit 13](https://developer.nvidia.com/cuda-downloads).**
- **[Python](https://www.python.org/downloads/) 3.12, 3.13 or 3.14** (or [uv](https://docs.astral.sh/uv/), which brings its own).
- **CPU:** AVX2. AVX-512 is used when present.

## Install

1. **Download** the Windows zip from [Releases](../../releases/latest) and extract it to a short path such as `C:\basalt-4090`.
   (Or [build it](#build-from-source).) Mistral 5 Nano needs release 4090.4 or newer.
2. **Get a model:**
   - **Mistral 5 Nano Preview**, 59 GB: `Mistral-5-Nano-Preview-MXFP4.basalt` from
     [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt).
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
3. **Double-click `start-basalt.bat`** and pick the model. The first start installs the Python packages (about 100 MB). Models in the
   `models` folder beside it are found; otherwise it asks once where yours are. You can also drop a `.basalt` file on it.

When it says `loaded`, open <http://127.0.0.1:8080>. Programs connect to `http://127.0.0.1:8080/v1`. Close the window to stop it.

### Settings

`start-basalt.bat` picks settings for your model and keeps them in `settings\MODEL.json`. To change them, click the **cogwheel** on Basalt's
page (or open the file in Notepad), save, close Basalt and start it again. Delete the file to get the automatic settings back.

**Fewer refusals (Flash-Next, optional):** if you have a control vector made for it (a small `.gguf`), put it beside the model. The start
file then lists the model a second time, right below itself, as "abliterated". The vector is not part of this download.

Flags win over the file: `start-basalt.bat MODEL.basalt --port 8081`. All settings: [configuration](docs/configuration/index.md).

### If it does not start

| What you see | What to do |
|---|---|
| `The CUDA 13 libraries were not found` | Install the CUDA Toolkit 13 and start again |
| `no kernel image is available` | The card is not an RTX 40-series |
| It runs out of memory | Close other programs, games and engines, or add `--max-context 65536` |
| It is much slower than above | Check that nothing else uses the GPU or most of the RAM, and that the start log shows 0% of the experts on `file (SSD)` |
| Something else | Run `bin\basalt.exe doctor`: it names what is missing |

## What this fork changes

The short version; each with its measured effect in [docs/rtx-4090.md](docs/rtx-4090.md#what-changed).

- **Prompts on the INT8 tensor cores.** The 4090 lacks the 50-series' FP4 and FP8 cores, and its FP16 with FP32 sums is four times slower than
  INT8. Muse Glimmer's and Mistral's prompt products run as INT8 with exact sums, Flash-Next's dense ones with FP16 sums.
- **Experts between card, RAM and CPU.** The card's cache keeps learning also where Windows does not let RAM be pinned, short prompts share
  their experts between CPU and PCIe so that both finish together, and the answer starts before the cache is refilled. Mistral's most used
  experts live on the card alone, which leaves 3.6 GB more RAM to other programs.
- **Room for other programs.** Mistral counts what your browser and desktop already hold on the card, and gives some back when they grow.
- **Decode kernels bound by the card's memory,** not by its cores, and drafts kept only while they pay.
- **Flash-Next's n-gram table** in the RAM no program uses, **Mistral's image encoder** streamed from the SSD only while it reads a picture.

## Build from source

Visual Studio 2022 Build Tools (*Desktop development with C++*) and CUDA 13; CMake and Ninja come with Visual Studio:

```bat
git clone https://github.com/antoinewakim/Basalt-4090 && cd Basalt-4090
build-4090.bat
```

Clone to a short path: a long one breaks the CUDA compiler on Windows. It builds the models above.

## Known limits

- **Tested on one PC.** It adapts to the card's free memory, the RAM, the processor and the PCIe link, but other machines are untried.
- **Loading a big model can freeze the desktop for a moment,** while tens of gigabytes of RAM are filled and pinned.
- **Flash-Next reads a new prompt slower the first time,** above all in the first quarter minute after a start: it looks up 16 rows of a 27 GB
  table for every token, from the SSD until free RAM holds most of it.
- **Some of Basalt's GPU tests do not pass on 40-series cards.** [Which, and why](docs/rtx-4090.md#tests).
- Apart from [rtx-4090.md](docs/rtx-4090.md), the pages in [docs](docs) are Basalt's and Basalt-Ada's own. They also describe other cards, and
  models this release does not build.

## Contributors

- **[antoinewakim](https://github.com/antoinewakim)**: author and maintainer.
- **[Claude](https://github.com/claude)** (Anthropic): contributor; wrote this fork's code through Claude Code.

## Credits

Nearly all of this is other people's work:

- **[Basalt](https://github.com/jesdga95/basalt)** by Jesús Gulfo and [contributors](https://github.com/jesdga95/basalt/graphs/contributors)
  (MIT): the engine. If you like it, [support its author](https://github.com/sponsors/jesdga95).
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** by [KurrynDev13](https://github.com/KurrynDev13) and contributors (MIT): the
  40-series port this version is built on. [Support its author](https://github.com/sponsors/KurrynDev13). Mistral 5 Nano's short prompts
  started from work by Antti Puurula and Jérémy Christillin there.
- **[Strata](https://github.com/Niko1221/Strata)** (MIT): the project Basalt started from.
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Ian Ranson and contributors, Apache-2.0),
  **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) and **[NInfer](https://github.com/Neroued/ninfer)** (Neroued and
  contributors, Apache-2.0): kernels and formats Basalt adapts.
- **[Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**, **[Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** and **Mistral AI**: the models, each under its
  own license. No model is included here.
- **IST Austria DAS Lab**: the GSQ-RCO quantization ([GSQ](https://arxiv.org/abs/2604.18556), [RCO](https://arxiv.org/abs/2605.00649)).

## License

[MIT](LICENSE), as Basalt. Third-party licenses: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
