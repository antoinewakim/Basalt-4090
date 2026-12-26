# Basalt-4090

**An unofficial fork of [Basalt](https://github.com/jesdga95/basalt) 0.11.0, by way of
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), tuned for the NVIDIA GeForce RTX 4090.** One 24 GB card and 64 GB of RAM run

- **Qwen3.8-Flash-Next**, a 125B mixture-of-experts model,
- **Muse Glimmer 1.5 30B**, Meta's dense model, and
- **Mistral 5 Nano**, a 95B mixture-of-experts model,

behind an OpenAI- and Anthropic-compatible API, with a web page to chat in.

Official Basalt targets the RTX 50-series (Blackwell). Basalt-Ada brought it to the 40-series (Ada Lovelace, `sm_89`). This fork rewrites
the parts that hold a 4090 back. It is not affiliated with or endorsed by Basalt, Basalt-Ada, NVIDIA, Qwen, Meta or Mistral AI. **Please report
problems with this fork here, not to them.**

| | Status |
|---|---|
| RTX 4090 (24 GB) | **Developed, tuned and tested on this card** |
| Other RTX 40-series cards | Use [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada). This fork should run but is untested there, and with 16 GB of VRAM (simulated) its decode is no faster |
| RTX 50-series | Use [official Basalt](https://github.com/jesdga95/basalt) |
| RTX 30-series and older, AMD, Intel | Not supported. [Strata](https://github.com/Niko1221/Strata) supports many of these |
| Qwen3.8-Flash-Next, GSQ-RCO IQ3_XXS | **Tested** |
| Its other IQ packs, IQ3_S among them | Should work, untested as whole packs. A third of the IQ3_XXS pack's layers are IQ3_S already |
| Muse Glimmer 1.5 30B, NVFP4 | **Tested** |
| Mistral 5 Nano Preview, MXFP4 | **Tested** |
| Qwen4-35B-A3B | Should run on Flash-Next's code; not tuned or tested yet. Hopefully next |
| Basalt's other models | Not built into this release. Use Basalt-Ada |

## Speed

RTX 4090, Ryzen 9 7950X, 64 GB RAM, Windows 11. **Basalt-Ada** is the best of its versions 0.10.0 and 0.11.0 for
Flash-Next, its code of 25 December 2026 (`7b1d1064f`) for Muse Glimmer and of 26 December (`9cee10da1`) for Mistral 5 Nano. The later
one took over this fork's Muse Glimmer and Flash-Next prompt kernels, so today's Basalt-Ada is faster on those two than their tables say.

### Qwen3.8-Flash-Next (125B, GSQ-RCO IQ3_XXS, 256K context)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-flash-next-dark.svg">
  <img alt="Flash-Next: a real chat writes at 194 tokens per second against 165, a new 32K prompt is read at 7,691 against 5,908" src="docs/assets/speed/speed-flash-next-light.svg" width="860">
</picture>

| Tokens per second | Basalt-Ada | Basalt-4090 | Gain |
|---|---:|---:|---:|
| **Decode**, real chat, 2K | 165 | **194** | +17% |
| Decode, real chat, 90K | 150 | **177** | +18% |
| Decode, conversation | 167 | **211** | +26% |
| Decode, prose | 165 | **186** | +13% |
| Decode, JSON list | 337 | **404** | +20% |
| **Prefill**, 500 tokens | 907 | **1,068** | +18% |
| Prefill, 2K | 2,340 | **2,973** | +27% |
| Prefill, 8K | 5,108 | **6,491** | +27% |
| Prefill, 32K | 5,908 | **7,691** | +30% |
| Prefill, 90K | 7,256 | **9,142** | +26% |

**In daily use expect about 175 to 195 tokens/s.** The first minutes after a start can be slower.

### Muse Glimmer 1.5 (30B, NVFP4, 128K context, all of it on the card)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-muse-glimmer-dark.svg">
  <img alt="Muse Glimmer: conversation at 168 tokens per second against 164, an 8K prompt is read at 5,066 against 2,785" src="docs/assets/speed/speed-muse-glimmer-light.svg" width="860">
</picture>

| Tokens per second | Basalt-Ada | Basalt-4090 | Gain |
|---|---:|---:|---:|
| **Decode**, real chat | 144 | **152** | +6% |
| Decode, conversation | 164 | **168** | +2% |
| Decode, prose | 119 | **126** | +6% |
| Decode, JSON list | 967 | **1,047** | +8% |
| **Prefill**, 512 tokens | 2,344 | **3,630** | +55% |
| Prefill, 2K | 2,616 | **4,491** | +72% |
| Prefill, 8K | 2,785 | **5,066** | +82% |
| Prefill, 32K | 2,597 | **4,747** | +83% |
| Prefill, 64K | 2,345 | **4,291** | +83% |
| Prefill, 120K | 1,932 | **3,606** | +87% |

**In daily use expect about 130 to 160 tokens/s.** The JSON list is a best case.

### Mistral 5 Nano (95B, MXFP4, 1M context)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed/speed-mistral-5-nano-dark.svg">
  <img alt="Mistral 5 Nano: conversation at 208 tokens per second against 162, a 4K prompt is read at 4,376 against 2,152" src="docs/assets/speed/speed-mistral-5-nano-light.svg" width="860">
</picture>

| Tokens per second | Basalt-Ada | Basalt-4090 | Gain |
|---|---:|---:|---:|
| **Decode**, conversation | 162 | **208** | +28% |
| Decode, prose | 164 | **219** | +34% |
| Decode, JSON list | 533 | **1,083** | +103% |
| **Prefill**, 1K tokens | 549 | **1,688** | +207% |
| Prefill, 4K | 2,152 | **4,376** | +103% |
| Prefill, 8K | 4,015 | **6,101** | +52% |
| Prefill, 16K | 6,872 | **8,891** | +29% |
| Prefill, 64K | 8,216 | **10,065** | +23% |

Single replies, two rounds, measured with a 128K context; the 1M one writes as fast. The JSON list is a best case. The start file gives it
its whole context of **1 million tokens**, and a long chat stays quick (one text each, every one of 8 facts hidden in it found):

| Text | First word | Read at | Writes at |
|---|---:|---:|---:|
| 120K tokens | 12 s | 10,190 tokens/s | 190 tokens/s |
| 252K | 26 s | 9,780 | 192 |
| 504K | 59 s | 8,540 | 181 |
| 1,009K | 190 s | 5,310 | 149 |

### Screenshots

Taken after the replies, not at a peak: six ordinary questions and one 30K-token text.

Flash-Next, 193 tokens/s on average:

<img alt="The Basalt-4090 page with Flash-Next: average decode 193.4 tokens per second over seven requests, last prompt 32,269 tokens in 5.29 seconds" src="docs/assets/speed/page-flash-next.webp" width="860">

Muse Glimmer, 133 tokens/s on average:

<img alt="The Basalt-4090 page with Muse Glimmer: average decode 133.3 tokens per second over seven requests, last prompt 30,377 tokens in 6.12 seconds" src="docs/assets/speed/page-muse-glimmer.webp" width="860">

How it was measured, every run and each Basalt-Ada version: [docs/rtx-4090.md](docs/rtx-4090.md#measured).

## Quality

Speed work must not change answers. The models scored the same texts, word by word:

- **Flash-Next:** replies differ from release 4090.2's by a KLD of 0.0007 (conversation), 0.0013 (prose) and 0.00001 (structured). Nine
  documents after prompts of 1K to 6K tokens move by 0.001 to 0.017 and are predicted equally well; 4090.2 moves as much against itself
  when the CPU and the GPU split its experts another way.
- **Muse Glimmer 1.5:** its new 8-bit prompt path is as close to a full-precision reading as the 4-bit path it replaces (median KLD
  0.0015 against 0.0014), and the new writing path gives the old one's predictions (0.00005).

- **Mistral 5 Nano:** what it predicts after a prompt is as close to reading that prompt word by word as in Basalt-Ada (KLD 0.090 against
  0.100; two such word by word readings differ by 0.095). Every fact hidden in texts of 5K to 1,009K tokens was found.

The figures for the first two compare release 4090.3 with what came before it. This version answers like 4090.3: on ten documents Flash-Next
differs from it by a KLD of 0.012, as much as 4090.3 from itself (0.011), and Muse Glimmer's predictions are the same to the last digit.

No weights were made smaller for speed. The method and the limits of these figures: [docs/rtx-4090.md](docs/rtx-4090.md#quality).

## What you need

- **GPU:** RTX 4090 with a current NVIDIA driver (R580 or newer).
- **RAM:** 64 GB for Flash-Next. With 32 GB it reads part of the model from the SSD: about 84 tokens/s in a chat instead of 193, and much
  slower prefill (simulated on the test PC). Muse Glimmer fits on the card; 16 GB should do. Mistral 5 Nano needs 64 GB with about 51 GB
  of it free when it starts: close other programs first, or it runs much slower.
- **Disk:** an NVMe SSD with 80 GB for Flash-Next, 60 GB for Mistral 5 Nano or 18 GB for Muse Glimmer.
- **Windows** 10 (1903+) or 11, x64. Linux should build too, but is untested here.
- **[CUDA Toolkit 13](https://developer.nvidia.com/cuda-downloads).**
- **[Python](https://www.python.org/downloads/) 3.12, 3.13 or 3.14** (or [uv](https://docs.astral.sh/uv/), which brings its own).
- **CPU:** AVX2. AVX-512 is used when present.

## Install

1. **Download** the Windows zip from [Releases](../../releases/latest) and extract it to a short path such as `C:\basalt-4090`.
   (Or [build it](#build-from-source).)
2. **Put a model** in its `models` folder, or keep your models elsewhere: the start file asks for the folder when there is none in `models`.
   - **Muse Glimmer 1.5 30B**, 18 GB: `Muse-Glimmer-1.5-30B-NVFP4.basalt` from
     [jesdga/Muse-Glimmer-1.5-Basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt).
   - **Mistral 5 Nano Preview**, 59 GB: `Mistral-5-Nano-Preview-MXFP4.basalt` from
     [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt).
   - **Qwen3.8-Flash-Next**, ready-made, 88 GB: an IQ pack from
     [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt). Its quantization differs from the one
     measured above. Not the NVFP4 pack: its experts do not fit 64 GB.
   - **Qwen3.8-Flash-Next from a GGUF you have** (from Strata or llama.cpp), the way the measured pack was made. It downloads the draft
     layer, 4.9 GB, and leaves your files as they are. The vision file (`mmproj`) is optional and lets the model see pictures:

     ```bat
     convert-flash-next.bat "D:\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "D:\models\mmproj-Qwen3.8-Flash-Next-BF16.gguf"
     ```
3. **Double-click `start-basalt.bat`** and pick a model. The first start installs the Python packages (about 100 MB). You can also drop a
   `.basalt` file on it.

When it says `loaded`, open <http://127.0.0.1:8080>. Programs connect to `http://127.0.0.1:8080/v1`. Close the window to stop it.

### Settings

`start-basalt.bat` picks settings for your model and keeps them in `settings\MODEL.json`. To change them, click the **cogwheel** on Basalt's
page (or open the file in Notepad), save, close Basalt and start it again. Delete the file to get the automatic settings back.
Mistral 5 Nano reads its image encoder from the SSD when you send a picture, about one to two seconds, so pictures cost its chats no RAM.

**Fewer refusals (Flash-Next, optional):** if you have a control vector made for it (a small `.gguf`), put it beside the model. The start
file then lists the model a second time, right below itself, as "abliterated". The vector is not part of this download.

Flags win over the file: `start-basalt.bat MODEL.basalt --port 8081`. All settings: [configuration](docs/configuration/index.md).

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

Clone to a short path: a long one breaks the CUDA compiler on Windows. It builds Flash-Next (with Qwen4-35B-A3B), Muse Glimmer and Mistral 5 Nano.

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
