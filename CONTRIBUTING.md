# Contributing to Basalt-4090

Basalt-4090 makes [Basalt](https://github.com/jesdga95/basalt) fast on one card, the RTX 4090 (`sm_89`), without changing the answers. It is
built on [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada).

## Where a change belongs

- **Here:** anything that makes a model faster, better or easier to use on an RTX 4090 under Windows, and problems with this fork.
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada):** other 40-series cards, several cards, Linux.
- **[Basalt](https://github.com/jesdga95/basalt):** 50-series cards, new models.

## Reports

Open an [issue](https://github.com/antoinewakim/Basalt-4090/issues) with the release or commit, the model file's name, the command or settings,
and the engine's log. Look through a log before you post it: it can hold folder names and parts of your prompts.

Speed reports from other PCs with a 4090 are welcome: say the CPU, the RAM and the power limit.

## Pull requests

- One topic per pull request: what changes, why, and what you measured.
- **Speed:** numbers before and after, from the same PC and model, run in turns (before, after, after, before) with `basalt-bench`.
- **Kernels:** a test against the kernel they replace, or against double precision.
- **Changed results:** a KLD on real texts, beside what the old version differs from itself. Speed does not pay for worse answers.
- **No model gets worse for another.** Check Flash-Next, Mistral 5 Nano and Muse Glimmer when shared code changes.
- Few settings: a change that wins becomes the default, one that does not win stays out.
- Engine code stays free of operating system calls outside `src/platform` ([platforms](docs/platforms.md)), and its log lines go through
  `include/basalt/log.hpp`.

Building and testing: [README](README.md#build-from-source) and [docs/rtx-4090.md](docs/rtx-4090.md#building).

## License

MIT, as Basalt. By contributing you agree that your work is licensed under the same terms. See `LICENSE` and `THIRD_PARTY_LICENSES`.
