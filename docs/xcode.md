# Xcode

Xcode can use MTPLX as its coding agent, through OpenCode. The model loads by itself when you begin to write in Xcode, so nothing has to run beforehand.

This guide is by [Rastafabisch](https://github.com/Rastafabisch), from [#654](https://github.com/youssofal/MTPLX/issues/654), where you also find a screenshot of the settings.

1. Install [OpenCode](https://opencode.ai) and download the model you want. Then tell OpenCode about MTPLX, once:

   ```bash
   mtplx connect opencode
   ```

2. In Xcode's settings, add an agent with these values:

   | Field | Value |
   |---|---|
   | Name | whatever you like, for example `MTPLX Qwen 3.8 27B` |
   | Executable | `/bin/zsh` |
   | Argument 1 | `-c` |
   | Argument 2 | `/usr/bin/nohup "$HOME/.mtplx/bin/mtplx" quickstart --model "$0" >/dev/null 2>&1 </dev/null & exec /opt/homebrew/bin/opencode acp` |
   | Argument 3 | the model, for example `Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed` |

Argument 2 starts MTPLX in the background with the model from argument 3 and then hands over to OpenCode.

- **Another model:** change argument 3. If MTPLX already runs, it keeps the model it has, and no second one is loaded. Stop it first with `mtplx stop`.
- **Other places:** `$HOME/.mtplx/bin/mtplx` is where the app puts its command. With Homebrew or pip, write what `which mtplx` prints. The same goes for OpenCode and `which opencode`.
- **It does not answer:** write a file in place of the first `/dev/null`, for example `$HOME/mtplx-xcode.log`, and MTPLX's own words are in there.
- **It keeps running** after you close Xcode. `mtplx stop` ends it.
