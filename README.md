# @vibecontrols/vibe-plugin-ai-minimax

<!-- VIBECONTROLS_OSS_BODY_START -->

> Minimax CLI + Anthropic-compatible SDK provider.

## Install

```bash
vibe plugin install @vibecontrols/vibe-plugin-ai-minimax
```

Or install the npm package directly into an existing project that hosts the VibeControls agent:

```bash
bun add @vibecontrols/vibe-plugin-ai-minimax
# or
npm install @vibecontrols/vibe-plugin-ai-minimax
```

## How it works

AI **providers** implement the `AIProvider` contract from `@vibecontrols/vibe-plugin-ai` (meta). Once installed and registered, the agent can route prompts, hooks and MCP requests through this provider alongside any others you have configured. The meta plugin handles fan-out, provider selection and capability negotiation.

This package is a **provider** registered against the `@vibecontrols/vibe-plugin-ai` meta plugin. Install the meta plugin first; this provider plugs into it.

## Configure

| Mode          | What you need                                                                                                                                                                                   |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SDK (default) | `MINIMAX_API_KEY` in the agent config (per profile) or the environment. The plugin calls the Minimax Anthropic-compatible API (`https://api.minimax.io/anthropic`) through `@anthropic-ai/sdk`. |
| CLI           | The same key plus the `mmx` command from the `mmx-cli` npm package (the prerequisite route installs it with `bun install -g mmx-cli`).                                                          |

Models: `MiniMax-M4` (default), `MiniMax-M4-Highspeed`, `MiniMax-M3.1-Flash` and `MiniMax-M3`, the models Minimax lists for its Anthropic-compatible API.

In CLI mode the key never appears on a command line: the plugin writes it to a private mmx config file in the profile's data folder (`<profile data>/mmx/config.json`, readable only by you) and starts `mmx` with `MMX_CONFIG_DIR` pointing there. The prompt goes to `mmx` on standard input. Each agent profile keeps its own key, sessions and settings.

## Upstream

- **MiniMax** — <https://www.minimax.io/>

## More

- npm: <https://www.npmjs.com/package/@vibecontrols/vibe-plugin-ai-minimax>
- Source: <https://github.com/BurdenOff/vibe-plugin-ai-minimax>
- Plugin contract / SDK: <https://github.com/BurdenOff/vibecontrols-plugin-sdk>
- Plugin catalogue: <https://vibecontrols.com/plugins/ai-minimax>

<!-- VIBECONTROLS_OSS_BODY_END -->

<!-- VIBECONTROLS_OSS_FOOTER_START -->

---

## About VibeControls

**VibeControls** is the agentic engineering mission control for AI-native teams. Vibe-plugins extend the VibeControls agent with new providers, tools, sessions, tunnels, storage backends, and security stages.

- Website: <https://vibecontrols.com>
- Documentation: <https://docs.vibecontrols.com>
- Plugin SDK: <https://github.com/BurdenOff/vibecontrols-plugin-sdk>
- All plugins: <https://github.com/BurdenOff?q=vibe-plugin-&type=all>

## Credits

This plugin builds on the following upstream open-source projects. All trademarks and copyrights remain with their respective owners.

- **MiniMax** — <https://www.minimax.io/>

## License

Released under the [MIT License](./LICENSE).

Copyright (c) 2026 Burdenoff Consultancy Services Private Limited, Algoshred Technologies Private Limited, and all its sister companies.

Maintainer: **Vignesh T.V** — <https://github.com/tvvignesh>

**Note**: this plugin is open source under MIT. The `@vibecontrols/agent` runtime that loads and orchestrates plugins is **closed source** and proprietary to Burdenoff Consultancy Services Pvt. Ltd. If you want a fully self-hostable agent, please open an issue or contact the maintainer.

<!-- VIBECONTROLS_OSS_FOOTER_END -->
