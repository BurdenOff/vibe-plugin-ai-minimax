/**
 * CLI mode against a fake `mmx` placed first on PATH: the API key must reach
 * mmx only through the profile's config file, never through argv or the
 * environment, and the prompt goes in on stdin.
 */
import { afterAll, beforeAll, describe, expect, it } from "bun:test";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { HostServices } from "@vibecontrols/plugin-sdk";
import { createPlugin } from "../index.js";

const FAKE = `#!/bin/sh
if [ "$1" = "--version" ]; then echo "1.0.31-fake"; exit 0; fi
case "$*" in *synth-key*) echo "key on argv" >&2; exit 9 ;; esac
if [ -n "$MINIMAX_API_KEY" ]; then echo "key in env" >&2; exit 8; fi
model=""
while [ $# -gt 0 ]; do
  case "$1" in --model) model="$2"; shift 2 ;; *) shift ;; esac
done
if [ "$model" = "broken" ]; then echo "model not supported" >&2; exit 4; fi
echo "Detecting region... done"
printf 'model=%s config=%s stdin=%s' "$model" "$(cat "$MMX_CONFIG_DIR/config.json" | tr -d ' \\n')" "$(cat)"
`;

function hostServices(apiKey?: string): HostServices {
  return {
    logger: { info() {}, warn() {}, error() {}, debug() {} },
    getConfig(key: string) {
      if (key === "MINIMAX_API_KEY") return Promise.resolve(apiKey);
      return Promise.resolve(undefined);
    },
  } as unknown as HostServices;
}

interface ModeSwitch {
  setMode(mode: "sdk" | "cli"): void;
  getMode(): "sdk" | "cli";
}

describe.skipIf(process.platform === "win32")(
  "Minimax CLI mode (fake mmx)",
  () => {
    let dir = "";
    let savedPath: string | undefined;
    let savedKey: string | undefined;

    beforeAll(() => {
      dir = mkdtempSync(join(tmpdir(), "vibe-minimax-cli-"));
      const bin = join(dir, "mmx");
      writeFileSync(bin, FAKE);
      chmodSync(bin, 0o755);
      savedPath = process.env.PATH;
      process.env.PATH = `${dir}:${savedPath ?? ""}`;
      savedKey = process.env["MINIMAX_API_KEY"];
      delete process.env["MINIMAX_API_KEY"];
    });

    afterAll(() => {
      process.env.PATH = savedPath;
      if (savedKey === undefined) delete process.env["MINIMAX_API_KEY"];
      else process.env["MINIMAX_API_KEY"] = savedKey;
      rmSync(dir, { recursive: true, force: true });
    });

    async function start(apiKey?: string, name = "cli") {
      const plugin = createPlugin({ name, dataDir: join(dir, name) });
      const hs = hostServices(apiKey);
      await plugin.onServerStart?.({}, hs);
      const ai = plugin.providers!.ai!;
      (ai as unknown as ModeSwitch).setMode("cli");
      return { plugin, hs, ai };
    }

    it("sends the prompt on stdin and the key only through the profile's config file", async () => {
      const { plugin, hs, ai } = await start("synth-key-a");
      const session = await ai.createSession({
        name: "cli",
        agentType: "minimax",
        systemPrompt: "Be brief.",
        workingDirectory: dir,
      });
      const reply = await ai.sendPrompt(session.id, "user:hello");
      expect(reply.content).not.toContain("Detecting region");
      expect(reply.content).toContain("model=MiniMax-M4");
      expect(reply.content).toContain('"api_key":"synth-key-a"');
      expect(reply.content).toContain(
        'stdin=[{"role":"system","content":"Be brief."},{"role":"user","content":"user:hello"}]',
      );
      await plugin.onServerStop?.(hs);
    });

    it("still keeps the key out of argv and env when the agent has MINIMAX_API_KEY set", async () => {
      process.env["MINIMAX_API_KEY"] = "synth-key-env";
      try {
        const { plugin, hs, ai } = await start(undefined, "env");
        const session = await ai.createSession({
          name: "env",
          agentType: "minimax",
          model: "MiniMax-M3",
          workingDirectory: dir,
        });
        const reply = await ai.sendPrompt(session.id, "hi");
        expect(reply.content).toContain('"api_key":"synth-key-env"');
        expect(reply.content).toContain("model=MiniMax-M3");
        await plugin.onServerStop?.(hs);
      } finally {
        delete process.env["MINIMAX_API_KEY"];
      }
    });

    it("streams the CLI reply as one text chunk followed by done", async () => {
      const { plugin, hs, ai } = await start("synth-key-a", "stream");
      const session = await ai.createSession({
        name: "stream",
        agentType: "minimax",
        workingDirectory: dir,
      });
      const chunks: { type: string; content: string }[] = [];
      await ai.streamPrompt!(session.id, "hi", undefined, (c) =>
        chunks.push(c),
      );
      expect(chunks.map((c) => c.type)).toEqual(["text", "done"]);
      await plugin.onServerStop?.(hs);
    });

    it("explains what to do when no key is configured", async () => {
      const { plugin, hs, ai } = await start(undefined, "nokey");
      const session = await ai.createSession({
        name: "nokey",
        agentType: "minimax",
        workingDirectory: dir,
      });
      await expect(ai.sendPrompt(session.id, "hi")).rejects.toThrow(
        /MINIMAX_API_KEY is required for CLI mode/,
      );
      await plugin.onServerStop?.(hs);
    });

    it("reports a CLI failure with its own error text", async () => {
      const { plugin, hs, ai } = await start("synth-key-a", "broken");
      const session = await ai.createSession({
        name: "broken",
        agentType: "minimax",
        model: "broken",
        workingDirectory: dir,
      });
      await expect(ai.sendPrompt(session.id, "x")).rejects.toThrow(
        /exited with code 4: model not supported/,
      );
      await plugin.onServerStop?.(hs);
    });

    it("reports the CLI version in the health check and prerequisite routes", async () => {
      const { plugin, hs, ai } = await start("synth-key-a", "health");
      const health = await ai.healthCheck();
      expect(health.ok).toBe(true);
      expect(health.message).toContain("1.0.31-fake");
      const routes = plugin.createRoutes?.() as unknown as {
        handle(req: Request): Promise<Response>;
      };
      const status = (await (
        await routes.handle(new Request("http://localhost/prereqs/status"))
      ).json()) as { satisfied: boolean };
      expect(status.satisfied).toBe(true);
      const install = (await (
        await routes.handle(
          new Request("http://localhost/prereqs/install", { method: "POST" }),
        )
      ).json()) as { ok: boolean };
      expect(install.ok).toBe(true);
      await plugin.onServerStop?.(hs);
    });
  },
);
