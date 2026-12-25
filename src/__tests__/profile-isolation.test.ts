import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { HostServices } from "@vibecontrols/plugin-sdk";
import { createPlugin } from "../index.js";

function makeHostServices(apiKey: string): HostServices {
  return {
    logger: { info() {}, warn() {}, error() {}, debug() {} },
    getConfig(key: string) {
      if (key === "MINIMAX_API_KEY") return Promise.resolve(apiKey);
      return Promise.resolve(undefined);
    },
  } as unknown as HostServices;
}

// Private members read through a structural view: the test checks state that
// the provider deliberately does not expose on its public contract.
interface ProviderInternals {
  hostServices?: HostServices | null;
  cachedApiKey?: string;
  getCliLaunchSpec(): { binary: string; env?: Record<string, string> } | null;
}

describe("vibe-plugin-ai-minimax per-profile isolation (BOFF-25808)", () => {
  let savedKey: string | undefined;
  let root = "";

  beforeEach(() => {
    savedKey = process.env["MINIMAX_API_KEY"];
    delete process.env["MINIMAX_API_KEY"];
    root = mkdtempSync(join(tmpdir(), "vibe-minimax-iso-"));
  });

  afterEach(() => {
    if (savedKey === undefined) delete process.env["MINIMAX_API_KEY"];
    else process.env["MINIMAX_API_KEY"] = savedKey;
    rmSync(root, { recursive: true, force: true });
  });

  it("keeps provider instances, keys, mmx config and sessions separate per profile", async () => {
    const dirA = join(root, "a");
    const dirB = join(root, "b");
    const pluginA = createPlugin({ name: "profile-a", dataDir: dirA });
    const pluginB = createPlugin({ name: "profile-b", dataDir: dirB });

    expect(pluginA.providers?.ai).toBeDefined();
    expect(pluginA.providers?.ai).not.toBe(pluginB.providers?.ai);
    expect(pluginA.onServerStart).not.toBe(pluginB.onServerStart);

    const hsA = makeHostServices("synth-key-profile-a");
    const hsB = makeHostServices("synth-key-profile-b");
    await pluginA.onServerStart?.({}, hsA);
    await pluginB.onServerStart?.({}, hsB);
    await new Promise((r) => setTimeout(r, 15));

    const provA = pluginA.providers!.ai! as unknown as ProviderInternals;
    const provB = pluginB.providers!.ai! as unknown as ProviderInternals;
    expect(provA.cachedApiKey).toBe("synth-key-profile-a");
    expect(provB.cachedApiKey).toBe("synth-key-profile-b");

    // `vibe ai run` gets the profile's own mmx config directory, not the key.
    const specA = provA.getCliLaunchSpec();
    const specB = provB.getCliLaunchSpec();
    expect(specA?.env).toEqual({ MMX_CONFIG_DIR: join(dirA, "mmx") });
    expect(specB?.env).toEqual({ MMX_CONFIG_DIR: join(dirB, "mmx") });
    const cfgA = join(dirA, "mmx", "config.json");
    expect(JSON.parse(readFileSync(cfgA, "utf-8"))).toEqual({
      api_key: "synth-key-profile-a",
      region: "global",
    });
    expect(
      JSON.parse(readFileSync(join(dirB, "mmx", "config.json"), "utf-8"))
        .api_key,
    ).toBe("synth-key-profile-b");
    if (process.platform !== "win32") {
      expect(statSync(cfgA).mode & 0o777).toBe(0o600);
      expect(statSync(join(dirA, "mmx")).mode & 0o777).toBe(0o700);
    }

    const sessionA = await pluginA.providers!.ai!.createSession({
      name: "session-a",
      agentType: "minimax",
    });
    const sessionB = await pluginB.providers!.ai!.createSession({
      name: "session-b",
      agentType: "minimax",
    });
    expect(
      (await pluginA.providers!.ai!.listSessions()).map((s) => s.id),
    ).toEqual([sessionA.id]);

    await pluginA.onServerStop?.(hsA);
    expect(await pluginA.providers!.ai!.listSessions()).toHaveLength(0);
    expect(provA.cachedApiKey).toBeUndefined();
    expect(provA.hostServices).toBeNull();
    expect(
      (await pluginB.providers!.ai!.listSessions()).map((s) => s.id),
    ).toEqual([sessionB.id]);
    expect(provB.cachedApiKey).toBe("synth-key-profile-b");

    await pluginB.onServerStop?.(hsB);
    expect(await pluginB.providers!.ai!.listSessions()).toHaveLength(0);
  });
});
