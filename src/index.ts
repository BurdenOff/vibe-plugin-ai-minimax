/**
 * vibe-plugin-ai-minimax
 *
 * Minimax AI agent provider for VibeControls Agent. Implements the
 * AIAgentProvider interface with dual-mode support:
 * - SDK mode: Uses @anthropic-ai/sdk pointed at the Minimax
 *   Anthropic-compatible endpoint (https://api.minimax.io/anthropic).
 * - CLI mode: Uses the `mmx` CLI from the `mmx-cli` npm package.
 *
 * Mode auto-detection: SDK if MINIMAX_API_KEY is set, CLI if `mmx`
 * binary is found, error if neither is available.
 */

import {
  chmodSync,
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";
import { Elysia } from "elysia";
import type {
  HostServices,
  VibePlugin,
  ProfileContext,
} from "@vibecontrols/plugin-sdk";
import {
  BoundLogger,
  ProviderRegistry,
  TelemetryEmitter,
  createLifecycleHooks,
} from "@vibecontrols/plugin-sdk";

// ── AI Provider Contract Types ──────────────────────────────────────────
// (provider-specific contract — kept inline; not part of the SDK surface)

type ProviderMode = "sdk" | "cli";

interface AIModelInfo {
  id: string;
  name: string;
  provider: string;
  contextWindow: number;
  maxOutputTokens: number;
  supportsVision: boolean;
  supportsStreaming: boolean;
  inputPricePerMToken: number;
  outputPricePerMToken: number;
}

interface AIProviderCapabilities {
  streaming: boolean;
  vision: boolean;
  fileAttachments: boolean;
  toolUse: boolean;
  mcpSupport: boolean;
  voiceMode: boolean;
  cancelSupport: boolean;
  modelListing: boolean;
}

interface AIFileAttachment {
  filename: string;
  mimeType: string;
  content: Buffer | string;
  size: number;
}

type AISessionStatus =
  "active" | "idle" | "processing" | "error" | "terminated";
type AILogType =
  "input" | "output" | "thinking" | "event" | "error" | "metadata";

export type PermissionMode = "plan" | "acceptEdits" | "fullAuto";

interface AISessionConfig {
  name: string;
  agentType: string;
  model?: string;
  maxTokens?: number;
  temperature?: number;
  systemPrompt?: string;
  workingDirectory?: string;
  /** Per-session autonomy level (CLI mode). Default: acceptEdits. */
  permissionMode?: PermissionMode;
  providerConfig?: Record<string, unknown>;
}

/**
 * Map permission mode to minimax CLI flags. `fullAuto` → `--yolo` (auto-approves
 * all tools); all others → no flags (default asks). Defaults to acceptEdits. See
 * the design spec for minimax's binary-autonomy limitation.
 */
export function permissionFlags(mode: PermissionMode | undefined): string[] {
  switch (mode) {
    case "fullAuto":
      return ["--yolo"];
    case "plan":
    case "acceptEdits":
    default:
      return [];
  }
}

interface AISession {
  id: string;
  name: string;
  status: AISessionStatus;
  agentType: string;
  provider: string;
  config: AISessionConfig;
  stats: AIUsageStats;
  createdAt: string;
  updatedAt: string;
}

interface AIContext {
  id: string;
  type: string;
  content: string;
  metadata?: Record<string, unknown>;
}

interface AIResponse {
  content: string;
  model: string;
  inputTokens: number;
  outputTokens: number;
  thinkingSteps?: string[];
  durationMs: number;
  metadata?: Record<string, unknown>;
}

interface AIStreamChunk {
  type: "text" | "thinking" | "error" | "done";
  content: string;
  tokensUsed?: number;
}

interface AILog {
  id: string;
  sessionId: string;
  type: AILogType;
  content: string;
  tokenCount?: number;
  model?: string;
  durationMs?: number;
  agentMetadata?: Record<string, unknown>;
  createdAt: string;
}

interface AILogFilter {
  types?: AILogType[];
  startDate?: string;
  endDate?: string;
  search?: string;
  limit?: number;
  offset?: number;
}

interface AIUsageStats {
  inputTokens: number;
  outputTokens: number;
  requestCount: number;
  estimatedCostUsd: number;
  modelBreakdown?: Record<
    string,
    { inputTokens: number; outputTokens: number; requestCount: number }
  >;
}

interface AIAgentProvider {
  readonly name: string;
  createSession(config: AISessionConfig): Promise<AISession>;
  sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse>;
  streamPrompt?(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse>;
  getSessionLogs(sessionId: string, filter?: AILogFilter): Promise<AILog[]>;
  getUsageStats(sessionId: string): Promise<AIUsageStats>;
  configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void>;
  destroySession(sessionId: string): Promise<void>;
  listSessions(): Promise<AISession[]>;
  getSessionStatus(sessionId: string): Promise<AISessionStatus>;
  healthCheck(): Promise<{ ok: boolean; message?: string }>;
  listModels?(): Promise<AIModelInfo[]>;
  cancelRequest?(sessionId: string): Promise<void>;
  getCapabilities?(): AIProviderCapabilities;
  attachFiles?(sessionId: string, files: AIFileAttachment[]): Promise<void>;
  getMode?(): ProviderMode;
  setMode?(mode: ProviderMode): void;
  getCliLaunchSpec(): {
    binary: string;
    baseArgs?: string[];
    env?: Record<string, string>;
  } | null;
  sdkOneShot(opts: {
    prompt: string;
    model?: string;
    maxTokens?: number;
    extras?: Record<string, unknown>;
  }): Promise<{ text: string; usage?: unknown }>;
}

// Log ingester interface (from ai plugin's service registry)
interface LogIngester {
  append(input: {
    sessionId: string;
    type: AILogType;
    content: string;
    tokenCount?: number;
    model?: string;
    durationMs?: number;
    agentMetadata?: Record<string, unknown>;
  }): unknown;
}

// ── Provider Adapter Interface ──────────────────────────────────────────

interface ProviderAdapter {
  readonly mode: ProviderMode;

  sendPrompt(
    prompt: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }>;

  streamPrompt(
    prompt: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }>;

  healthCheck(): Promise<{ ok: boolean; message?: string }>;
}

// ── Constants ───────────────────────────────────────────────────────────

const PROVIDER_NAME = "minimax";
const CLI_COMMAND = "mmx";
/**
 * Resolve CLI binary path with platform-correct extension.
 * On Windows, Bun.spawn calls CreateProcess directly (no PATHEXT), so a bare
 * name won't find `name.exe`/`name.cmd`. Bun.which searches PATH like the shell.
 */
function platformExeName(base: string): string {
  return process.platform === "win32" ? `${base}.exe` : base;
}

function resolveCliBin(): string {
  const found =
    typeof Bun !== "undefined" && typeof Bun.which === "function"
      ? Bun.which(CLI_COMMAND, { PATH: process.env.PATH })
      : null;
  if (found) return found;
  return platformExeName(CLI_COMMAND);
}

const DISPLAY_NAME = "Minimax";
// Anthropic-compatible base URL per
// https://platform.minimax.io/docs/api-reference/text-anthropic-api
const MINIMAX_BASE_URL = "https://api.minimax.io/anthropic";
const DEFAULT_MODEL = "MiniMax-M4";
const DEFAULT_MAX_TOKENS = 8192;
const API_PREFIX = `/api/ai-${PROVIDER_NAME}`;
const SUPPORTED_MODES: ProviderMode[] = ["sdk", "cli"];
// `mmx-cli` per https://platform.minimax.io/docs/token-plan/minimax-cli
const CLI_NPM_PACKAGE = "mmx-cli";

// Models of the Minimax Anthropic-compatible API, as listed on
// https://platform.minimax.io/docs/api-reference/text-anthropic-api on
// 2026-12-24 (all four have a 1M-token context window). maxOutputTokens is the
// cap this plugin requests; thinking tokens count toward it. Vision is off
// because the plugin sends text only. Pricing stays 0 so the agent skips cost
// rollups until the prices are wired from the Minimax billing page.
const MINIMAX_MODELS: AIModelInfo[] = [
  {
    id: "MiniMax-M4",
    name: "MiniMax M4",
    provider: PROVIDER_NAME,
    contextWindow: 1_000_000,
    maxOutputTokens: DEFAULT_MAX_TOKENS,
    supportsVision: false,
    supportsStreaming: true,
    inputPricePerMToken: 0,
    outputPricePerMToken: 0,
  },
  {
    id: "MiniMax-M4-Highspeed",
    name: "MiniMax M4 (highspeed)",
    provider: PROVIDER_NAME,
    contextWindow: 1_000_000,
    maxOutputTokens: DEFAULT_MAX_TOKENS,
    supportsVision: false,
    supportsStreaming: true,
    inputPricePerMToken: 0,
    outputPricePerMToken: 0,
  },
  {
    id: "MiniMax-M3.1-Flash",
    name: "MiniMax M3.1 Flash",
    provider: PROVIDER_NAME,
    contextWindow: 1_000_000,
    maxOutputTokens: DEFAULT_MAX_TOKENS,
    supportsVision: false,
    supportsStreaming: true,
    inputPricePerMToken: 0,
    outputPricePerMToken: 0,
  },
  {
    id: "MiniMax-M3",
    name: "MiniMax M3",
    provider: PROVIDER_NAME,
    contextWindow: 1_000_000,
    maxOutputTokens: DEFAULT_MAX_TOKENS,
    supportsVision: false,
    supportsStreaming: true,
    inputPricePerMToken: 0,
    outputPricePerMToken: 0,
  },
];

// ── SDK Adapter ─────────────────────────────────────────────────────────

/** Anthropic SDK type aliases to avoid importing at module level */
interface AnthropicRequestOptions {
  signal?: AbortSignal;
}

interface AnthropicClient {
  messages: {
    create(
      params: Record<string, unknown>,
      options?: AnthropicRequestOptions,
    ): Promise<AnthropicResponse>;
    stream(
      params: Record<string, unknown>,
      options?: AnthropicRequestOptions,
    ): AnthropicStream;
  };
}

interface AnthropicResponse {
  content: Array<{ type: string; text?: string }>;
  model: string;
  usage: { input_tokens: number; output_tokens: number };
}

interface AnthropicStream {
  on(event: "text", cb: (text: string) => void): AnthropicStream;
  on(event: "error", cb: (err: Error) => void): AnthropicStream;
  finalMessage(): Promise<AnthropicResponse>;
}

type MinimaxAuth = { type: "apiKey"; value: string };
type MinimaxAuthResolver = () => Promise<MinimaxAuth | undefined>;

class MinimaxSdkAdapter implements ProviderAdapter {
  readonly mode: ProviderMode = "sdk";
  private client: AnthropicClient | null = null;
  private resolveAuth: MinimaxAuthResolver;

  constructor(resolveAuth: MinimaxAuthResolver) {
    this.resolveAuth = resolveAuth;
  }

  private async getClient(): Promise<AnthropicClient> {
    if (this.client) return this.client;

    const auth = await this.resolveAuth();
    if (!auth) {
      throw new Error(
        "Minimax SDK auth is not configured. Set MINIMAX_API_KEY, " +
          "or store it in agent config " +
          "(e.g. POST /api/config { key: 'MINIMAX_API_KEY', value: '...' }).",
      );
    }

    let mod: unknown;
    try {
      mod = await import("@anthropic-ai/sdk");
    } catch {
      throw new Error(
        "Failed to load @anthropic-ai/sdk. Install it with: bun add @anthropic-ai/sdk",
      );
    }

    const m = mod as { default?: unknown };
    const Anthropic = (m.default ?? mod) as new (opts: {
      apiKey: string;
      baseURL: string;
    }) => AnthropicClient;
    this.client = new Anthropic({
      apiKey: auth.value,
      baseURL: MINIMAX_BASE_URL,
    });
    return this.client;
  }

  async sendPrompt(
    prompt: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    const client = await this.getClient();
    const startTime = Date.now();
    const model = config.model || DEFAULT_MODEL;

    const params: Record<string, unknown> = {
      model,
      max_tokens: config.maxTokens || DEFAULT_MAX_TOKENS,
      messages: [{ role: "user", content: prompt }],
    };

    if (config.systemPrompt) {
      params["system"] = [{ type: "text", text: config.systemPrompt }];
    }

    const response = (await client.messages.create(
      params,
      signal ? { signal } : undefined,
    )) as AnthropicResponse;
    const durationMs = Date.now() - startTime;

    const content = response.content
      .filter((block) => block.type === "text")
      .map((block) => block.text ?? "")
      .join("");

    return {
      content,
      model: response.model,
      inputTokens: response.usage.input_tokens,
      outputTokens: response.usage.output_tokens,
      durationMs,
      metadata: { provider: PROVIDER_NAME, mode: "sdk" },
    };
  }

  async streamPrompt(
    prompt: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    const client = await this.getClient();
    const startTime = Date.now();
    const model = config.model || DEFAULT_MODEL;

    const params: Record<string, unknown> = {
      model,
      max_tokens: config.maxTokens || DEFAULT_MAX_TOKENS,
      messages: [{ role: "user", content: prompt }],
    };

    if (config.systemPrompt) {
      params["system"] = [{ type: "text", text: config.systemPrompt }];
    }

    const stream = client.messages.stream(
      params,
      signal ? { signal } : undefined,
    );

    stream.on("text", (text: string) => {
      onChunk({ type: "text", content: text });
    });

    stream.on("error", (err: Error) => {
      onChunk({ type: "error", content: err.message });
    });

    const finalMessage = await stream.finalMessage();
    const durationMs = Date.now() - startTime;

    onChunk({ type: "done", content: "" });

    const content = finalMessage.content
      .filter((block) => block.type === "text")
      .map((block) => block.text ?? "")
      .join("");

    return {
      content,
      model: finalMessage.model,
      inputTokens: finalMessage.usage.input_tokens,
      outputTokens: finalMessage.usage.output_tokens,
      durationMs,
      metadata: { provider: PROVIDER_NAME, mode: "sdk" },
    };
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    try {
      await this.getClient();
      return {
        ok: true,
        message: `${DISPLAY_NAME} SDK ready (API key configured, baseURL=${MINIMAX_BASE_URL})`,
      };
    } catch (err) {
      return {
        ok: false,
        message:
          err instanceof Error ? err.message : "SDK initialization failed",
      };
    }
  }
}

// ── CLI Adapter ─────────────────────────────────────────────────────────

/**
 * Store the API key in a per-profile mmx config file (`<dir>/config.json`,
 * the location mmx reads when MMX_CONFIG_DIR is set). mmx's credential order
 * is `--api-key` flag, then a stored OAuth sign-in, then the stored `api_key`;
 * a profile directory holds only the key, so each profile uses its own key and
 * the key never appears on a command line. The directory is 0700 and the file
 * 0600; the file is rewritten only when its content changes.
 */
export function writeMmxConfig(dir: string, apiKey: string): void {
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const file = join(dir, "config.json");
  const content = `${JSON.stringify({ api_key: apiKey, region: "global" }, null, 2)}\n`;
  if (existsSync(file) && readFileSync(file, "utf-8") === content) return;
  writeFileSync(file, content, { mode: 0o600 });
  chmodSync(file, 0o600);
}

class MinimaxCliAdapter implements ProviderAdapter {
  readonly mode: ProviderMode = "cli";
  private readonly resolveApiKey: () => Promise<string | undefined>;
  private readonly configDir: string;

  constructor(
    resolveApiKey: () => Promise<string | undefined>,
    configDir: string,
  ) {
    this.resolveApiKey = resolveApiKey;
    this.configDir = configDir;
  }

  /**
   * Args for `mmx text chat`. The prompt and the system prompt go in on stdin
   * (`--messages-file -`), so neither appears in the process list nor is read
   * as a `role:` prefix, and the API key comes from the profile's own mmx
   * config file (see writeMmxConfig), never from `--api-key`. `--region global`
   * skips the region probe and `--output text` yields the plain answer.
   */
  private buildCliArgs(config: AISessionConfig): string[] {
    const args: string[] = ["text", "chat", "--messages-file", "-"];
    args.push("--model", config.model || DEFAULT_MODEL);
    args.push("--region", "global", "--output", "text");
    return args;
  }

  private buildMessages(config: AISessionConfig, prompt: string): string {
    const messages: Array<{ role: string; content: string }> = [];
    if (config.systemPrompt) {
      messages.push({ role: "system", content: config.systemPrompt });
    }
    messages.push({ role: "user", content: prompt });
    return JSON.stringify(messages);
  }

  private buildEnv(): Record<string, string> {
    const env: Record<string, string> = {};
    for (const [k, v] of Object.entries(process.env)) {
      if (typeof v === "string") env[k] = v;
    }
    env["MMX_CONFIG_DIR"] = this.configDir;
    // mmx does not read the key from the environment; keep it out of the
    // child process entirely.
    delete env["MINIMAX_API_KEY"];
    return env;
  }

  /** Strip the mmx "Detecting region…" status preamble from captured output. */
  private cleanOutput(raw: string): string {
    return raw
      .split("\n")
      .filter((line) => !/^Detecting region/.test(line.trim()))
      .join("\n")
      .trim();
  }

  async sendPrompt(
    prompt: string,
    config: AISessionConfig,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    const startTime = Date.now();
    const apiKey = (await this.resolveApiKey())?.trim();
    if (!apiKey) {
      throw new Error(
        "MINIMAX_API_KEY is required for CLI mode. Set it in the AI provider " +
          "credentials (stored in the agent config).",
      );
    }
    writeMmxConfig(this.configDir, apiKey);
    const args = this.buildCliArgs(config);

    const proc = Bun.spawn([resolveCliBin(), ...args], {
      stdin: new TextEncoder().encode(this.buildMessages(config, prompt)),
      stdout: "pipe",
      stderr: "pipe",
      env: this.buildEnv(),
      cwd: config.workingDirectory || process.cwd(),
      timeout: (config.providerConfig?.["timeoutMs"] as number) || 300_000,
    });

    const stdout = await new Response(proc.stdout).text();
    const stderr = await new Response(proc.stderr).text();
    const exitCode = await proc.exited;
    const durationMs = Date.now() - startTime;

    if (exitCode !== 0 && !stdout) {
      throw new Error(
        `${DISPLAY_NAME} CLI exited with code ${exitCode}: ${stderr}`,
      );
    }

    const content = this.cleanOutput(stdout) || this.cleanOutput(stderr);
    // CLI does not provide real token counts; approximate from character lengths
    const inputTokens = Math.ceil(prompt.length / 4);
    const outputTokens = Math.ceil(content.length / 4);
    const model = config.model || DEFAULT_MODEL;

    return {
      content,
      model,
      inputTokens,
      outputTokens,
      durationMs,
      metadata: { exitCode, provider: PROVIDER_NAME, mode: "cli" },
    };
  }

  async streamPrompt(
    prompt: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
  ): Promise<{
    content: string;
    model: string;
    inputTokens: number;
    outputTokens: number;
    durationMs: number;
    metadata?: Record<string, unknown>;
  }> {
    // CLI does not support true streaming; run full prompt then emit chunks
    const result = await this.sendPrompt(prompt, config);
    onChunk({ type: "text", content: result.content });
    onChunk({ type: "done", content: "" });
    return result;
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    try {
      const proc = Bun.spawnSync([resolveCliBin(), "--version"], {
        timeout: 5000,
        stdout: "pipe",
        stderr: "ignore",
      });
      if (proc.exitCode === 0) {
        return {
          ok: true,
          message: `${DISPLAY_NAME} CLI ${proc.stdout.toString().trim()}`,
        };
      }
      return {
        ok: false,
        message: `${DISPLAY_NAME} CLI not available (exit code ${proc.exitCode})`,
      };
    } catch {
      return {
        ok: false,
        message: `${DISPLAY_NAME} CLI not installed or not in PATH`,
      };
    }
  }
}

// ── Provider Implementation ─────────────────────────────────────────────

interface ManagedSession {
  id: string;
  config: AISessionConfig;
  status: AISessionStatus;
  stats: AIUsageStats;
  abortController: AbortController | null;
  files: AIFileAttachment[];
  createdAt: string;
  updatedAt: string;
}

class MinimaxProvider implements AIAgentProvider {
  readonly name = PROVIDER_NAME;
  /** Per-profile mmx config directory (MMX_CONFIG_DIR) for CLI mode. */
  private readonly mmxConfigDir: string;

  constructor(dataDir: string) {
    this.mmxConfigDir = join(dataDir, "mmx");
  }

  private sessions = new Map<string, ManagedSession>();
  private logIngester: LogIngester | null = null;
  private hostServices: HostServices | null = null;
  private logger: BoundLogger | null = null;
  private activeMode: ProviderMode | null = null;
  private adapter: ProviderAdapter | null = null;
  private cachedApiKey: string | undefined;

  setHostServices(hs: HostServices): void {
    this.hostServices = hs;
    this.logger = new BoundLogger(hs.logger, `${PROVIDER_NAME}-provider`);
    const registry = new ProviderRegistry(hs);
    this.logIngester =
      registry.getProvider<LogIngester>("ai", "log-ingester") ?? null;

    // Warm the cache so detectMode() can see DB-stored credentials.
    void Promise.resolve(hs.getConfig?.("MINIMAX_API_KEY"))
      .then((apiKey) => {
        const trimmedApiKey = apiKey?.trim();
        if (trimmedApiKey) this.cachedApiKey = trimmedApiKey;
      })
      .catch(() => {});
  }

  /** Ends every session of this profile; one failing session does not stop the rest. */
  async destroyAllSessions(): Promise<void> {
    await Promise.all(
      Array.from(this.sessions.keys()).map((id) =>
        this.destroySession(id).catch(() => {}),
      ),
    );
  }

  /** Drops every per-profile reference so a stopped profile keeps nothing in memory. */
  dispose(): void {
    this.sessions.clear();
    this.cachedApiKey = undefined;
    this.adapter = null;
    this.activeMode = null;
    this.hostServices = null;
    this.logIngester = null;
    this.logger = null;
  }

  getSupportedModes(): ProviderMode[] {
    return [...SUPPORTED_MODES];
  }

  getDisplayName(): string {
    return DISPLAY_NAME;
  }

  getPrereqApiPrefix(): string {
    return API_PREFIX;
  }

  private async resolveAuth(): Promise<MinimaxAuth | undefined> {
    const envApiKey = process.env["MINIMAX_API_KEY"]?.trim();
    if (envApiKey) return { type: "apiKey", value: envApiKey };

    if (this.cachedApiKey) return { type: "apiKey", value: this.cachedApiKey };

    if (this.hostServices?.getConfig) {
      try {
        const apiKey = (
          await this.hostServices.getConfig("MINIMAX_API_KEY")
        )?.trim();
        if (apiKey) {
          this.cachedApiKey = apiKey;
          return { type: "apiKey", value: apiKey };
        }
      } catch {
        return undefined;
      }
    }
    return undefined;
  }

  // ── Mode Management ──────────────────────────────────────────────────

  getMode(): ProviderMode {
    if (this.activeMode) return this.activeMode;
    return this.detectMode();
  }

  setMode(mode: ProviderMode): void {
    if (!SUPPORTED_MODES.includes(mode)) {
      throw new Error(`${DISPLAY_NAME} does not support ${mode} mode`);
    }
    this.activeMode = mode;
    this.adapter = null; // Force re-creation on next use
    this.log("info", `Mode explicitly set to: ${mode}`);
  }

  private detectMode(): ProviderMode {
    if (process.env["MINIMAX_API_KEY"]?.trim() || this.cachedApiKey) {
      return "sdk";
    }

    try {
      // Cross-platform binary discovery via Bun.which (handles PATHEXT on Windows).
      if (Bun.which(CLI_COMMAND, { PATH: process.env.PATH })) return "cli";
    } catch {
      // CLI not found
    }

    // Default to SDK mode; healthCheck will report the actual failure
    return "sdk";
  }

  private getAdapter(): ProviderAdapter {
    if (this.adapter) return this.adapter;

    const mode = this.getMode();
    this.adapter =
      mode === "sdk"
        ? new MinimaxSdkAdapter(() => this.resolveAuth())
        : new MinimaxCliAdapter(
            async () => (await this.resolveAuth())?.value,
            this.mmxConfigDir,
          );
    this.activeMode = mode;
    this.log("info", `Adapter initialized in ${mode} mode`);
    return this.adapter;
  }

  // ── Session Management ───────────────────────────────────────────────

  async createSession(config: AISessionConfig): Promise<AISession> {
    const id =
      (config.providerConfig?.["sessionId"] as string) || crypto.randomUUID();
    const now = new Date().toISOString();

    // If session already exists in memory, return it
    const existing = this.sessions.get(id);
    if (existing) {
      existing.status = "active";
      existing.updatedAt = now;
      return this.toAISession(existing);
    }

    const session: ManagedSession = {
      id,
      config,
      status: "active",
      stats: {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      },
      abortController: null,
      files: [],
      createdAt: now,
      updatedAt: now,
    };

    this.sessions.set(id, session);
    this.log(
      "info",
      `Session created: ${id} (${config.name}, permissionMode=${config.permissionMode ?? "acceptEdits"})`,
    );

    return this.toAISession(session);
  }

  async sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse> {
    const session = this.getSession(sessionId);
    session.status = "processing";
    session.updatedAt = new Date().toISOString();

    const abortController = new AbortController();
    session.abortController = abortController;

    const fullPrompt = this.buildFullPrompt(prompt, context, session.files);

    this.logIngester?.append({
      sessionId,
      type: "input",
      content: prompt,
    });

    try {
      const adapter = this.getAdapter();
      const result = await adapter.sendPrompt(
        fullPrompt,
        session.config,
        abortController.signal,
      );

      this.updateSessionStats(session, result.inputTokens, result.outputTokens);

      this.logIngester?.append({
        sessionId,
        type: "output",
        content: result.content,
        tokenCount: result.outputTokens,
        model: result.model,
        durationMs: result.durationMs,
      });

      return {
        content: result.content,
        model: result.model,
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        durationMs: result.durationMs,
        metadata: result.metadata,
      };
    } catch (err) {
      session.status = "error";
      session.updatedAt = new Date().toISOString();

      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      this.logIngester?.append({
        sessionId,
        type: "error",
        content: errorMsg,
      });

      throw err;
    } finally {
      session.abortController = null;
    }
  }

  async streamPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse> {
    const session = this.getSession(sessionId);
    session.status = "processing";
    session.updatedAt = new Date().toISOString();

    const abortController = new AbortController();
    session.abortController = abortController;

    const fullPrompt = this.buildFullPrompt(prompt, context, session.files);

    this.logIngester?.append({
      sessionId,
      type: "input",
      content: prompt,
    });

    try {
      const adapter = this.getAdapter();
      const chunkHandler = onChunk ?? ((_c: AIStreamChunk) => {});

      const result = await adapter.streamPrompt(
        fullPrompt,
        session.config,
        chunkHandler,
        abortController.signal,
      );

      this.updateSessionStats(session, result.inputTokens, result.outputTokens);

      this.logIngester?.append({
        sessionId,
        type: "output",
        content: result.content,
        tokenCount: result.outputTokens,
        model: result.model,
        durationMs: result.durationMs,
      });

      return {
        content: result.content,
        model: result.model,
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        durationMs: result.durationMs,
        metadata: result.metadata,
      };
    } catch (err) {
      session.status = "error";
      session.updatedAt = new Date().toISOString();

      const errorMsg = err instanceof Error ? err.message : "Unknown error";
      this.logIngester?.append({
        sessionId,
        type: "error",
        content: errorMsg,
      });

      throw err;
    } finally {
      session.abortController = null;
    }
  }

  // ── Extended Methods ─────────────────────────────────────────────────

  async listModels(): Promise<AIModelInfo[]> {
    return [...MINIMAX_MODELS];
  }

  async cancelRequest(sessionId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);

    if (session.abortController) {
      session.abortController.abort();
      session.abortController = null;
      session.status = "active";
      session.updatedAt = new Date().toISOString();
      this.log("info", `Request cancelled for session: ${sessionId}`);
    }
  }

  getCapabilities(): AIProviderCapabilities {
    const mode = this.getMode();
    return {
      streaming: mode === "sdk",
      vision: false,
      fileAttachments: true,
      toolUse: false,
      mcpSupport: false,
      voiceMode: false,
      cancelSupport: mode === "sdk",
      modelListing: true,
    };
  }

  async attachFiles(
    sessionId: string,
    files: AIFileAttachment[],
  ): Promise<void> {
    const session = this.getSession(sessionId);
    session.files.push(...files);
    session.updatedAt = new Date().toISOString();
    this.log(
      "debug",
      `Attached ${files.length} file(s) to session ${sessionId}`,
    );
  }

  // ── Standard Methods ─────────────────────────────────────────────────

  async getSessionLogs(
    _sessionId: string,
    _filter?: AILogFilter,
  ): Promise<AILog[]> {
    return [];
  }

  async getUsageStats(sessionId: string): Promise<AIUsageStats> {
    const session = this.sessions.get(sessionId);
    return (
      session?.stats ?? {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      }
    );
  }

  async configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void> {
    const session = this.getSession(sessionId);
    Object.assign(session.config, config);
    session.updatedAt = new Date().toISOString();
  }

  async destroySession(sessionId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (session) {
      if (session.abortController) {
        session.abortController.abort();
        session.abortController = null;
      }
      session.status = "terminated";
      session.files = [];
      session.updatedAt = new Date().toISOString();
      this.log("info", `Session terminated: ${sessionId}`);
    }
  }

  async listSessions(): Promise<AISession[]> {
    return Array.from(this.sessions.values()).map((s) => this.toAISession(s));
  }

  async getSessionStatus(sessionId: string): Promise<AISessionStatus> {
    return this.sessions.get(sessionId)?.status ?? "terminated";
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    const adapter = this.getAdapter();
    return adapter.healthCheck();
  }

  // ── `vibe ai run` / `vibe ai sdk` integration ────────────────────────

  getCliLaunchSpec(): {
    binary: string;
    baseArgs?: string[];
    env?: Record<string, string>;
  } | null {
    // `vibe ai run minimax` starts mmx with this profile's config directory,
    // which holds the profile's key; the key itself is never passed on.
    const apiKey = process.env["MINIMAX_API_KEY"]?.trim() || this.cachedApiKey;
    if (apiKey) writeMmxConfig(this.mmxConfigDir, apiKey);
    return { binary: CLI_COMMAND, env: { MMX_CONFIG_DIR: this.mmxConfigDir } };
  }

  async sdkOneShot(opts: {
    prompt: string;
    model?: string;
    maxTokens?: number;
    extras?: Record<string, unknown>;
  }): Promise<{ text: string; usage?: unknown }> {
    const adapter = new MinimaxSdkAdapter(() => this.resolveAuth());
    const config: AISessionConfig = {
      name: "vibe-ai-sdk",
      agentType: PROVIDER_NAME,
      model: opts.model ?? DEFAULT_MODEL,
      maxTokens: opts.maxTokens ?? DEFAULT_MAX_TOKENS,
      providerConfig: opts.extras,
    };
    const result = await adapter.sendPrompt(opts.prompt, config);
    return {
      text: result.content,
      usage: {
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        model: result.model,
        durationMs: result.durationMs,
      },
    };
  }

  // ── Private Helpers ──────────────────────────────────────────────────

  private getSession(sessionId: string): ManagedSession {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    if (session.status === "terminated")
      throw new Error("Session is terminated");
    return session;
  }

  private buildFullPrompt(
    prompt: string,
    context?: AIContext[],
    files?: AIFileAttachment[],
  ): string {
    let fullPrompt = prompt;

    if (context && context.length > 0) {
      const contextStr = context
        .map((c) => `--- Context (${c.type}): ---\n${c.content}`)
        .join("\n\n");
      fullPrompt = `${prompt}\n\n${contextStr}`;
    }

    if (files && files.length > 0) {
      const fileStr = files
        .map((f) => {
          const textContent =
            typeof f.content === "string"
              ? f.content
              : f.content.toString("utf-8");
          return `--- File: ${f.filename} (${f.mimeType}, ${f.size} bytes) ---\n${textContent}`;
        })
        .join("\n\n");
      fullPrompt = `${fullPrompt}\n\n${fileStr}`;
    }

    return fullPrompt;
  }

  private updateSessionStats(
    session: ManagedSession,
    inputTokens: number,
    outputTokens: number,
  ): void {
    const model = session.config.model || DEFAULT_MODEL;
    const modelInfo = MINIMAX_MODELS.find((m) => m.id === model);

    session.stats.inputTokens += inputTokens;
    session.stats.outputTokens += outputTokens;
    session.stats.requestCount += 1;

    if (modelInfo) {
      const cost =
        (inputTokens / 1_000_000) * modelInfo.inputPricePerMToken +
        (outputTokens / 1_000_000) * modelInfo.outputPricePerMToken;
      session.stats.estimatedCostUsd += cost;
    }

    if (!session.stats.modelBreakdown) {
      session.stats.modelBreakdown = {};
    }
    const breakdown = session.stats.modelBreakdown[model] ?? {
      inputTokens: 0,
      outputTokens: 0,
      requestCount: 0,
    };
    breakdown.inputTokens += inputTokens;
    breakdown.outputTokens += outputTokens;
    breakdown.requestCount += 1;
    session.stats.modelBreakdown[model] = breakdown;

    session.status = "active";
    session.updatedAt = new Date().toISOString();
  }

  private toAISession(s: ManagedSession): AISession {
    return {
      id: s.id,
      name: s.config.name,
      status: s.status,
      agentType: s.config.agentType,
      provider: PROVIDER_NAME,
      config: s.config,
      stats: s.stats,
      createdAt: s.createdAt,
      updatedAt: s.updatedAt,
    };
  }

  private log(level: "info" | "error" | "debug", msg: string): void {
    this.logger?.[level](msg);
  }
}

// ── Plugin Export ────────────────────────────────────────────────────────

function getCliVersion(): string | null {
  try {
    const proc = Bun.spawnSync([resolveCliBin(), "--version"], {
      timeout: 5000,
      stdout: "pipe",
      stderr: "ignore",
    });
    if (proc.exitCode === 0) return proc.stdout.toString().trim();
  } catch {
    // Binary not found.
  }
  return null;
}

/**
 * Install a global npm CLI, runtime-resiliently. The agent always ships Bun
 * (it IS a Bun process) but NOT npm/node — the production agent image is Alpine
 * + Bun only — so a hard-coded `npm install -g` silently fails there. We try
 * each available global installer in turn and report the last error.
 */
function installGlobalNpmCli(pkgSpec: string): {
  ok: boolean;
  message: string;
} {
  const candidates: string[][] = [
    ["bun", "install", "-g", pkgSpec],
    ["npm", "install", "-g", pkgSpec],
  ];
  let lastError = "";
  for (const cmd of candidates) {
    const exe = cmd[0]!;
    if (!Bun.which(exe, { PATH: process.env.PATH })) continue;
    try {
      const proc = Bun.spawnSync(cmd, {
        timeout: 180_000,
        stdout: "pipe",
        stderr: "pipe",
      });
      if (proc.exitCode === 0) return { ok: true, message: cmd.join(" ") };
      lastError =
        proc.stderr.toString().trim() || `${exe} exited ${proc.exitCode}`;
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
    }
  }
  return {
    ok: false,
    message:
      lastError ||
      `No global installer (bun/npm) found. Run manually: bun install -g ${pkgSpec}`,
  };
}

function createPrereqsRoutes() {
  return new Elysia({ prefix: "/prereqs" })
    .get("/status", () => {
      const version = getCliVersion();
      return {
        satisfied: Boolean(version),
        missing: version
          ? []
          : [
              {
                name: CLI_COMMAND,
                kind: "binary" as const,
                requiresSudo: false,
                description: `${DISPLAY_NAME} CLI for CLI mode`,
              },
            ],
      };
    })
    .post("/install", () => {
      if (getCliVersion()) {
        return {
          ok: true,
          installed: [CLI_COMMAND],
          pendingSudo: [],
          errors: [],
        };
      }

      const result = installGlobalNpmCli(CLI_NPM_PACKAGE);
      if (result.ok) {
        return {
          ok: true,
          installed: [CLI_COMMAND],
          pendingSudo: [],
          errors: [],
        };
      }
      return {
        ok: false,
        installed: [],
        pendingSudo: [],
        errors: [{ name: CLI_COMMAND, message: result.message }],
      };
    });
}

const PLUGIN_NAME = "minimax";

/** The version in package.json, so `vibe plugin list` shows the released version (BOFF-25807). */
function readPackageVersion(): string {
  try {
    const pkgPath = new URL("../package.json", import.meta.url);
    const parsed = JSON.parse(readFileSync(pkgPath, "utf-8")) as {
      version?: unknown;
    };
    if (typeof parsed.version === "string" && parsed.version.trim()) {
      return parsed.version.trim();
    }
  } catch {
    /* fallback below if package.json is unavailable */
  }
  return "0.0.0";
}

const PLUGIN_VERSION = readPackageVersion();

type MinimaxVibePlugin = VibePlugin & {
  providers?: { ai?: AIAgentProvider };
};

/**
 * One provider per profile: each profile gets its own sessions, cached
 * credentials, adapter and lifecycle, and stopping one profile leaves the
 * others running (BOFF-25808, the same fix as BOFF-17650 for the other
 * providers).
 */
export const createPlugin = (ctx: ProfileContext): MinimaxVibePlugin => {
  const provider = new MinimaxProvider(ctx.dataDir);

  const lifecycle = createLifecycleHooks({
    name: PLUGIN_NAME,
    telemetryEventName: "ai.provider.ready",
    onInit: (hostServices: HostServices) => {
      provider.setHostServices(hostServices);
      new TelemetryEmitter(PLUGIN_NAME, PLUGIN_VERSION, hostServices).emit(
        "ai.provider.ready",
        { provider: PLUGIN_NAME },
      );
    },
    onShutdown: async () => {
      await provider.destroyAllSessions();
      provider.dispose();
    },
  });

  return {
    capabilities: {
      secrets: "read",
      subprocess: true,
      gateway: false,
      telemetry: true,
    },
    name: PLUGIN_NAME,
    version: PLUGIN_VERSION,
    description:
      "Minimax AI agent provider for VibeControls (dual-mode: SDK + CLI)",
    tags: ["provider", "integration"],
    apiPrefix: API_PREFIX,
    prerequisites: [
      {
        name: CLI_COMMAND,
        kind: "binary",
        requiresSudo: false,
      },
    ],
    providers: { ai: provider },
    createRoutes: () => createPrereqsRoutes(),
    onServerStart: lifecycle.onServerStart,
    onServerStop: lifecycle.onServerStop,
  };
};
