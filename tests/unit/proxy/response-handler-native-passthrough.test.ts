import { beforeEach, describe, expect, test, vi } from "vitest";
import { resolveEndpointPolicy } from "@/app/v1/_lib/proxy/endpoint-policy";
import { ProxySession } from "@/app/v1/_lib/proxy/session";
import type { Provider } from "@/types/provider";

const asyncTasks: Promise<void>[] = [];

const protocolTranslationMocks = vi.hoisted(() => ({
  translateNonStreamResponseBody: vi.fn((_: string, __: string, body: string) => body),
  createTranslatedResponseStream: vi.fn((_a: string, _b: string, response: Response) => response.body!),
}));

vi.mock("@/app/v1/_lib/proxy/protocol-translation", () => ({
  translateNonStreamResponseBody: protocolTranslationMocks.translateNonStreamResponseBody,
  createTranslatedResponseStream: protocolTranslationMocks.createTranslatedResponseStream,
}));

vi.mock("@/app/v1/_lib/proxy/response-fixer", () => ({
  ResponseFixer: {
    process: async (_session: unknown, response: Response) => response,
  },
}));

vi.mock("@/lib/async-task-manager", () => ({
  AsyncTaskManager: {
    register: (_taskId: string, promise: Promise<void>) => {
      asyncTasks.push(promise);
      return new AbortController();
    },
    cleanup: () => {},
    cancel: () => {},
  },
}));

vi.mock("@/lib/logger", () => ({
  logger: {
    debug: vi.fn(),
    info: vi.fn(),
    warn: vi.fn(),
    trace: vi.fn(),
    error: vi.fn(),
  },
}));

vi.mock("@/repository/message", () => ({
  updateMessageRequestCost: vi.fn(),
  updateMessageRequestDetails: vi.fn(),
  updateMessageRequestDuration: vi.fn(),
}));

vi.mock("@/repository/system-config", () => ({
  getSystemSettings: vi.fn(async () => ({
    billingModelSource: "original",
    codexPriorityBillingSource: "provider",
  })),
}));

vi.mock("@/repository/model-price", () => ({
  findLatestPriceByModel: vi.fn(async () => ({
    priceData: {
      input_cost_per_token: 0,
      output_cost_per_token: 0,
    },
  })),
}));

vi.mock("@/lib/session-manager", () => ({
  SessionManager: {
    storeSessionResponse: vi.fn(async () => undefined),
    updateSessionUsage: vi.fn(async () => undefined),
    clearSessionProvider: vi.fn(async () => undefined),
    extractCodexPromptCacheKey: vi.fn(),
    updateSessionWithCodexCacheKey: vi.fn(async () => undefined),
  },
}));

vi.mock("@/lib/rate-limit", () => ({
  RateLimitService: {
    trackCost: vi.fn(async () => undefined),
    trackUserDailyCost: vi.fn(async () => undefined),
    decrementLeaseBudget: vi.fn(async () => undefined),
  },
}));

vi.mock("@/lib/session-tracker", () => ({
  SessionTracker: {
    refreshSession: vi.fn(async () => undefined),
  },
}));

vi.mock("@/lib/proxy-status-tracker", () => ({
  ProxyStatusTracker: {
    getInstance: () => ({
      endRequest: () => {},
    }),
  },
}));

async function drainAsyncTasks() {
  while (asyncTasks.length > 0) {
    const task = asyncTasks.shift();
    if (task) {
      await task;
    }
  }
}

function createProvider(overrides: Partial<Provider> = {}): Provider {
  return {
    id: 1,
    name: "native-provider",
    url: "https://example.com/v1/messages",
    key: "sk-test",
    providerVendorId: null,
    isEnabled: true,
    weight: 1,
    priority: 0,
    groupPriorities: null,
    costMultiplier: 1,
    groupTag: null,
    providerType: "claude",
    preserveClientIp: false,
    disableSessionReuse: false,
    modelRedirects: null,
    activeTimeStart: null,
    activeTimeEnd: null,
    allowedModels: null,
    allowedClients: [],
    blockedClients: [],
    mcpPassthroughType: "none",
    mcpPassthroughUrl: null,
    limit5hUsd: null,
    limitDailyUsd: null,
    dailyResetMode: "fixed",
    dailyResetTime: "00:00",
    limitWeeklyUsd: null,
    limitMonthlyUsd: null,
    limitTotalUsd: null,
    totalCostResetAt: null,
    limitConcurrentSessions: 0,
    maxRetryAttempts: null,
    circuitBreakerFailureThreshold: 5,
    circuitBreakerOpenDuration: 1_800_000,
    circuitBreakerHalfOpenSuccessThreshold: 2,
    proxyUrl: null,
    proxyFallbackToDirect: false,
    firstByteTimeoutStreamingMs: 0,
    streamingIdleTimeoutMs: 0,
    requestTimeoutNonStreamingMs: 0,
    websiteUrl: null,
    faviconUrl: null,
    cacheTtlPreference: null,
    swapCacheTtlBilling: false,
    context1mPreference: null,
    codexReasoningEffortPreference: null,
    codexReasoningSummaryPreference: null,
    codexTextVerbosityPreference: null,
    codexParallelToolCallsPreference: null,
    codexServiceTierPreference: null,
    anthropicMaxTokensPreference: null,
    anthropicThinkingBudgetPreference: null,
    anthropicAdaptiveThinking: null,
    geminiGoogleSearchPreference: null,
    tpm: null,
    rpm: null,
    rpd: null,
    cc: null,
    createdAt: new Date(),
    updatedAt: new Date(),
    deletedAt: null,
    ...overrides,
  } as Provider;
}

function createSession(params: {
  originalFormat: ProxySession["originalFormat"];
  provider: Provider;
}): ProxySession {
  const headers = new Headers();
  const session = Object.create(ProxySession.prototype);

  Object.assign(session, {
    startTime: Date.now(),
    method: "POST",
    requestUrl: new URL("https://example.com/v1/messages"),
    headers,
    originalHeaders: new Headers(headers),
    headerLog: JSON.stringify(Object.fromEntries(headers.entries())),
    request: {
      model: "test-model",
      log: "(test)",
      message: {
        model: "test-model",
        stream: true,
        messages: [{ role: "user", content: "hello" }],
      },
    },
    userAgent: null,
    context: null,
    clientAbortSignal: null,
    userName: "test-user",
    authState: { success: true, user: null, key: null, apiKey: null },
    provider: params.provider,
    messageContext: {
      id: 1001,
      createdAt: new Date(),
      user: { id: 1, name: "u1" },
    },
    sessionId: null,
    requestSequence: 1,
    originalFormat: params.originalFormat,
    providerType: params.provider.providerType,
    protocolRoutingMode: "native_passthrough",
    originalModelName: null,
    originalUrlPathname: null,
    providerChain: [],
    cacheTtlResolved: null,
    context1mApplied: false,
    specialSettings: [],
    cachedPriceData: undefined,
    cachedBillingModelSource: undefined,
    endpointPolicy: resolveEndpointPolicy("/v1/messages"),
    isHeaderModified: () => false,
    getEndpointPolicy: () => resolveEndpointPolicy("/v1/messages"),
    shouldPersistSessionDebugArtifacts: () => false,
    getContext1mApplied: () => false,
    getProviderChain: () => [],
    getCurrentModel: () => "test-model",
    getSpecialSettings: () => null,
    getResolvedPricingByBillingSource: async () => null,
    getProtocolRoutingMode: () => "native_passthrough",
    recordTtfb() {
      this.ttfbMs = 5;
      return 5;
    },
    ttfbMs: null,
  });

  return session as ProxySession;
}

describe("ResponseHandler native passthrough", () => {
  beforeEach(() => {
    protocolTranslationMocks.translateNonStreamResponseBody.mockClear();
    protocolTranslationMocks.createTranslatedResponseStream.mockClear();
    asyncTasks.length = 0;
  });

  test("does not translate non-stream responses for native protocol matches", async () => {
    const { ProxyResponseHandler } = await import("@/app/v1/_lib/proxy/response-handler");
    const provider = createProvider({ providerType: "claude", url: "https://example.com/v1/messages" });
    const session = createSession({ originalFormat: "claude", provider });
    const response = new Response(
      JSON.stringify({
        id: "msg_1",
        usage: { input_tokens: 12, output_tokens: 34 },
      }),
      {
        status: 200,
        headers: { "content-type": "application/json" },
      }
    );

    const result = await ProxyResponseHandler.dispatch(session, response);

    expect(result).toBe(response);
    expect(await result.text()).toContain("\"msg_1\"");
    expect(protocolTranslationMocks.translateNonStreamResponseBody).not.toHaveBeenCalled();

    await drainAsyncTasks();
  });

  test("does not translate stream responses for native protocol matches", async () => {
    const { ProxyResponseHandler } = await import("@/app/v1/_lib/proxy/response-handler");
    const provider = createProvider({
      providerType: "openai-compatible",
      url: "https://example.com/v1/chat/completions",
    });
    const session = createSession({ originalFormat: "openai", provider });
    const response = new Response(
      'data: {"id":"chatcmpl_1","choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n',
      {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      }
    );

    const result = await ProxyResponseHandler.dispatch(session, response);

    expect(result).toBe(response);
    expect(await result.text()).toContain("chatcmpl_1");
    expect(protocolTranslationMocks.createTranslatedResponseStream).not.toHaveBeenCalled();

    await drainAsyncTasks();
  });
});
