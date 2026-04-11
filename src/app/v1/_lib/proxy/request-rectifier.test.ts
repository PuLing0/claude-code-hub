import { describe, expect, it } from "vitest";
import type { Provider } from "@/types/provider";
import { rectifyTranslatedRequest } from "./request-rectifier";

function buildProvider(overrides: Partial<Provider> = {}): Provider {
  return {
    id: 1,
    name: "provider",
    url: "https://example.com",
    key: "sk-test",
    providerVendorId: 1,
    isEnabled: true,
    weight: 1,
    priority: 0,
    groupPriorities: null,
    costMultiplier: 1,
    groupTag: null,
    providerType: "openai-compatible",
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
    circuitBreakerOpenDuration: 1800000,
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
    ...overrides,
  };
}

describe("rectifyTranslatedRequest", () => {
  it("prunes translated claude -> openai-compatible requests to chat-compatible fields", () => {
    const provider = buildProvider({ providerType: "openai-compatible" });
    const session = {
      originalFormat: "claude",
      request: {
        message: {
          model: "moonshotai/kimi-k2.5",
          messages: [{ role: "user", content: "hello" }],
          stream: true,
          max_tokens: 4096,
          temperature: 0.7,
          top_p: 0.9,
          metadata: { user_id: "abc" },
          reasoning: { effort: "medium" },
          tools: [],
          tool_choice: "auto",
          parallel_tool_calls: false,
        },
      },
    } as any;

    const result = rectifyTranslatedRequest(session, provider);

    expect(result.applied).toBe(true);
    expect(result.removedFields.sort()).toEqual(["metadata", "reasoning"]);
    expect(session.request.message).toEqual({
      model: "moonshotai/kimi-k2.5",
      messages: [{ role: "user", content: "hello" }],
      stream: true,
      max_tokens: 4096,
      temperature: 0.7,
      top_p: 0.9,
      tools: [],
      tool_choice: "auto",
      parallel_tool_calls: false,
    });
  });

  it("prunes translated requests to codex-compatible responses fields", () => {
    const provider = buildProvider({ providerType: "codex" });
    const session = {
      originalFormat: "claude",
      request: {
        message: {
          model: "gpt-5.4",
          input: [{ type: "message", role: "user", content: [{ type: "input_text", text: "hi" }] }],
          stream: true,
          tools: [],
          tool_choice: "auto",
          parallel_tool_calls: false,
          reasoning: { effort: "medium", summary: "auto" },
          prompt_cache_key: "sess_aaaaaaaaaaaaaaaaaaaaa",
          include: ["reasoning.encrypted_content"],
          store: false,
          metadata: { user_id: "abc" },
          user: "user_123",
          temperature: 0.7,
          top_p: 0.9,
          max_output_tokens: 4096,
          extra_field: true,
        },
      },
    } as any;

    const result = rectifyTranslatedRequest(session, provider);

    expect(result.applied).toBe(true);
    expect(result.removedFields.sort()).toEqual([
      "extra_field",
      "max_output_tokens",
      "metadata",
      "temperature",
      "top_p",
      "user",
    ]);
    expect(session.request.message).toEqual({
      model: "gpt-5.4",
      input: [{ type: "message", role: "user", content: [{ type: "input_text", text: "hi" }] }],
      stream: true,
      tools: [],
      tool_choice: "auto",
      parallel_tool_calls: false,
      reasoning: { effort: "medium", summary: "auto" },
      prompt_cache_key: "sess_aaaaaaaaaaaaaaaaaaaaa",
      include: ["reasoning.encrypted_content"],
      store: false,
    });
  });
});
