import { describe, expect, it } from "vitest";
import { parseSSEData } from "@/lib/utils/sse";
import type { Provider } from "@/types/provider";
import {
  applyRequestTranslation,
  createTranslatedResponseStream,
  translateNonStreamResponseBody,
} from "./protocol-translation";

function buildProvider(overrides: Partial<Provider> = {}): Provider {
  return {
    id: 1,
    name: "responses-provider",
    url: "https://example.com/v1/responses",
    key: "sk-test",
    providerVendorId: 1,
    isEnabled: true,
    weight: 1,
    priority: 0,
    groupPriorities: null,
    costMultiplier: 1,
    groupTag: null,
    providerType: "codex",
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

async function readStream(stream: ReadableStream<Uint8Array>): Promise<string> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let output = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    output += decoder.decode(value, { stream: true });
  }

  output += decoder.decode();
  return output;
}

describe("protocol translation", () => {
  it("translates chat completions requests to responses format with json_schema", () => {
    const provider = buildProvider();
    const session = {
      originalFormat: "openai",
      request: {
        message: {
          model: "group2/my_model",
          stream: true,
          messages: [{ role: "user", content: "hello" }],
          metadata: { trace: "keep-out" },
          user: "user_123",
          response_format: {
            type: "json_schema",
            json_schema: {
              name: "answer",
              schema: { type: "object", properties: { ok: { type: "boolean" } } },
              strict: true,
            },
          },
        },
        model: "group2/my_model",
        buffer: undefined,
        log: "",
      },
      requestUrl: new URL("https://example.com/v1/chat/completions"),
      note: undefined,
    } as any;

    const translated = applyRequestTranslation(session, provider);

    expect(translated).toBe(true);
    expect(session.requestUrl.pathname).toBe("/v1/responses");
    expect(session.request.message).toMatchObject({
      model: "group2/my_model",
      stream: true,
      store: false,
      include: ["reasoning.encrypted_content"],
      input: [
        {
          type: "message",
          role: "user",
          content: [{ type: "input_text", text: "hello" }],
        },
      ],
      text: {
        format: {
          type: "json_schema",
          name: "answer",
          strict: true,
        },
      },
    });
    expect((session.request.message as Record<string, unknown>).metadata).toBeUndefined();
    expect((session.request.message as Record<string, unknown>).user).toBeUndefined();
  });

  it("translates claude messages with assistant text and tool blocks to codex responses input", () => {
    const provider = buildProvider();
    const session = {
      sessionId: "sess_aaaaaaaaaaaaaaaaaaaaa",
      headers: new Headers(),
      originalFormat: "claude",
      request: {
        message: {
          model: "gpt-5.4",
          stream: true,
          max_tokens: 4096,
          system: [{ type: "text", text: "You are a coding agent." }],
          tools: [
            {
              name: "Read",
              description: "Read a file",
              input_schema: {
                type: "object",
                properties: { path: { type: "string" } },
              },
            },
          ],
          tool_choice: {
            type: "auto",
            disable_parallel_tool_use: true,
          },
          thinking: {
            type: "enabled",
            budget_tokens: 2048,
          },
          messages: [
            {
              role: "user",
              content: [{ type: "text", text: "inspect the repo" }],
            },
            {
              role: "assistant",
              content: [
                { type: "text", text: "I will inspect it." },
                { type: "tool_use", id: "toolu_1", name: "Read", input: { path: "README.md" } },
              ],
            },
            {
              role: "user",
              content: [
                { type: "tool_result", tool_use_id: "toolu_1", content: "file contents" },
              ],
            },
          ],
        },
        model: "gpt-5.4",
        buffer: undefined,
        log: "",
      },
      requestUrl: new URL("https://example.com/v1/messages"),
      note: undefined,
    } as any;

    const translated = applyRequestTranslation(session, provider);

    expect(translated).toBe(true);
    expect(session.requestUrl.pathname).toBe("/v1/responses");
    expect(session.request.message).toMatchObject({
      model: "gpt-5.4",
      stream: true,
      prompt_cache_key: "sess_aaaaaaaaaaaaaaaaaaaaa",
      store: false,
      include: ["reasoning.encrypted_content"],
      parallel_tool_calls: false,
      reasoning: { effort: "low", summary: "auto" },
      tools: [
        {
          type: "function",
          name: "Read",
          description: "Read a file",
          strict: false,
          parameters: {
            type: "object",
            properties: { path: { type: "string" } },
          },
        },
      ],
      input: [
        {
          type: "message",
          role: "developer",
          content: [{ type: "input_text", text: "You are a coding agent." }],
        },
        {
          type: "message",
          role: "user",
          content: [{ type: "input_text", text: "inspect the repo" }],
        },
        {
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: "I will inspect it." }],
        },
        {
          type: "function_call",
          call_id: "toolu_1",
          name: "Read",
          arguments: "{\"path\":\"README.md\"}",
        },
        {
          type: "function_call_output",
          call_id: "toolu_1",
          output: "file contents",
        },
      ],
    });
    expect((session.request.message as Record<string, unknown>).metadata).toBeUndefined();
    expect(session.headers.get("session_id")).toBe("sess_aaaaaaaaaaaaaaaaaaaaa");
    expect(session.headers.get("x-session-id")).toBe("sess_aaaaaaaaaaaaaaaaaaaaa");
  });

  it("translates claude messages to openai chat completions for openai-compatible providers", () => {
    const provider = buildProvider({
      providerType: "openai-compatible",
      url: "https://example.com/v1/chat/completions",
    });
    const session = {
      originalFormat: "claude",
      request: {
        message: {
          model: "moonshotai/kimi-k2.5",
          stream: true,
          max_tokens: 4096,
          system: [{ type: "text", text: "You are a coding agent." }],
          tools: [
            {
              name: "Read",
              description: "Read a file",
              input_schema: {
                type: "object",
                properties: { path: { type: "string" } },
              },
            },
          ],
          tool_choice: {
            type: "auto",
            disable_parallel_tool_use: true,
          },
          thinking: {
            type: "enabled",
            budget_tokens: 2048,
          },
          messages: [
            {
              role: "user",
              content: [{ type: "text", text: "inspect the repo" }],
            },
            {
              role: "assistant",
              content: [
                { type: "text", text: "I will inspect it." },
                { type: "tool_use", id: "toolu_1", name: "Read", input: { path: "README.md" } },
              ],
            },
            {
              role: "user",
              content: [
                { type: "tool_result", tool_use_id: "toolu_1", content: "file contents" },
              ],
            },
          ],
        },
        model: "moonshotai/kimi-k2.5",
        buffer: undefined,
        log: "",
      },
      requestUrl: new URL("https://example.com/v1/messages"),
      note: undefined,
    } as any;

    const translated = applyRequestTranslation(session, provider);

    expect(translated).toBe(true);
    expect(session.requestUrl.pathname).toBe("/v1/chat/completions");
    expect(session.request.message).toMatchObject({
      model: "moonshotai/kimi-k2.5",
      stream: true,
      max_tokens: 4096,
      parallel_tool_calls: false,
      reasoning: { effort: "low" },
      tools: [
        {
          type: "function",
          function: {
            name: "Read",
            description: "Read a file",
            parameters: {
              type: "object",
              properties: { path: { type: "string" } },
            },
          },
        },
      ],
      messages: [
        {
          role: "system",
          content: "You are a coding agent.",
        },
        {
          role: "user",
          content: "inspect the repo",
        },
        {
          role: "assistant",
          content: "I will inspect it.",
          tool_calls: [
            {
              id: "toolu_1",
              type: "function",
              function: {
                name: "Read",
                arguments: "{\"path\":\"README.md\"}",
              },
            },
          ],
        },
        {
          role: "tool",
          tool_call_id: "toolu_1",
          content: "file contents",
        },
      ],
    });
  });

  it("translates chat completions requests to claude messages for claude providers", () => {
    const provider = buildProvider({
      providerType: "claude",
      url: "https://example.com/v1/messages",
    });
    const session = {
      originalFormat: "openai",
      request: {
        message: {
          model: "MiniMax-M2.7",
          stream: true,
          max_tokens: 4096,
          temperature: 0.7,
          top_p: 0.9,
          stop: ["END"],
          reasoning: { effort: "low" },
          tools: [
            {
              type: "function",
              function: {
                name: "Read",
                description: "Read a file",
                parameters: {
                  type: "object",
                  properties: { path: { type: "string" } },
                },
              },
            },
          ],
          tool_choice: {
            type: "function",
            function: { name: "Read" },
          },
          parallel_tool_calls: false,
          messages: [
            { role: "system", content: "You are a coding agent." },
            { role: "user", content: "inspect the repo" },
            {
              role: "assistant",
              content: "I will inspect it.",
              tool_calls: [
                {
                  id: "call_123",
                  type: "function",
                  function: {
                    name: "Read",
                    arguments: "{\"path\":\"README.md\"}",
                  },
                },
              ],
            },
            {
              role: "tool",
              tool_call_id: "call_123",
              content: "file contents",
            },
          ],
        },
        model: "MiniMax-M2.7",
        buffer: undefined,
        log: "",
      },
      requestUrl: new URL("https://example.com/v1/chat/completions"),
      note: undefined,
    } as any;

    const translated = applyRequestTranslation(session, provider);

    expect(translated).toBe(true);
    expect(session.requestUrl.pathname).toBe("/v1/messages");
    expect(session.request.message).toMatchObject({
      model: "MiniMax-M2.7",
      stream: true,
      max_tokens: 4096,
      temperature: 0.7,
      top_p: 0.9,
      stop_sequences: ["END"],
      thinking: {
        type: "enabled",
        budget_tokens: 2048,
      },
      tool_choice: {
        type: "tool",
        name: "Read",
        disable_parallel_tool_use: true,
      },
      tools: [
        {
          name: "Read",
          description: "Read a file",
          input_schema: {
            type: "object",
            properties: { path: { type: "string" } },
          },
        },
      ],
      system: [{ type: "text", text: "You are a coding agent." }],
      messages: [
        {
          role: "user",
          content: [{ type: "text", text: "inspect the repo" }],
        },
        {
          role: "assistant",
          content: [
            { type: "text", text: "I will inspect it." },
            {
              type: "tool_use",
              id: "call_123",
              name: "Read",
              input: { path: "README.md" },
            },
          ],
        },
        {
          role: "user",
          content: [
            {
              type: "tool_result",
              tool_use_id: "call_123",
              content: "file contents",
            },
          ],
        },
      ],
    });
  });

  it("translates responses requests to claude messages for claude providers", () => {
    const provider = buildProvider({
      providerType: "claude",
      url: "https://example.com/v1/messages",
    });
    const session = {
      originalFormat: "response",
      request: {
        message: {
          model: "MiniMax-M2.7",
          instructions: "You are a coding agent.",
          stream: true,
          max_output_tokens: 4096,
          reasoning: { effort: "low" },
          tools: [
            {
              type: "function",
              function: {
                name: "Read",
                description: "Read a file",
                parameters: {
                  type: "object",
                  properties: { path: { type: "string" } },
                },
              },
            },
          ],
          tool_choice: {
            type: "function",
            function: {
              name: "Read",
            },
          },
          parallel_tool_calls: false,
          input: [
            {
              role: "developer",
              content: [{ type: "input_text", text: "Follow the repo conventions." }],
            },
            {
              role: "user",
              content: [{ type: "input_text", text: "inspect the repo" }],
            },
            {
              type: "function_call",
              call_id: "call_123",
              name: "Read",
              arguments: "{\"path\":\"README.md\"}",
            },
            {
              type: "function_call_output",
              call_id: "call_123",
              output: "file contents",
            },
          ],
        },
        model: "MiniMax-M2.7",
        buffer: undefined,
        log: "",
      },
      requestUrl: new URL("https://example.com/v1/responses"),
      note: undefined,
    } as any;

    const translated = applyRequestTranslation(session, provider);

    expect(translated).toBe(true);
    expect(session.requestUrl.pathname).toBe("/v1/messages");
    expect(session.request.message).toMatchObject({
      model: "MiniMax-M2.7",
      stream: true,
      max_tokens: 4096,
      thinking: {
        type: "enabled",
        budget_tokens: 2048,
      },
      tool_choice: {
        type: "tool",
        name: "Read",
        disable_parallel_tool_use: true,
      },
      tools: [
        {
          name: "Read",
          description: "Read a file",
          input_schema: {
            type: "object",
            properties: { path: { type: "string" } },
          },
        },
      ],
      system: [
        { type: "text", text: "You are a coding agent." },
        { type: "text", text: "Follow the repo conventions." },
      ],
      messages: [
        {
          role: "user",
          content: [{ type: "text", text: "inspect the repo" }],
        },
        {
          role: "assistant",
          content: [
            {
              type: "tool_use",
              id: "call_123",
              name: "Read",
              input: { path: "README.md" },
            },
          ],
        },
        {
          role: "user",
          content: [
            {
              type: "tool_result",
              tool_use_id: "call_123",
              content: "file contents",
            },
          ],
        },
      ],
    });
  });

  it("translates responses requests to chat completions for openai-compatible providers", () => {
    const provider = buildProvider({
      providerType: "openai-compatible",
      url: "https://example.com/v1/chat/completions",
    });
    const session = {
      originalFormat: "response",
      request: {
        message: {
          model: "moonshotai/kimi-k2.5",
          instructions: "You are a coding agent.",
          stream: true,
          max_output_tokens: 4096,
          input: [
            {
              role: "user",
              content: [{ type: "input_text", text: "inspect the repo" }],
            },
            {
              type: "function_call",
              call_id: "call_123",
              name: "Read",
              arguments: "{\"path\":\"README.md\"}",
            },
            {
              type: "function_call_output",
              call_id: "call_123",
              output: "file contents",
            },
          ],
          tools: [
            {
              type: "function",
              function: {
                name: "Read",
                description: "Read a file",
                parameters: {
                  type: "object",
                  properties: { path: { type: "string" } },
                },
              },
            },
          ],
          tool_choice: {
            type: "function",
            function: { name: "Read" },
          },
          parallel_tool_calls: false,
          reasoning: { effort: "low" },
        },
        model: "moonshotai/kimi-k2.5",
        buffer: undefined,
        log: "",
      },
      requestUrl: new URL("https://example.com/v1/responses"),
      note: undefined,
    } as any;

    const translated = applyRequestTranslation(session, provider);

    expect(translated).toBe(true);
    expect(session.requestUrl.pathname).toBe("/v1/chat/completions");
    expect(session.request.message).toMatchObject({
      model: "moonshotai/kimi-k2.5",
      stream: true,
      max_tokens: 4096,
      tools: [
        {
          type: "function",
          function: {
            name: "Read",
            description: "Read a file",
            parameters: {
              type: "object",
              properties: { path: { type: "string" } },
            },
          },
        },
      ],
      tool_choice: {
        type: "function",
        function: { name: "Read" },
      },
      parallel_tool_calls: false,
      reasoning: { effort: "low" },
      messages: [
        {
          role: "system",
          content: "You are a coding agent.",
        },
        {
          role: "user",
          content: "inspect the repo",
        },
        {
          role: "assistant",
          content: null,
          tool_calls: [
            {
              id: "call_123",
              type: "function",
              function: {
                name: "Read",
                arguments: "{\"path\":\"README.md\"}",
              },
            },
          ],
        },
        {
          role: "tool",
          tool_call_id: "call_123",
          content: "file contents",
        },
      ],
    });
  });

  it("translates responses payloads back to chat completions", () => {
    const translated = translateNonStreamResponseBody(
      "response",
      "openai",
      JSON.stringify({
        id: "resp_1",
        object: "response",
        created_at: 1700000000,
        model: "gpt-5.4",
        output: [
          {
            type: "message",
            role: "assistant",
            content: [{ type: "output_text", text: "pong" }],
          },
        ],
        usage: { input_tokens: 3, output_tokens: 2, total_tokens: 5 },
      })
    );

    const parsed = JSON.parse(translated);
    expect(parsed.object).toBe("chat.completion");
    expect(parsed.choices[0].message.content).toBe("pong");
    expect(parsed.usage.total_tokens).toBe(5);
  });

  it("translates chat completions payloads back to claude messages with tool_use blocks", () => {
    const translated = translateNonStreamResponseBody(
      "openai",
      "claude",
      JSON.stringify({
        id: "chatcmpl_1",
        object: "chat.completion",
        created: 1700000000,
        model: "moonshotai/kimi-k2.5",
        choices: [
          {
            index: 0,
            finish_reason: "tool_calls",
            message: {
              role: "assistant",
              content: "I will inspect it.",
              tool_calls: [
                {
                  id: "call_123",
                  type: "function",
                  function: {
                    name: "Read",
                    arguments: "{\"path\":\"README.md\"}",
                  },
                },
              ],
            },
          },
        ],
        usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
      })
    );

    const parsed = JSON.parse(translated);
    expect(parsed.type).toBe("message");
    expect(parsed.stop_reason).toBe("tool_use");
    expect(parsed.content).toMatchObject([
      { type: "text", text: "I will inspect it." },
      {
        type: "tool_use",
        id: "call_123",
        name: "Read",
        input: { path: "README.md" },
      },
    ]);
    expect(parsed.usage).toMatchObject({
      input_tokens: 5,
      output_tokens: 3,
    });
  });

  it("translates claude payloads back to chat completions with tool_calls", () => {
    const translated = translateNonStreamResponseBody(
      "claude",
      "openai",
      JSON.stringify({
        id: "msg_1",
        type: "message",
        role: "assistant",
        model: "MiniMax-M2.7",
        content: [
          { type: "text", text: "pong" },
          { type: "tool_use", id: "call_123", name: "Read", input: { path: "README.md" } },
        ],
        stop_reason: "tool_use",
        usage: { input_tokens: 3, output_tokens: 2 },
      })
    );

    const parsed = JSON.parse(translated);
    expect(parsed.object).toBe("chat.completion");
    expect(parsed.choices[0]).toMatchObject({
      message: {
        role: "assistant",
        content: "pong",
        tool_calls: [
          {
            id: "call_123",
            type: "function",
            function: {
              name: "Read",
              arguments: "{\"path\":\"README.md\"}",
            },
          },
        ],
      },
      finish_reason: "tool_calls",
    });
    expect(parsed.usage).toMatchObject({
      prompt_tokens: 3,
      completion_tokens: 2,
      total_tokens: 5,
    });
  });

  it("translates chat completions payloads back to responses format", () => {
    const translated = translateNonStreamResponseBody(
      "openai",
      "response",
      JSON.stringify({
        id: "chatcmpl_1",
        object: "chat.completion",
        created: 1700000000,
        model: "moonshotai/kimi-k2.5",
        choices: [
          {
            index: 0,
            finish_reason: "tool_calls",
            message: {
              role: "assistant",
              content: "pong",
              tool_calls: [
                {
                  id: "call_123",
                  type: "function",
                  function: {
                    name: "Read",
                    arguments: "{\"path\":\"README.md\"}",
                  },
                },
              ],
            },
          },
        ],
        usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 },
      })
    );

    const parsed = JSON.parse(translated);
    expect(parsed.object).toBe("response");
    expect(parsed.output).toMatchObject([
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "pong" }],
      },
      {
        type: "function_call",
        call_id: "call_123",
        name: "Read",
        arguments: "{\"path\":\"README.md\"}",
      },
    ]);
    expect(parsed.usage).toMatchObject({
      input_tokens: 5,
      output_tokens: 2,
      total_tokens: 7,
    });
  });

  it("translates claude payloads back to responses format with function_call output items", () => {
    const translated = translateNonStreamResponseBody(
      "claude",
      "response",
      JSON.stringify({
        id: "msg_1",
        type: "message",
        role: "assistant",
        model: "MiniMax-M2.7",
        content: [
          { type: "text", text: "pong" },
          { type: "tool_use", id: "call_123", name: "Read", input: { path: "README.md" } },
        ],
        stop_reason: "tool_use",
        usage: { input_tokens: 3, output_tokens: 2 },
      })
    );

    const parsed = JSON.parse(translated);
    expect(parsed.object).toBe("response");
    expect(parsed.output).toMatchObject([
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "pong" }],
      },
      {
        type: "function_call",
        call_id: "call_123",
        name: "Read",
        arguments: "{\"path\":\"README.md\"}",
      },
    ]);
    expect(parsed.usage).toMatchObject({
      input_tokens: 3,
      output_tokens: 2,
      total_tokens: 5,
    });
  });

  it("translates responses stream events to chat completion chunks", async () => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(
          encoder.encode(
            'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_1","created_at":1700000000,"model":"gpt-5.4"}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Hi"}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_1","created_at":1700000000,"model":"gpt-5.4","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}\n\n'
          )
        );
        controller.close();
      },
    });

    const response = new Response(stream, {
      headers: { "content-type": "text/event-stream" },
    });

    const translated = createTranslatedResponseStream("response", "openai", response);
    const text = await readStream(translated);

    expect(text).toContain('"object":"chat.completion.chunk"');
    expect(text).toContain('"content":"Hi"');
    expect(text).toContain("data: [DONE]");
  });

  it("translates responses stream events to claude messages with usage in message_start", async () => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(
          encoder.encode(
            'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_1","created_at":1700000000,"model":"gpt-5.4"}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Hi"}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_1","created_at":1700000000,"model":"gpt-5.4","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}\n\n'
          )
        );
        controller.close();
      },
    });

    const response = new Response(stream, {
      headers: { "content-type": "text/event-stream" },
    });

    const translated = createTranslatedResponseStream("response", "claude", response);
    const text = await readStream(translated);
    const events = parseSSEData(text);
    const messageStart = events.find((event) => event.event === "message_start");
    const messageDelta = events.find((event) => event.event === "message_delta");

    expect(messageStart?.data).toMatchObject({
      type: "message_start",
      message: {
        id: "resp_1",
        type: "message",
        role: "assistant",
        model: "gpt-5.4",
        stop_reason: null,
        stop_sequence: null,
        usage: {
          input_tokens: 0,
          output_tokens: 0,
        },
      },
    });
    expect(messageDelta?.data).toMatchObject({
      type: "message_delta",
      usage: {
        input_tokens: 1,
        output_tokens: 1,
      },
    });
  });

  it("translates responses function call stream events to claude tool_use blocks", async () => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(
          encoder.encode(
            'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_fc","created_at":1700000000,"model":"gpt-5.4"}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: response.output_item.added\ndata: {"type":"response.output_item.added","item":{"type":"function_call","call_id":"call_123","name":"Read","arguments":""}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: response.function_call_arguments.delta\ndata: {"type":"response.function_call_arguments.delta","delta":"{\\"path\\":\\"README.md\\"}"}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: response.output_item.done\ndata: {"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_123","name":"Read","arguments":"{\\"path\\":\\"README.md\\"}"}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_fc","created_at":1700000000,"model":"gpt-5.4","usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}}\n\n'
          )
        );
        controller.close();
      },
    });

    const response = new Response(stream, {
      headers: { "content-type": "text/event-stream" },
    });

    const translated = createTranslatedResponseStream("response", "claude", response);
    const text = await readStream(translated);
    const events = parseSSEData(text);
    const toolStart = events.find(
      (event) => event.event === "content_block_start" && (event.data as any)?.content_block?.type === "tool_use"
    );
    const jsonDelta = events.find(
      (event) => event.event === "content_block_delta" && (event.data as any)?.delta?.type === "input_json_delta" && (event.data as any)?.delta?.partial_json
    );
    const messageDelta = events.find((event) => event.event === "message_delta");

    expect(toolStart?.data).toMatchObject({
      type: "content_block_start",
      index: 0,
      content_block: {
        type: "tool_use",
        id: "call_123",
        name: "Read",
      },
    });
    expect(jsonDelta?.data).toMatchObject({
      type: "content_block_delta",
      index: 0,
      delta: {
        type: "input_json_delta",
        partial_json: "{\"path\":\"README.md\"}",
      },
    });
    expect(messageDelta?.data).toMatchObject({
      type: "message_delta",
      delta: {
        stop_reason: "tool_use",
      },
      usage: {
        input_tokens: 5,
        output_tokens: 2,
      },
    });
  });

  it("translates chat completion chunks to claude message events", async () => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(
          encoder.encode(
            'data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1700000000,"model":"moonshotai/kimi-k2.5","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1700000000,"model":"moonshotai/kimi-k2.5","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1700000000,"model":"moonshotai/kimi-k2.5","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_123","type":"function","function":{"name":"Read","arguments":"{\\"path\\":\\"README.md\\"}"}}]},"finish_reason":null}]}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1700000000,"model":"moonshotai/kimi-k2.5","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1700000000,"model":"moonshotai/kimi-k2.5","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n\n'
          )
        );
        controller.enqueue(encoder.encode("data: [DONE]\n\n"));
        controller.close();
      },
    });

    const response = new Response(stream, {
      headers: { "content-type": "text/event-stream" },
    });

    const translated = createTranslatedResponseStream("openai", "claude", response);
    const text = await readStream(translated);
    const events = parseSSEData(text);
    const messageStart = events.find((event) => event.event === "message_start");
    const textDelta = events.find(
      (event) =>
        event.event === "content_block_delta" &&
        (event.data as any)?.delta?.type === "text_delta"
    );
    const toolStart = events.find(
      (event) =>
        event.event === "content_block_start" &&
        (event.data as any)?.content_block?.type === "tool_use"
    );
    const jsonDelta = events.find(
      (event) =>
        event.event === "content_block_delta" &&
        (event.data as any)?.delta?.type === "input_json_delta"
    );
    const messageDelta = events.find((event) => event.event === "message_delta");

    expect(messageStart?.data).toMatchObject({
      type: "message_start",
      message: {
        id: "chatcmpl_1",
        model: "moonshotai/kimi-k2.5",
      },
    });
    expect(textDelta?.data).toMatchObject({
      type: "content_block_delta",
      delta: {
        type: "text_delta",
        text: "Hi",
      },
    });
    expect(toolStart?.data).toMatchObject({
      type: "content_block_start",
      content_block: {
        type: "tool_use",
        id: "call_123",
        name: "Read",
      },
    });
    expect(jsonDelta?.data).toMatchObject({
      type: "content_block_delta",
      delta: {
        type: "input_json_delta",
        partial_json: "{\"path\":\"README.md\"}",
      },
    });
    expect(messageDelta?.data).toMatchObject({
      type: "message_delta",
      delta: {
        stop_reason: "tool_use",
      },
      usage: {
        input_tokens: 5,
        output_tokens: 2,
      },
    });
  });

  it("translates claude message stream events to chat completion chunks", async () => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(
          encoder.encode(
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"MiniMax-M2.7","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_123","name":"Read","input":{}}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"README.md\\"}"}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":1,"output_tokens":2}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: message_stop\ndata: {"type":"message_stop"}\n\n'
          )
        );
        controller.close();
      },
    });

    const response = new Response(stream, {
      headers: { "content-type": "text/event-stream" },
    });

    const translated = createTranslatedResponseStream("claude", "openai", response);
    const text = await readStream(translated);

    expect(text).toContain('"object":"chat.completion.chunk"');
    expect(text).toContain('"content":"Hi"');
    expect(text).toContain('"tool_calls"');
    expect(text).toContain('"finish_reason":"tool_calls"');
    expect(text).toContain("data: [DONE]");
  });

  it("translates claude message stream events to responses events", async () => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(
          encoder.encode(
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"MiniMax-M2.7","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_123","name":"Read","input":{}}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"README.md\\"}"}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":1,"output_tokens":2}}\n\n'
          )
        );
        controller.enqueue(
          encoder.encode(
            'event: message_stop\ndata: {"type":"message_stop"}\n\n'
          )
        );
        controller.close();
      },
    });

    const response = new Response(stream, {
      headers: { "content-type": "text/event-stream" },
    });

    const translated = createTranslatedResponseStream("claude", "response", response);
    const text = await readStream(translated);
    const events = parseSSEData(text);
    const responseCreated = events.find((event) => event.event === "response.created");
    const textDelta = events.find(
      (event) =>
        event.event === "response.output_text.delta" && (event.data as any)?.delta === "Hi"
    );
    const toolAdded = events.find(
      (event) =>
        event.event === "response.output_item.added" &&
        (event.data as any)?.item?.type === "function_call"
    );
    const completed = events.find((event) => event.event === "response.completed");

    expect(responseCreated?.data).toMatchObject({
      type: "response.created",
      response: {
        id: "msg_1",
        model: "MiniMax-M2.7",
      },
    });
    expect(textDelta?.data).toMatchObject({
      type: "response.output_text.delta",
      delta: "Hi",
    });
    expect(toolAdded?.data).toMatchObject({
      type: "response.output_item.added",
      item: {
        type: "function_call",
        call_id: "call_123",
        name: "Read",
      },
    });
    expect(completed?.data).toMatchObject({
      type: "response.completed",
      response: {
        model: "MiniMax-M2.7",
        usage: {
          input_tokens: 1,
          output_tokens: 2,
          total_tokens: 3,
        },
      },
    });
  });
});
