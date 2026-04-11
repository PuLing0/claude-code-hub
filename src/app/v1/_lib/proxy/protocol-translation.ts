import { parseSSEData } from "@/lib/utils/sse";
import type { Provider } from "@/types/provider";
import { normalizeCodexSessionId } from "../codex/session-extractor";
import type { ProxySession } from "./session";
import { ProxyError } from "./errors";
import type { ClientFormat } from "./format-mapper";
import {
  getCanonicalEndpointPath,
  getProviderCanonicalFormat,
  isProviderTranslationEnabled,
} from "./provider-format-capabilities";

type ResponseObject = Record<string, unknown>;

type ResponseStreamToOpenAIState = {
  id: string | null;
  model: string | null;
  created: number | null;
  roleSent: boolean;
};

type ResponseStreamToClaudeState = {
  id: string | null;
  model: string | null;
  created: string | null;
  started: boolean;
  blockIndex: number;
  currentBlockType: "text" | "tool_use" | null;
  hasToolCall: boolean;
  hasReceivedArgumentsDelta: boolean;
};

type OpenAIStreamToClaudeState = ResponseStreamToClaudeState & {
  currentToolCallIndex: number | null;
  toolCalls: Map<number, { id: string | null; name: string | null; started: boolean }>;
  pendingStopReason: string | null;
  finalUsage: { input_tokens: number; output_tokens: number } | null;
  completed: boolean;
};

type ClaudeStreamToOpenAIState = {
  id: string | null;
  model: string | null;
  created: number | null;
  roleSent: boolean;
  currentToolCall: {
    id: string;
    name: string;
    arguments: string;
    index: number;
    started: boolean;
  } | null;
  nextToolCallIndex: number;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  } | null;
  finishReason: "stop" | "length" | "tool_calls" | null;
  completed: boolean;
};

type OpenAIStreamToResponseState = {
  id: string | null;
  model: string | null;
  createdAt: number | null;
  responseCreatedSent: boolean;
  currentTextItem: {
    itemId: string;
    outputIndex: number;
    contentIndex: number;
    text: string;
    itemAdded: boolean;
    partAdded: boolean;
  } | null;
  currentToolCall: {
    itemId: string;
    callId: string;
    name: string;
    arguments: string;
    outputIndex: number;
    itemAdded: boolean;
  } | null;
  nextOutputIndex: number;
  outputItems: Record<string, unknown>[];
  usage: {
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
    cache_creation_input_tokens?: number;
    cache_read_input_tokens?: number;
  };
  finishReason: "stop" | "length" | "tool_calls" | null;
  completed: boolean;
};

type ClaudeStreamToResponseState = {
  id: string | null;
  model: string | null;
  createdAt: number | null;
  responseCreatedSent: boolean;
  messageItemId: string | null;
  messageOutputIndex: number | null;
  messageItemAdded: boolean;
  textPartAdded: boolean;
  textContentIndex: number | null;
  accumulatedText: string;
  currentBlockType: "text" | "tool_use" | null;
  currentToolCall: {
    itemId: string;
    callId: string;
    name: string;
    arguments: string;
    outputIndex: number;
  } | null;
  outputItems: Record<string, unknown>[];
  usage: {
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
    cache_creation_input_tokens?: number;
    cache_read_input_tokens?: number;
  };
  stopReason: string | null;
  completed: boolean;
};

type ResponsesMessageContentItem =
  | { type: "input_text"; text: string }
  | { type: "output_text"; text: string }
  | { type: "input_image"; image_url: string };

type ResponsesMessageInput = {
  type: "message";
  role: "user" | "assistant" | "developer";
  content: ResponsesMessageContentItem[];
};

type OpenAIContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function cloneMessage<T>(value: T): T {
  return structuredClone(value);
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function normalizeResponsesRole(rawRole: unknown): ResponsesMessageInput["role"] {
  if (rawRole === "assistant") return "assistant";
  if (rawRole === "system" || rawRole === "developer") return "developer";
  return "user";
}

function getResponsesTextType(
  role: ResponsesMessageInput["role"]
): "input_text" | "output_text" {
  return role === "assistant" ? "output_text" : "input_text";
}

function buildResponsesTextContent(
  role: ResponsesMessageInput["role"],
  text: string
): ResponsesMessageContentItem | null {
  if (!isNonEmptyString(text)) {
    return null;
  }

  return {
    type: getResponsesTextType(role),
    text,
  };
}

function buildResponsesImageContent(block: Record<string, unknown>): ResponsesMessageContentItem | null {
  const imageUrl = getClaudeImageUrl(block);
  if (!imageUrl) {
    return null;
  }

  return {
    type: "input_image",
    image_url: imageUrl,
  };
}

function getClaudeImageUrl(block: Record<string, unknown>): string | null {
  const directSource = isRecord(block.source) ? block.source : null;
  if (!directSource) {
    return null;
  }

  const sourceType = typeof directSource.type === "string" ? directSource.type : "";
  if (sourceType === "url" && isNonEmptyString(directSource.url)) {
    return directSource.url;
  }

  const base64Data =
    (isNonEmptyString(directSource.data) && directSource.data) ||
    (isNonEmptyString(directSource.base64) && directSource.base64);
  if (!base64Data) {
    return null;
  }

  const mimeType =
    (isNonEmptyString(directSource.media_type) && directSource.media_type) ||
    (isNonEmptyString(directSource.mime_type) && directSource.mime_type) ||
    "application/octet-stream";

  return `data:${mimeType};base64,${base64Data}`;
}

function buildClaudeImageSource(
  imageUrl: string
): Record<string, unknown> {
  const dataUrlMatch = imageUrl.match(/^data:([^;]+);base64,(.+)$/);
  if (dataUrlMatch) {
    return {
      type: "base64",
      media_type: dataUrlMatch[1],
      data: dataUrlMatch[2],
    };
  }

  return {
    type: "url",
    url: imageUrl,
  };
}

function getClaudeThinkingEffort(input: Record<string, unknown>): string | null {
  const thinkingValue = isRecord(input.thinking) ? input.thinking : null;
  if (!thinkingValue) {
    return null;
  }

  const thinkingType = typeof thinkingValue.type === "string" ? thinkingValue.type : "";

  if (thinkingType === "enabled") {
    const budgetTokens =
      typeof thinkingValue.budget_tokens === "number" ? thinkingValue.budget_tokens : null;
    if (budgetTokens !== null) {
      if (budgetTokens <= 0) {
        return "minimal";
      }
      if (budgetTokens < 4096) {
        return "low";
      }
      if (budgetTokens < 16384) {
        return "medium";
      }
      return "high";
    }
  }

  if (thinkingType === "adaptive" || thinkingType === "auto") {
    const configuredEffort =
      isRecord(input.output_config) && typeof input.output_config.effort === "string"
        ? input.output_config.effort
        : null;
    return configuredEffort || "high";
  }

  if (thinkingType === "disabled") {
    return "minimal";
  }

  return null;
}

function createResponsesMessage(role: ResponsesMessageInput["role"]): ResponsesMessageInput {
  return {
    type: "message",
    role,
    content: [],
  };
}

function appendResponsesText(
  message: ResponsesMessageInput,
  text: string
): void {
  const content = buildResponsesTextContent(message.role, text);
  if (content) {
    message.content.push(content);
  }
}

function appendResponsesImage(
  message: ResponsesMessageInput,
  block: Record<string, unknown>
): void {
  const content = buildResponsesImageContent(block);
  if (content) {
    message.content.push(content);
  }
}

function pushResponsesMessage(
  items: Record<string, unknown>[],
  message: ResponsesMessageInput
): ResponsesMessageInput {
  if (message.content.length > 0) {
    items.push(message);
  }
  return createResponsesMessage(message.role);
}

function normalizeClaudeToolName(rawName: unknown): string {
  if (!isNonEmptyString(rawName)) {
    return "tool";
  }

  return rawName;
}

function stringifyUnknownJson(value: unknown): string {
  if (typeof value === "string") {
    return value;
  }

  try {
    return JSON.stringify(value ?? {});
  } catch {
    return "{}";
  }
}

function extractClaudeToolResultOutput(content: unknown): string {
  if (typeof content === "string") {
    return content;
  }

  if (!Array.isArray(content)) {
    return stringifyUnknownJson(content ?? "");
  }

  const textParts: string[] = [];
  const otherParts: unknown[] = [];

  for (const block of content) {
    if (!isRecord(block)) {
      otherParts.push(block);
      continue;
    }

    const blockType = typeof block.type === "string" ? block.type : "";
    if (blockType === "text" && typeof block.text === "string") {
      textParts.push(block.text);
      continue;
    }

    otherParts.push(block);
  }

  if (otherParts.length === 0) {
    return textParts.join("\n");
  }

  if (textParts.length === 0 && otherParts.length === 1) {
    return stringifyUnknownJson(otherParts[0]);
  }

  return stringifyUnknownJson(
    [
      ...textParts.map((text) => ({ type: "text", text })),
      ...otherParts,
    ]
  );
}

function convertClaudeThinkingToResponses(input: Record<string, unknown>, output: Record<string, unknown>): void {
  const effort = getClaudeThinkingEffort(input);
  if (!effort) {
    return;
  }

  output.reasoning = isRecord(output.reasoning) ? output.reasoning : {};
  (output.reasoning as Record<string, unknown>).effort = effort;
  if (typeof (output.reasoning as Record<string, unknown>).summary !== "string") {
    (output.reasoning as Record<string, unknown>).summary = "auto";
  }
}

function convertClaudeThinkingToOpenAI(
  input: Record<string, unknown>,
  output: Record<string, unknown>
): void {
  const effort = getClaudeThinkingEffort(input);
  if (!effort) {
    return;
  }

  output.reasoning = isRecord(output.reasoning) ? output.reasoning : {};
  (output.reasoning as Record<string, unknown>).effort = effort;
}

function convertOpenAIReasoningToClaude(
  input: Record<string, unknown>,
  output: Record<string, unknown>
): void {
  const reasoning = isRecord(input.reasoning) ? input.reasoning : null;
  const effort = typeof reasoning?.effort === "string" ? reasoning.effort : null;
  if (!effort) {
    return;
  }

  switch (effort) {
    case "minimal":
      output.thinking = { type: "disabled" };
      break;
    case "low":
      output.thinking = { type: "enabled", budget_tokens: 2048 };
      break;
    case "medium":
      output.thinking = { type: "enabled", budget_tokens: 8192 };
      break;
    case "high":
      output.thinking = { type: "enabled", budget_tokens: 24576 };
      break;
    default:
      break;
  }
}

function applyCodexResponsesCompatibility(output: Record<string, unknown>): void {
  output.store = false;
  output.include = ["reasoning.encrypted_content"];
  delete output.metadata;
  delete output.user;
  delete output.max_output_tokens;
  delete output.temperature;
  delete output.top_p;
}

function appendOpenAITextPart(parts: OpenAIContentPart[], text: string): void {
  if (!isNonEmptyString(text)) {
    return;
  }

  parts.push({ type: "text", text });
}

function appendOpenAIImagePart(parts: OpenAIContentPart[], block: Record<string, unknown>): void {
  const imageUrl = getClaudeImageUrl(block);
  if (!imageUrl) {
    return;
  }

  parts.push({
    type: "image_url",
    image_url: {
      url: imageUrl,
    },
  });
}

function buildOpenAIContentValue(
  parts: OpenAIContentPart[]
): string | OpenAIContentPart[] | undefined {
  if (parts.length === 0) {
    return undefined;
  }

  if (parts.every((part) => part.type === "text")) {
    return parts.map((part) => part.text).join("");
  }

  return parts;
}

function pushOpenAITextMessage(
  messages: Record<string, unknown>[],
  role: "system" | "user",
  parts: OpenAIContentPart[]
): OpenAIContentPart[] {
  const content = buildOpenAIContentValue(parts);
  if (content !== undefined) {
    messages.push({
      role,
      content,
    });
  }

  return [];
}

function parseJsonString(value: unknown): unknown {
  if (typeof value !== "string" || !value.trim()) {
    return {};
  }

  try {
    return JSON.parse(value);
  } catch {
    return {};
  }
}

function applyCodexSessionHints(
  session: ProxySession,
  translated: Record<string, unknown>
): void {
  const sessionId = normalizeCodexSessionId(session.sessionId);
  if (!sessionId) {
    return;
  }

  const currentPromptCacheKey = normalizeCodexSessionId(translated.prompt_cache_key);
  if (!currentPromptCacheKey) {
    translated.prompt_cache_key = sessionId;
  }

  const currentSessionHeader = normalizeCodexSessionId(session.headers.get("session_id"));
  if (!currentSessionHeader) {
    session.headers.set("session_id", sessionId);
  }

  const currentXSessionHeader = normalizeCodexSessionId(session.headers.get("x-session-id"));
  if (!currentXSessionHeader) {
    session.headers.set("x-session-id", sessionId);
  }
}

function convertClaudeTools(toolsValue: unknown): Array<Record<string, unknown>> | null {
  if (!Array.isArray(toolsValue)) {
    return null;
  }

  const tools: Array<Record<string, unknown>> = [];

  for (const rawTool of toolsValue) {
    if (!isRecord(rawTool)) {
      continue;
    }

    const toolType = typeof rawTool.type === "string" ? rawTool.type : "";
    if (toolType === "web_search_20250305") {
      tools.push({ type: "web_search" });
      continue;
    }

    if (!isNonEmptyString(rawTool.name)) {
      continue;
    }

    const tool: Record<string, unknown> = {
      type: "function",
      name: rawTool.name,
      strict: false,
    };

    if (isNonEmptyString(rawTool.description)) {
      tool.description = rawTool.description;
    }

    const inputSchema = isRecord(rawTool.input_schema) ? rawTool.input_schema : null;
    tool.parameters = inputSchema ?? { type: "object", properties: {} };

    tools.push(tool);
  }

  return tools.length > 0 ? tools : null;
}

function convertClaudeToolsToOpenAI(toolsValue: unknown): Array<Record<string, unknown>> | null {
  if (!Array.isArray(toolsValue)) {
    return null;
  }

  const tools: Array<Record<string, unknown>> = [];

  for (const rawTool of toolsValue) {
    if (!isRecord(rawTool) || !isNonEmptyString(rawTool.name)) {
      continue;
    }

    const functionTool: Record<string, unknown> = {
      name: rawTool.name,
      parameters: isRecord(rawTool.input_schema)
        ? rawTool.input_schema
        : { type: "object", properties: {} },
    };

    if (isNonEmptyString(rawTool.description)) {
      functionTool.description = rawTool.description;
    }

    tools.push({
      type: "function",
      function: functionTool,
    });
  }

  return tools.length > 0 ? tools : null;
}

function convertClaudeToolChoice(toolChoiceValue: unknown): string | Record<string, unknown> | null {
  if (typeof toolChoiceValue === "string") {
    return toolChoiceValue;
  }

  if (!isRecord(toolChoiceValue)) {
    return null;
  }

  const type = typeof toolChoiceValue.type === "string" ? toolChoiceValue.type : "";
  if (!type) {
    return null;
  }

  if (type === "auto" || type === "none" || type === "required") {
    return type;
  }

  if (type === "tool" && isNonEmptyString(toolChoiceValue.name)) {
    return {
      type: "function",
      name: toolChoiceValue.name,
    };
  }

  return null;
}

function convertClaudeToolChoiceToOpenAI(toolChoiceValue: unknown): string | Record<string, unknown> | null {
  if (typeof toolChoiceValue === "string") {
    return toolChoiceValue;
  }

  if (!isRecord(toolChoiceValue)) {
    return null;
  }

  const type = typeof toolChoiceValue.type === "string" ? toolChoiceValue.type : "";
  if (!type) {
    return null;
  }

  if (type === "auto" || type === "none" || type === "required") {
    return type;
  }

  if (type === "tool" && isNonEmptyString(toolChoiceValue.name)) {
    return {
      type: "function",
      function: {
        name: toolChoiceValue.name,
      },
    };
  }

  return null;
}

function convertResponsesToolsToClaude(toolsValue: unknown): Array<Record<string, unknown>> | null {
  if (!Array.isArray(toolsValue)) {
    return null;
  }

  const tools: Array<Record<string, unknown>> = [];

  for (const rawTool of toolsValue) {
    if (!isRecord(rawTool)) {
      continue;
    }

    const toolType = typeof rawTool.type === "string" ? rawTool.type : "";
    if (toolType === "web_search") {
      tools.push({ type: "web_search_20250305", name: "web_search" });
      continue;
    }

    const functionTool = isRecord(rawTool.function) ? rawTool.function : rawTool;
    if (!isNonEmptyString(functionTool.name)) {
      continue;
    }

    const tool: Record<string, unknown> = {
      name: functionTool.name,
      input_schema: isRecord(functionTool.parameters)
        ? functionTool.parameters
        : { type: "object", properties: {} },
    };

    if (isNonEmptyString(functionTool.description)) {
      tool.description = functionTool.description;
    }

    tools.push(tool);
  }

  return tools.length > 0 ? tools : null;
}

function convertResponsesToolChoiceToClaude(
  toolChoiceValue: unknown
): Record<string, unknown> | null {
  if (typeof toolChoiceValue === "string") {
    if (
      toolChoiceValue === "auto" ||
      toolChoiceValue === "none" ||
      toolChoiceValue === "required"
    ) {
      return { type: toolChoiceValue };
    }
    return null;
  }

  if (!isRecord(toolChoiceValue)) {
    return null;
  }

  const type = typeof toolChoiceValue.type === "string" ? toolChoiceValue.type : "";
  if (type === "function") {
    const functionInfo = isRecord(toolChoiceValue.function) ? toolChoiceValue.function : {};
    if (isNonEmptyString(functionInfo.name)) {
      return {
        type: "tool",
        name: functionInfo.name,
      };
    }
  }

  return null;
}

function convertResponsesReasoningToClaude(
  source: Record<string, unknown>,
  target: Record<string, unknown>
): void {
  const reasoning = isRecord(source.reasoning) ? source.reasoning : null;
  if (!reasoning || typeof reasoning.effort !== "string") {
    return;
  }

  switch (reasoning.effort) {
    case "minimal":
      target.thinking = { type: "disabled" };
      break;
    case "low":
      target.thinking = { type: "enabled", budget_tokens: 2048 };
      break;
    case "medium":
      target.thinking = { type: "enabled", budget_tokens: 8192 };
      break;
    case "high":
      target.thinking = { type: "enabled", budget_tokens: 24576 };
      break;
    default:
      break;
  }
}

function convertOpenAIToolsToClaude(toolsValue: unknown): Array<Record<string, unknown>> | null {
  if (!Array.isArray(toolsValue)) {
    return null;
  }

  const tools: Array<Record<string, unknown>> = [];

  for (const rawTool of toolsValue) {
    if (!isRecord(rawTool)) {
      continue;
    }

    const functionTool = isRecord(rawTool.function) ? rawTool.function : rawTool;
    if (!isNonEmptyString(functionTool.name)) {
      continue;
    }

    const tool: Record<string, unknown> = {
      name: functionTool.name,
      input_schema: isRecord(functionTool.parameters)
        ? functionTool.parameters
        : { type: "object", properties: {} },
    };

    if (isNonEmptyString(functionTool.description)) {
      tool.description = functionTool.description;
    }

    tools.push(tool);
  }

  return tools.length > 0 ? tools : null;
}

function convertOpenAIToolChoiceToClaude(
  toolChoiceValue: unknown,
  parallelToolCalls: unknown
): Record<string, unknown> | null {
  let toolChoice: Record<string, unknown> | null = null;

  if (typeof toolChoiceValue === "string") {
    if (
      toolChoiceValue === "auto" ||
      toolChoiceValue === "none" ||
      toolChoiceValue === "required"
    ) {
      toolChoice = { type: toolChoiceValue };
    }
  } else if (isRecord(toolChoiceValue)) {
    const type = typeof toolChoiceValue.type === "string" ? toolChoiceValue.type : "";
    if (type === "function") {
      const functionInfo = isRecord(toolChoiceValue.function) ? toolChoiceValue.function : {};
      if (isNonEmptyString(functionInfo.name)) {
        toolChoice = {
          type: "tool",
          name: functionInfo.name,
        };
      }
    }
  }

  if (parallelToolCalls === false) {
    toolChoice = toolChoice ?? { type: "auto" };
    toolChoice.disable_parallel_tool_use = true;
  }

  return toolChoice;
}

function normalizeOpenAIMessage(
  message: Record<string, unknown>,
  items: Record<string, unknown>[]
): void {
  const role = normalizeResponsesRole(message.role);
  const responseMessage = createResponsesMessage(role);
  const content = message.content;

  if (typeof content === "string") {
    appendResponsesText(responseMessage, content);
  } else if (Array.isArray(content)) {
    for (const part of content) {
      if (!isRecord(part)) {
        continue;
      }

      const partType = typeof part.type === "string" ? part.type : "";
      if (partType === "text") {
        appendResponsesText(responseMessage, typeof part.text === "string" ? part.text : "");
        continue;
      }

      if (partType === "image_url" && role !== "assistant") {
        const imageUrl =
          isRecord(part.image_url) && isNonEmptyString(part.image_url.url)
            ? part.image_url.url
            : isNonEmptyString(part.image_url)
              ? part.image_url
              : null;
        if (imageUrl) {
          responseMessage.content.push({
            type: "input_image",
            image_url: imageUrl,
          });
        }
      }
    }
  }

  if (role !== "assistant" || responseMessage.content.length > 0) {
    pushResponsesMessage(items, responseMessage);
  }

  if (role === "assistant" && Array.isArray(message.tool_calls)) {
    for (const rawToolCall of message.tool_calls) {
      if (!isRecord(rawToolCall)) {
        continue;
      }

      const functionInfo = isRecord(rawToolCall.function) ? rawToolCall.function : {};
      if (!isNonEmptyString(rawToolCall.id) || !isNonEmptyString(functionInfo.name)) {
        continue;
      }

      items.push({
        type: "function_call",
        call_id: rawToolCall.id,
        name: functionInfo.name,
        arguments:
          typeof functionInfo.arguments === "string"
            ? functionInfo.arguments
            : stringifyUnknownJson(functionInfo.arguments ?? {}),
      });
    }
  }

  if (role === "user" && isNonEmptyString(message.tool_call_id)) {
    items.push({
      type: "function_call_output",
      call_id: message.tool_call_id,
      output: typeof message.content === "string" ? message.content : stringifyUnknownJson(message.content),
    });
  }
}

function normalizeClaudeMessage(
  message: Record<string, unknown>,
  items: Record<string, unknown>[]
): void {
  const role = normalizeResponsesRole(message.role);
  let currentMessage = createResponsesMessage(role);
  const rawContent = message.content;

  const flush = () => {
    currentMessage = pushResponsesMessage(items, currentMessage);
  };

  if (typeof rawContent === "string") {
    appendResponsesText(currentMessage, rawContent);
    flush();
    return;
  }

  if (!Array.isArray(rawContent)) {
    return;
  }

  for (const block of rawContent) {
    if (!isRecord(block)) {
      continue;
    }

    const blockType = typeof block.type === "string" ? block.type : "";
    if (blockType === "text") {
      appendResponsesText(currentMessage, typeof block.text === "string" ? block.text : "");
      continue;
    }

    if (blockType === "image" && role !== "assistant") {
      appendResponsesImage(currentMessage, block);
      continue;
    }

    if (blockType === "tool_use") {
      flush();
      items.push({
        type: "function_call",
        call_id: isNonEmptyString(block.id) ? block.id : `tool_${Date.now()}`,
        name: normalizeClaudeToolName(block.name),
        arguments: stringifyUnknownJson(block.input ?? {}),
      });
      continue;
    }

    if (blockType === "tool_result") {
      flush();
      if (!isNonEmptyString(block.tool_use_id)) {
        continue;
      }

      items.push({
        type: "function_call_output",
        call_id: block.tool_use_id,
        output: extractClaudeToolResultOutput(block.content),
      });
    }
  }

  flush();
}

function applyStructuredOutputToResponses(
  source: Record<string, unknown>,
  target: Record<string, unknown>
): void {
  const responseFormat = source.response_format;
  if (!isRecord(responseFormat)) {
    return;
  }

  const type = typeof responseFormat.type === "string" ? responseFormat.type : "";
  if (!type) {
    return;
  }

  target.text = isRecord(target.text) ? target.text : {};
  const textConfig = target.text as Record<string, unknown>;

  if (type === "json_schema") {
    const jsonSchema = isRecord(responseFormat.json_schema) ? responseFormat.json_schema : null;
    if (!jsonSchema) {
      throw new ProxyError("response_format.json_schema is required when type=json_schema", 400);
    }

    const schemaValue = isRecord(jsonSchema.schema)
      ? jsonSchema.schema
      : isRecord(jsonSchema)
        ? jsonSchema
        : null;

    textConfig.format = {
      type: "json_schema",
      name:
        (typeof jsonSchema.name === "string" && jsonSchema.name.trim()) || "structured_output",
      schema: schemaValue ?? {},
      strict: jsonSchema.strict === true,
    };
    return;
  }

  if (type === "json_object") {
    textConfig.format = { type: "json_object" };
  }
}

function buildResponsesRequestFromOpenAI(
  input: Record<string, unknown>
): Record<string, unknown> {
  const output: Record<string, unknown> = {
    model: typeof input.model === "string" ? input.model : null,
    input: [],
  };

  if (typeof input.temperature === "number") output.temperature = input.temperature;
  if (typeof input.top_p === "number") output.top_p = input.top_p;
  if (typeof input.stream === "boolean") output.stream = input.stream;
  if (typeof input.max_tokens === "number") output.max_output_tokens = input.max_tokens;

  const items: Record<string, unknown>[] = [];
  const messages = Array.isArray(input.messages) ? input.messages : [];
  for (const message of messages) {
    if (isRecord(message)) {
      normalizeOpenAIMessage(message, items);
    }
  }
  output.input = items;

  if (Array.isArray(input.tools) && input.tools.length > 0) {
    output.tools = input.tools;
  }
  if (input.tool_choice !== undefined) {
    output.tool_choice = input.tool_choice;
  }
  if (input.parallel_tool_calls !== undefined) {
    output.parallel_tool_calls = input.parallel_tool_calls;
  }
  if (isRecord(input.reasoning)) {
    output.reasoning = input.reasoning;
  }
  if (isRecord(input.metadata)) {
    output.metadata = input.metadata;
  }
  if (typeof input.user === "string") {
    output.user = input.user;
  }

  applyStructuredOutputToResponses(input, output);

  return output;
}

function buildResponsesRequestFromClaude(
  input: Record<string, unknown>,
  provider: Provider
): Record<string, unknown> {
  const output: Record<string, unknown> = {
    model: typeof input.model === "string" ? input.model : null,
    input: [],
  };

  if (typeof input.stream === "boolean") output.stream = input.stream;
  if (typeof input.max_tokens === "number") output.max_output_tokens = input.max_tokens;
  if (typeof input.temperature === "number") output.temperature = input.temperature;
  if (typeof input.top_p === "number") output.top_p = input.top_p;

  const items: Record<string, unknown>[] = [];

  const systemValue = input.system;
  if (typeof systemValue === "string" && systemValue.trim()) {
    items.push({
      type: "message",
      role: "developer",
      content: [{ type: "input_text", text: systemValue }],
    });
  } else if (Array.isArray(systemValue)) {
    for (const item of systemValue) {
      if (typeof item === "string" && item.trim()) {
        items.push({
          type: "message",
          role: "developer",
          content: [{ type: "input_text", text: item }],
        });
      } else if (isRecord(item) && item.type === "text" && typeof item.text === "string" && item.text.trim()) {
        items.push({
          type: "message",
          role: "developer",
          content: [{ type: "input_text", text: item.text }],
        });
      }
    }
  }

  const messages = Array.isArray(input.messages) ? input.messages : [];
  for (const message of messages) {
    if (!isRecord(message)) {
      continue;
    }
    normalizeClaudeMessage(message, items);
  }

  output.input = items;

  const tools = convertClaudeTools(input.tools);
  if (tools) {
    output.tools = tools;
  }

  const toolChoice = convertClaudeToolChoice(input.tool_choice);
  if (toolChoice !== null) {
    output.tool_choice = toolChoice;
  }

  if (isRecord(input.metadata)) {
    output.metadata = input.metadata;
  }

  const disableParallelToolUse =
    isRecord(input.tool_choice) && typeof input.tool_choice.disable_parallel_tool_use === "boolean"
      ? input.tool_choice.disable_parallel_tool_use
      : null;
  if (disableParallelToolUse !== null) {
    output.parallel_tool_calls = !disableParallelToolUse;
  }

  convertClaudeThinkingToResponses(input, output);
  return output;
}

function buildOpenAIChatRequestFromClaude(
  input: Record<string, unknown>
): Record<string, unknown> {
  const output: Record<string, unknown> = {
    model: typeof input.model === "string" ? input.model : null,
    messages: [],
  };

  if (typeof input.stream === "boolean") output.stream = input.stream;
  if (typeof input.max_tokens === "number") output.max_tokens = input.max_tokens;
  if (typeof input.temperature === "number") output.temperature = input.temperature;
  if (typeof input.top_p === "number") output.top_p = input.top_p;
  if (Array.isArray(input.stop_sequences) && input.stop_sequences.length > 0) {
    output.stop = input.stop_sequences;
  }

  const messages: Record<string, unknown>[] = [];
  const systemParts: OpenAIContentPart[] = [];
  const systemValue = input.system;
  if (typeof systemValue === "string") {
    appendOpenAITextPart(systemParts, systemValue);
  } else if (Array.isArray(systemValue)) {
    for (const item of systemValue) {
      if (typeof item === "string") {
        appendOpenAITextPart(systemParts, item);
      } else if (isRecord(item) && item.type === "text" && typeof item.text === "string") {
        appendOpenAITextPart(systemParts, item.text);
      }
    }
  }

  if (systemParts.length > 0) {
    messages.push({
      role: "system",
      content: buildOpenAIContentValue(systemParts),
    });
  }

  const rawMessages = Array.isArray(input.messages) ? input.messages : [];
  for (const rawMessage of rawMessages) {
    if (!isRecord(rawMessage)) {
      continue;
    }

    const role = rawMessage.role === "assistant" ? "assistant" : "user";
    const rawContent = rawMessage.content;

    if (typeof rawContent === "string") {
      const parts: OpenAIContentPart[] = [];
      appendOpenAITextPart(parts, rawContent);
      if (role === "assistant") {
        const content = buildOpenAIContentValue(parts);
        if (content !== undefined) {
          messages.push({
            role: "assistant",
            content,
          });
        }
      } else {
        pushOpenAITextMessage(messages, "user", parts);
      }
      continue;
    }

    if (!Array.isArray(rawContent)) {
      continue;
    }

    let textOrImageParts: OpenAIContentPart[] = [];
    const toolCalls: Array<Record<string, unknown>> = [];

    for (const block of rawContent) {
      if (!isRecord(block)) {
        continue;
      }

      const blockType = typeof block.type === "string" ? block.type : "";
      if (blockType === "text") {
        appendOpenAITextPart(textOrImageParts, typeof block.text === "string" ? block.text : "");
        continue;
      }

      if (blockType === "image" && role !== "assistant") {
        appendOpenAIImagePart(textOrImageParts, block);
        continue;
      }

      if (blockType === "tool_use" && role === "assistant") {
        toolCalls.push({
          id: isNonEmptyString(block.id) ? block.id : `call_${Date.now()}`,
          type: "function",
          function: {
            name: normalizeClaudeToolName(block.name),
            arguments: stringifyUnknownJson(block.input ?? {}),
          },
        });
        continue;
      }

      if (blockType === "tool_result" && role === "user") {
        textOrImageParts = pushOpenAITextMessage(messages, "user", textOrImageParts);
        if (isNonEmptyString(block.tool_use_id)) {
          messages.push({
            role: "tool",
            tool_call_id: block.tool_use_id,
            content: extractClaudeToolResultOutput(block.content),
          });
        }
      }
    }

    if (role === "assistant") {
      const assistantMessage: Record<string, unknown> = {
        role: "assistant",
      };
      const content = buildOpenAIContentValue(textOrImageParts);
      if (content !== undefined) {
        assistantMessage.content = content;
      } else if (toolCalls.length > 0) {
        assistantMessage.content = null;
      } else {
        continue;
      }

      if (toolCalls.length > 0) {
        assistantMessage.tool_calls = toolCalls;
      }

      messages.push(assistantMessage);
    } else {
      pushOpenAITextMessage(messages, "user", textOrImageParts);
    }
  }

  output.messages = messages;

  const tools = convertClaudeToolsToOpenAI(input.tools);
  if (tools) {
    output.tools = tools;
  }

  const toolChoice = convertClaudeToolChoiceToOpenAI(input.tool_choice);
  if (toolChoice !== null) {
    output.tool_choice = toolChoice;
  }

  const disableParallelToolUse =
    isRecord(input.tool_choice) && typeof input.tool_choice.disable_parallel_tool_use === "boolean"
      ? input.tool_choice.disable_parallel_tool_use
      : null;
  if (disableParallelToolUse !== null) {
    output.parallel_tool_calls = !disableParallelToolUse;
  }

  if (isRecord(input.metadata)) {
    output.metadata = input.metadata;
  }

  convertClaudeThinkingToOpenAI(input, output);
  return output;
}

function buildClaudeRequestFromOpenAI(
  input: Record<string, unknown>
): Record<string, unknown> {
  const output: Record<string, unknown> = {
    model: typeof input.model === "string" ? input.model : null,
    messages: [],
  };

  if (typeof input.stream === "boolean") output.stream = input.stream;
  if (typeof input.max_tokens === "number") output.max_tokens = input.max_tokens;
  if (typeof input.temperature === "number") output.temperature = input.temperature;
  if (typeof input.top_p === "number") output.top_p = input.top_p;

  if (typeof input.stop === "string") {
    output.stop_sequences = [input.stop];
  } else if (Array.isArray(input.stop) && input.stop.every((item) => typeof item === "string")) {
    output.stop_sequences = input.stop;
  }

  const systemBlocks: Array<Record<string, unknown>> = [];
  const messages: Array<Record<string, unknown>> = [];

  const pushClaudeMessage = (role: "user" | "assistant", block: Record<string, unknown>) => {
    const last = messages[messages.length - 1];
    if (last && last.role === role && Array.isArray(last.content)) {
      (last.content as Array<Record<string, unknown>>).push(block);
      return;
    }

    messages.push({
      role,
      content: [block],
    });
  };

  const rawMessages = Array.isArray(input.messages) ? input.messages : [];
  for (const rawMessage of rawMessages) {
    if (!isRecord(rawMessage)) {
      continue;
    }

    const role =
      rawMessage.role === "assistant"
        ? "assistant"
        : rawMessage.role === "system"
          ? "system"
          : rawMessage.role === "tool"
            ? "tool"
            : "user";

    const rawContent = rawMessage.content;
    const toolCallId =
      role === "tool" && isNonEmptyString(rawMessage.tool_call_id) ? rawMessage.tool_call_id : null;
    const appendAssistantToolCalls = () => {
      if (role !== "assistant" || !Array.isArray(rawMessage.tool_calls)) {
        return;
      }

      for (const rawToolCall of rawMessage.tool_calls) {
        if (!isRecord(rawToolCall)) {
          continue;
        }

        const functionInfo = isRecord(rawToolCall.function) ? rawToolCall.function : {};
        if (!isNonEmptyString(rawToolCall.id) || !isNonEmptyString(functionInfo.name)) {
          continue;
        }

        pushClaudeMessage("assistant", {
          type: "tool_use",
          id: rawToolCall.id,
          name: functionInfo.name,
          input: parseJsonString(functionInfo.arguments),
        });
      }
    };

    if (typeof rawContent === "string") {
      if (role === "system") {
        if (rawContent.trim()) {
          systemBlocks.push({ type: "text", text: rawContent });
        }
        continue;
      }

      if (role === "tool" && toolCallId) {
        pushClaudeMessage("user", {
          type: "tool_result",
          tool_use_id: toolCallId,
          content: rawContent,
        });
        continue;
      }

      if (role !== "tool") {
        pushClaudeMessage(role === "assistant" ? "assistant" : "user", {
          type: "text",
          text: rawContent,
        });
      }
      appendAssistantToolCalls();
      continue;
    }

    if (!Array.isArray(rawContent)) {
      continue;
    }

    for (const part of rawContent) {
      if (!isRecord(part)) {
        continue;
      }

      const partType = typeof part.type === "string" ? part.type : "";
      if (partType === "text" && typeof part.text === "string") {
        if (role === "system") {
          if (part.text.trim()) {
            systemBlocks.push({ type: "text", text: part.text });
          }
        } else if (role !== "tool") {
          pushClaudeMessage(role === "assistant" ? "assistant" : "user", {
            type: "text",
            text: part.text,
          });
        }
        continue;
      }

      if (partType === "image_url" && role === "user") {
        const imageUrl =
          isRecord(part.image_url) && isNonEmptyString(part.image_url.url)
            ? part.image_url.url
            : isNonEmptyString(part.image_url)
              ? part.image_url
              : null;
        if (imageUrl) {
          pushClaudeMessage("user", {
            type: "image",
            source: buildClaudeImageSource(imageUrl),
          });
        }
      }
    }

    appendAssistantToolCalls();
  }

  output.messages = messages;
  if (systemBlocks.length > 0) {
    output.system = systemBlocks;
  }

  const tools = convertOpenAIToolsToClaude(input.tools);
  if (tools) {
    output.tools = tools;
  }

  const toolChoice = convertOpenAIToolChoiceToClaude(
    input.tool_choice,
    input.parallel_tool_calls
  );
  if (toolChoice) {
    output.tool_choice = toolChoice;
  }

  convertOpenAIReasoningToClaude(input, output);
  return output;
}

function buildClaudeRequestFromResponses(
  input: Record<string, unknown>
): Record<string, unknown> {
  const output: Record<string, unknown> = {
    model: typeof input.model === "string" ? input.model : null,
    messages: [],
  };

  if (typeof input.stream === "boolean") output.stream = input.stream;
  if (typeof input.max_output_tokens === "number") output.max_tokens = input.max_output_tokens;
  if (typeof input.temperature === "number") output.temperature = input.temperature;
  if (typeof input.top_p === "number") output.top_p = input.top_p;

  const systemBlocks: Array<Record<string, unknown>> = [];
  const instructions = typeof input.instructions === "string" ? input.instructions.trim() : "";
  if (instructions) {
    systemBlocks.push({ type: "text", text: instructions });
  }

  const messages: Array<Record<string, unknown>> = [];

  const pushClaudeMessageBlock = (
    role: "user" | "assistant",
    block: Record<string, unknown>
  ) => {
    const last = messages[messages.length - 1];
    if (last && last.role === role && Array.isArray(last.content)) {
      (last.content as Array<Record<string, unknown>>).push(block);
      return;
    }

    messages.push({
      role,
      content: [block],
    });
  };

  const rawInput = Array.isArray(input.input) ? input.input : [];
  for (const item of rawInput) {
    if (!isRecord(item)) {
      continue;
    }

    const itemType = typeof item.type === "string" ? item.type : "message";
    if (itemType === "function_call") {
      if (!isNonEmptyString(item.call_id) || !isNonEmptyString(item.name)) {
        continue;
      }
      pushClaudeMessageBlock("assistant", {
        type: "tool_use",
        id: item.call_id,
        name: normalizeClaudeToolName(item.name),
        input: parseJsonString(item.arguments),
      });
      continue;
    }

    if (itemType === "function_call_output") {
      if (!isNonEmptyString(item.call_id)) {
        continue;
      }
      pushClaudeMessageBlock("user", {
        type: "tool_result",
        tool_use_id: item.call_id,
        content: typeof item.output === "string" ? item.output : stringifyUnknownJson(item.output),
      });
      continue;
    }

    if (itemType === "tool_outputs" && Array.isArray(item.outputs)) {
      for (const rawOutput of item.outputs) {
        if (!isRecord(rawOutput) || !isNonEmptyString(rawOutput.call_id)) {
          continue;
        }
        pushClaudeMessageBlock("user", {
          type: "tool_result",
          tool_use_id: rawOutput.call_id,
          content:
            typeof rawOutput.output === "string"
              ? rawOutput.output
              : stringifyUnknownJson(rawOutput.output),
        });
      }
      continue;
    }

    const rawRole = item.role;
    const role =
      rawRole === "assistant"
        ? "assistant"
        : rawRole === "developer" || rawRole === "system"
          ? "developer"
          : "user";

    const rawContent = item.content;
    const contentParts = Array.isArray(rawContent) ? rawContent : typeof rawContent === "string" ? [{ type: role === "assistant" ? "output_text" : "input_text", text: rawContent }] : [];

    for (const part of contentParts) {
      if (!isRecord(part)) {
        continue;
      }

      const partType = typeof part.type === "string" ? part.type : "";
      if ((partType === "input_text" || partType === "output_text") && typeof part.text === "string") {
        if (role === "developer") {
          systemBlocks.push({ type: "text", text: part.text });
        } else {
          pushClaudeMessageBlock(role === "assistant" ? "assistant" : "user", {
            type: "text",
            text: part.text,
          });
        }
        continue;
      }

      if (partType === "input_image" && isNonEmptyString(part.image_url) && role !== "assistant") {
        pushClaudeMessageBlock("user", {
          type: "image",
          source: buildClaudeImageSource(part.image_url),
        });
      }
    }
  }

  output.messages = messages;
  if (systemBlocks.length > 0) {
    output.system = systemBlocks;
  }

  const tools = convertResponsesToolsToClaude(input.tools);
  if (tools) {
    output.tools = tools;
  }

  const toolChoice = convertResponsesToolChoiceToClaude(input.tool_choice);
  if (toolChoice) {
    output.tool_choice = toolChoice;
  }

  if (input.parallel_tool_calls !== undefined) {
    output.tool_choice = isRecord(output.tool_choice) ? { ...output.tool_choice } : { type: "auto" };
    (output.tool_choice as Record<string, unknown>).disable_parallel_tool_use =
      input.parallel_tool_calls === false;
  }

  convertResponsesReasoningToClaude(input, output);
  return output;
}

function buildOpenAIChatRequestFromResponses(
  input: Record<string, unknown>
): Record<string, unknown> {
  const output: Record<string, unknown> = {
    model: typeof input.model === "string" ? input.model : null,
    messages: [],
  };

  if (typeof input.stream === "boolean") output.stream = input.stream;
  if (typeof input.max_output_tokens === "number") output.max_tokens = input.max_output_tokens;
  if (typeof input.temperature === "number") output.temperature = input.temperature;
  if (typeof input.top_p === "number") output.top_p = input.top_p;

  const messages: Record<string, unknown>[] = [];
  const instructions = typeof input.instructions === "string" ? input.instructions.trim() : "";
  if (instructions) {
    messages.push({ role: "system", content: instructions });
  }

  const rawInput = Array.isArray(input.input) ? input.input : [];
  for (const item of rawInput) {
    if (!isRecord(item)) {
      continue;
    }

    const itemType = typeof item.type === "string" ? item.type : "message";
    if (itemType === "function_call") {
      if (!isNonEmptyString(item.call_id) || !isNonEmptyString(item.name)) {
        continue;
      }

      messages.push({
        role: "assistant",
        content: null,
        tool_calls: [
          {
            id: item.call_id,
            type: "function",
            function: {
              name: item.name,
              arguments:
                typeof item.arguments === "string"
                  ? item.arguments
                  : stringifyUnknownJson(item.arguments),
            },
          },
        ],
      });
      continue;
    }

    if (itemType === "function_call_output") {
      if (!isNonEmptyString(item.call_id)) {
        continue;
      }
      messages.push({
        role: "tool",
        tool_call_id: item.call_id,
        content:
          typeof item.output === "string" ? item.output : stringifyUnknownJson(item.output),
      });
      continue;
    }

    if (itemType === "tool_outputs" && Array.isArray(item.outputs)) {
      for (const rawOutput of item.outputs) {
        if (!isRecord(rawOutput) || !isNonEmptyString(rawOutput.call_id)) {
          continue;
        }
        messages.push({
          role: "tool",
          tool_call_id: rawOutput.call_id,
          content:
            typeof rawOutput.output === "string"
              ? rawOutput.output
              : stringifyUnknownJson(rawOutput.output),
        });
      }
      continue;
    }

    const role =
      item.role === "assistant"
        ? "assistant"
        : item.role === "developer" || item.role === "system"
          ? "system"
          : "user";

    const rawContent = item.content;
    const parts = Array.isArray(rawContent) ? rawContent : [];
    const messageParts: Array<Record<string, unknown>> = [];

    for (const part of parts) {
      if (!isRecord(part)) {
        continue;
      }

      const partType = typeof part.type === "string" ? part.type : "";
      if ((partType === "input_text" || partType === "output_text") && typeof part.text === "string") {
        messageParts.push({ type: "text", text: part.text });
        continue;
      }

      if (partType === "input_image" && isNonEmptyString(part.image_url) && role !== "assistant") {
        messageParts.push({
          type: "image_url",
          image_url: {
            url: part.image_url,
          },
        });
      }
    }

    if (messageParts.length === 0) {
      continue;
    }

    messages.push({
      role,
      content:
        messageParts.length === 1 && messageParts[0].type === "text"
          ? messageParts[0].text
          : messageParts,
    });
  }

  output.messages = messages;

  if (Array.isArray(input.tools) && input.tools.length > 0) {
    output.tools = input.tools;
  }

  if (input.tool_choice !== undefined) {
    output.tool_choice = input.tool_choice;
  }

  if (input.parallel_tool_calls !== undefined) {
    output.parallel_tool_calls = input.parallel_tool_calls;
  }

  if (isRecord(input.reasoning)) {
    output.reasoning = input.reasoning;
  }

  return output;
}

function getResponseOutputText(response: ResponseObject): string {
  const output = Array.isArray(response.output) ? response.output : [];
  const segments: string[] = [];

  for (const item of output) {
    if (!isRecord(item)) continue;
    const content = Array.isArray(item.content) ? item.content : [];
    for (const part of content) {
      if (!isRecord(part)) continue;
      if (part.type === "output_text" && typeof part.text === "string") {
        segments.push(part.text);
      }
    }
  }

  return segments.join("");
}

function getOpenAIMessageText(content: unknown): string {
  if (typeof content === "string") {
    return content;
  }

  if (!Array.isArray(content)) {
    return "";
  }

  return content
    .filter((part) => isRecord(part) && part.type === "text" && typeof part.text === "string")
    .map((part) => (part as Record<string, unknown>).text as string)
    .join("");
}

function toClaudeUsageFromOpenAI(usageValue: unknown): {
  input_tokens: number;
  output_tokens: number;
  cache_creation_input_tokens?: number;
  cache_read_input_tokens?: number;
} {
  const usage = isRecord(usageValue) ? usageValue : {};
  const promptTokensDetails = isRecord(usage.prompt_tokens_details) ? usage.prompt_tokens_details : {};

  const normalized: {
    input_tokens: number;
    output_tokens: number;
    cache_creation_input_tokens?: number;
    cache_read_input_tokens?: number;
  } = {
    input_tokens: typeof usage.prompt_tokens === "number" ? usage.prompt_tokens : 0,
    output_tokens: typeof usage.completion_tokens === "number" ? usage.completion_tokens : 0,
  };

  if (typeof promptTokensDetails.cached_tokens === "number") {
    normalized.cache_read_input_tokens = promptTokensDetails.cached_tokens;
  }

  return normalized;
}

function buildClaudeContentFromOpenAIMessage(
  message: Record<string, unknown>
): Array<Record<string, unknown>> {
  const content: Array<Record<string, unknown>> = [];
  const text = getOpenAIMessageText(message.content);
  if (text) {
    content.push({ type: "text", text });
  }

  if (Array.isArray(message.tool_calls)) {
    for (const rawToolCall of message.tool_calls) {
      if (!isRecord(rawToolCall)) {
        continue;
      }

      const functionInfo = isRecord(rawToolCall.function) ? rawToolCall.function : {};
      content.push({
        type: "tool_use",
        id: isNonEmptyString(rawToolCall.id) ? rawToolCall.id : `tool_${Date.now()}`,
        name: normalizeClaudeToolName(functionInfo.name),
        input: parseJsonString(functionInfo.arguments),
      });
    }
  }

  return content;
}

function mapOpenAIFinishReasonToClaude(
  finishReason: unknown,
  hasToolCall: boolean
): "end_turn" | "max_tokens" | "tool_use" {
  if (hasToolCall || finishReason === "tool_calls" || finishReason === "function_call") {
    return "tool_use";
  }

  if (finishReason === "length") {
    return "max_tokens";
  }

  return "end_turn";
}

function mapOpenAIToClaude(response: ResponseObject): ResponseObject {
  const choices = Array.isArray(response.choices) ? response.choices : [];
  const firstChoice = choices.find((choice) => isRecord(choice)) as Record<string, unknown> | undefined;
  const message = firstChoice && isRecord(firstChoice.message) ? firstChoice.message : {};
  const content = buildClaudeContentFromOpenAIMessage(message);
  const stopReason = mapOpenAIFinishReasonToClaude(
    firstChoice?.finish_reason,
    content.some((block) => block.type === "tool_use")
  );

  return {
    id: response.id ?? `msg_${Date.now()}`,
    type: "message",
    role: "assistant",
    model: response.model ?? "",
    content: content.length > 0 ? content : [{ type: "text", text: "" }],
    stop_reason: stopReason,
    stop_sequence: null,
    usage: toClaudeUsageFromOpenAI(response.usage),
  };
}

function toResponsesUsageFromClaude(usageValue: unknown): {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cache_creation_input_tokens?: number;
  cache_read_input_tokens?: number;
} {
  const usage = isRecord(usageValue) ? usageValue : {};
  const normalized: {
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
    cache_creation_input_tokens?: number;
    cache_read_input_tokens?: number;
  } = {
    input_tokens: typeof usage.input_tokens === "number" ? usage.input_tokens : 0,
    output_tokens: typeof usage.output_tokens === "number" ? usage.output_tokens : 0,
    total_tokens:
      (typeof usage.input_tokens === "number" ? usage.input_tokens : 0) +
      (typeof usage.output_tokens === "number" ? usage.output_tokens : 0),
  };

  if (typeof usage.cache_creation_input_tokens === "number") {
    normalized.cache_creation_input_tokens = usage.cache_creation_input_tokens;
  }

  if (typeof usage.cache_read_input_tokens === "number") {
    normalized.cache_read_input_tokens = usage.cache_read_input_tokens;
  }

  return normalized;
}

function mapClaudeToResponses(response: ResponseObject): ResponseObject {
  const rawContent = Array.isArray(response.content) ? response.content : [];
  const output: Array<Record<string, unknown>> = [];
  const textParts: string[] = [];

  for (const block of rawContent) {
    if (!isRecord(block)) {
      continue;
    }

    const blockType = typeof block.type === "string" ? block.type : "";
    if (blockType === "text" && typeof block.text === "string") {
      textParts.push(block.text);
      continue;
    }

    if (blockType === "tool_use") {
      output.push({
        type: "function_call",
        call_id: isNonEmptyString(block.id) ? block.id : `call_${Date.now()}`,
        name: normalizeClaudeToolName(block.name),
        arguments: stringifyUnknownJson(block.input ?? {}),
      });
    }
  }

  if (textParts.length > 0) {
    output.unshift({
      id: isNonEmptyString(response.id) ? `msg_${response.id}` : `msg_${Date.now()}`,
      type: "message",
      role: "assistant",
      status: "completed",
      content: [
        {
          type: "output_text",
          text: textParts.join(""),
          annotations: [],
          logprobs: [],
        },
      ],
    });
  }

  return {
    id: response.id ?? `resp_${Date.now()}`,
    object: "response",
    created_at: Math.floor(Date.now() / 1000),
    model: response.model ?? "",
    status: "completed",
    output,
    usage: toResponsesUsageFromClaude(response.usage),
  };
}

function mapResponsesToOpenAI(response: ResponseObject): ResponseObject {
  const usage = isRecord(response.usage) ? response.usage : {};
  const text = getResponseOutputText(response);

  return {
    id: response.id ?? `chatcmpl-${Date.now()}`,
    object: "chat.completion",
    created:
      typeof response.created_at === "number"
        ? response.created_at
        : Math.floor(Date.now() / 1000),
    model: response.model ?? "",
    choices: [
      {
        index: 0,
        message: {
          role: "assistant",
          content: text,
        },
        finish_reason: "stop",
      },
    ],
    usage: {
      prompt_tokens: usage.input_tokens ?? 0,
      completion_tokens: usage.output_tokens ?? 0,
      total_tokens: usage.total_tokens ?? 0,
    },
  };
}

function mapResponsesToClaude(response: ResponseObject): ResponseObject {
  const text = getResponseOutputText(response);

  return {
    id: response.id ?? `msg_${Date.now()}`,
    type: "message",
    role: "assistant",
    model: response.model ?? "",
    content: [{ type: "text", text }],
    stop_reason: "end_turn",
    stop_sequence: null,
    usage: toClaudeUsage(response.usage),
  };
}

function toClaudeUsage(usageValue: unknown): {
  input_tokens: number;
  output_tokens: number;
  cache_creation_input_tokens?: number;
  cache_read_input_tokens?: number;
} {
  const usage = isRecord(usageValue) ? usageValue : {};
  const normalized: {
    input_tokens: number;
    output_tokens: number;
    cache_creation_input_tokens?: number;
    cache_read_input_tokens?: number;
  } = {
    input_tokens: typeof usage.input_tokens === "number" ? usage.input_tokens : 0,
    output_tokens: typeof usage.output_tokens === "number" ? usage.output_tokens : 0,
  };

  if (typeof usage.cache_creation_input_tokens === "number") {
    normalized.cache_creation_input_tokens = usage.cache_creation_input_tokens;
  }

  if (typeof usage.cache_read_input_tokens === "number") {
    normalized.cache_read_input_tokens = usage.cache_read_input_tokens;
  }

  return normalized;
}

function toOpenAIUsageFromClaude(usageValue: unknown): {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
} {
  const usage = isRecord(usageValue) ? usageValue : {};
  const promptTokens = typeof usage.input_tokens === "number" ? usage.input_tokens : 0;
  const completionTokens = typeof usage.output_tokens === "number" ? usage.output_tokens : 0;

  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
  };
}

function mapClaudeFinishReasonToOpenAI(
  stopReason: unknown,
  hasToolCalls: boolean
): "stop" | "length" | "tool_calls" {
  if (hasToolCalls || stopReason === "tool_use") {
    return "tool_calls";
  }

  if (stopReason === "max_tokens") {
    return "length";
  }

  return "stop";
}

function mapClaudeToOpenAI(response: ResponseObject): ResponseObject {
  const rawContent = Array.isArray(response.content) ? response.content : [];
  const textParts: string[] = [];
  const toolCalls: Array<Record<string, unknown>> = [];

  for (const block of rawContent) {
    if (!isRecord(block)) {
      continue;
    }

    const blockType = typeof block.type === "string" ? block.type : "";
    if (blockType === "text" && typeof block.text === "string") {
      textParts.push(block.text);
      continue;
    }

    if (blockType === "tool_use") {
      toolCalls.push({
        id: isNonEmptyString(block.id) ? block.id : `call_${Date.now()}`,
        type: "function",
        function: {
          name: normalizeClaudeToolName(block.name),
          arguments: stringifyUnknownJson(block.input ?? {}),
        },
      });
    }
  }

  return {
    id: response.id ?? `chatcmpl-${Date.now()}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: response.model ?? "",
    choices: [
      {
        index: 0,
        message: {
          role: "assistant",
          content: textParts.length > 0 ? textParts.join("") : null,
          ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
        },
        finish_reason: mapClaudeFinishReasonToOpenAI(response.stop_reason, toolCalls.length > 0),
      },
    ],
    usage: toOpenAIUsageFromClaude(response.usage),
  };
}

function toResponsesUsageFromOpenAI(usageValue: unknown): {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cache_read_input_tokens?: number;
} {
  const usage = isRecord(usageValue) ? usageValue : {};
  const promptTokens = typeof usage.prompt_tokens === "number" ? usage.prompt_tokens : 0;
  const completionTokens = typeof usage.completion_tokens === "number" ? usage.completion_tokens : 0;
  const promptTokensDetails = isRecord(usage.prompt_tokens_details) ? usage.prompt_tokens_details : {};

  const normalized: {
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
    cache_read_input_tokens?: number;
  } = {
    input_tokens: promptTokens,
    output_tokens: completionTokens,
    total_tokens: typeof usage.total_tokens === "number" ? usage.total_tokens : promptTokens + completionTokens,
  };

  if (typeof promptTokensDetails.cached_tokens === "number") {
    normalized.cache_read_input_tokens = promptTokensDetails.cached_tokens;
  }

  return normalized;
}

function mapOpenAIToResponses(response: ResponseObject): ResponseObject {
  const choices = Array.isArray(response.choices) ? response.choices : [];
  const firstChoice = choices.find((choice) => isRecord(choice)) as Record<string, unknown> | undefined;
  const message = firstChoice && isRecord(firstChoice.message) ? firstChoice.message : {};
  const output: Array<Record<string, unknown>> = [];
  const text = getOpenAIMessageText(message.content);

  if (text) {
    output.push({
      id: isNonEmptyString(response.id) ? `msg_${response.id}` : `msg_${Date.now()}`,
      type: "message",
      role: "assistant",
      status: "completed",
      content: [
        {
          type: "output_text",
          text,
          annotations: [],
          logprobs: [],
        },
      ],
    });
  }

  if (Array.isArray(message.tool_calls)) {
    for (const rawToolCall of message.tool_calls) {
      if (!isRecord(rawToolCall)) {
        continue;
      }

      const functionInfo = isRecord(rawToolCall.function) ? rawToolCall.function : {};
      if (!isNonEmptyString(rawToolCall.id) || !isNonEmptyString(functionInfo.name)) {
        continue;
      }

      output.push({
        id: isNonEmptyString(rawToolCall.id) ? `fc_${rawToolCall.id}` : `fc_${Date.now()}`,
        type: "function_call",
        call_id: rawToolCall.id,
        name: functionInfo.name,
        arguments:
          typeof functionInfo.arguments === "string"
            ? functionInfo.arguments
            : stringifyUnknownJson(functionInfo.arguments),
      });
    }
  }

  return {
    id: response.id ?? `resp_${Date.now()}`,
    object: "response",
    created_at:
      typeof response.created === "number" ? response.created : Math.floor(Date.now() / 1000),
    model: response.model ?? "",
    status: "completed",
    output,
    usage: toResponsesUsageFromOpenAI(response.usage),
  };
}

function buildClaudeMessageStart(
  state: ResponseStreamToClaudeState,
  usageValue?: unknown
): Record<string, unknown> {
  return {
    type: "message_start",
    message: {
      id: state.id ?? `msg_${Date.now()}`,
      type: "message",
      role: "assistant",
      model: state.model ?? "",
      content: [],
      stop_reason: null,
      stop_sequence: null,
      usage: toClaudeUsage(usageValue),
    },
  };
}

function ensureClaudeMessageStarted(
  state: ResponseStreamToClaudeState,
  outputs: string[],
  usageValue?: unknown
): void {
  if (state.started) {
    return;
  }

  outputs.push(encodeSseData(buildClaudeMessageStart(state, usageValue), "message_start"));
  state.started = true;
}

function openClaudeTextBlock(state: ResponseStreamToClaudeState, outputs: string[]): void {
  if (state.currentBlockType === "text") {
    return;
  }

  outputs.push(
    encodeSseData(
      {
        type: "content_block_start",
        index: state.blockIndex,
        content_block: {
          type: "text",
          text: "",
        },
      },
      "content_block_start"
    )
  );
  state.currentBlockType = "text";
}

function closeClaudeCurrentBlock(
  state: ResponseStreamToClaudeState | OpenAIStreamToClaudeState,
  outputs: string[]
): void {
  if (!state.currentBlockType) {
    return;
  }

  outputs.push(
    encodeSseData(
      {
        type: "content_block_stop",
        index: state.blockIndex,
      },
      "content_block_stop"
    )
  );

  state.blockIndex += 1;
  state.currentBlockType = null;
  state.hasReceivedArgumentsDelta = false;
  if ("currentToolCallIndex" in state) {
    state.currentToolCallIndex = null;
  }
}

function parseResponseFunctionCallArguments(argumentsValue: unknown): unknown {
  return parseJsonString(argumentsValue);
}

function buildClaudeToolUseContentBlock(item: Record<string, unknown>): Record<string, unknown> {
  return {
    type: "tool_use",
    id:
      (typeof item.call_id === "string" && item.call_id) ||
      (typeof item.id === "string" && item.id) ||
      `tool_${Date.now()}`,
    name: normalizeClaudeToolName(item.name),
    input: parseResponseFunctionCallArguments(item.arguments),
  };
}

function mapResponsesStopReason(response: Record<string, unknown>, hasToolCall: boolean): string {
  if (hasToolCall) {
    return "tool_use";
  }

  const stopReason = typeof response.stop_reason === "string" ? response.stop_reason : "";
  if (stopReason === "max_tokens" || stopReason === "stop_sequence") {
    return stopReason;
  }

  return "end_turn";
}

function encodeSseData(payload: unknown, eventName?: string): string {
  const lines: string[] = [];
  if (eventName) {
    lines.push(`event: ${eventName}`);
  }
  lines.push(`data: ${JSON.stringify(payload)}`);
  return `${lines.join("\n")}\n\n`;
}

function translateResponseEventToOpenAI(
  payload: Record<string, unknown>,
  state: ResponseStreamToOpenAIState
): string[] {
  const outputs: string[] = [];
  const type = typeof payload.type === "string" ? payload.type : "";

  if (type === "response.created" && isRecord(payload.response)) {
    const response = payload.response;
    state.id = typeof response.id === "string" ? response.id : state.id;
    state.model = typeof response.model === "string" ? response.model : state.model;
    state.created = typeof response.created_at === "number" ? response.created_at : state.created;
    return outputs;
  }

  if (type === "response.output_text.delta") {
    const delta = typeof payload.delta === "string" ? payload.delta : "";
    if (!state.roleSent) {
      outputs.push(
        encodeSseData({
          id: state.id ?? `chatcmpl-${Date.now()}`,
          object: "chat.completion.chunk",
          created: state.created ?? Math.floor(Date.now() / 1000),
          model: state.model ?? "",
          choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
        })
      );
      state.roleSent = true;
    }

    outputs.push(
      encodeSseData({
        id: state.id ?? `chatcmpl-${Date.now()}`,
        object: "chat.completion.chunk",
        created: state.created ?? Math.floor(Date.now() / 1000),
        model: state.model ?? "",
        choices: [{ index: 0, delta: { content: delta }, finish_reason: null }],
      })
    );
    return outputs;
  }

  if (type === "response.completed" && isRecord(payload.response)) {
    const response = payload.response;
    const usage = isRecord(response.usage) ? response.usage : {};
    state.id = typeof response.id === "string" ? response.id : state.id;
    state.model = typeof response.model === "string" ? response.model : state.model;
    state.created = typeof response.created_at === "number" ? response.created_at : state.created;
    outputs.push(
      encodeSseData({
        id: state.id ?? `chatcmpl-${Date.now()}`,
        object: "chat.completion.chunk",
        created: state.created ?? Math.floor(Date.now() / 1000),
        model: state.model ?? "",
        choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
        usage: {
          prompt_tokens: usage.input_tokens ?? 0,
          completion_tokens: usage.output_tokens ?? 0,
          total_tokens: usage.total_tokens ?? 0,
        },
      })
    );
    outputs.push("data: [DONE]\n\n");
  }

  return outputs;
}

function translateResponseEventToClaude(
  payload: Record<string, unknown>,
  state: ResponseStreamToClaudeState
): string[] {
  const outputs: string[] = [];
  const type = typeof payload.type === "string" ? payload.type : "";

  if (type === "response.created" && isRecord(payload.response)) {
    const response = payload.response;
    state.id = typeof response.id === "string" ? response.id : state.id;
    state.model = typeof response.model === "string" ? response.model : state.model;
    state.created = new Date().toISOString();
    ensureClaudeMessageStarted(state, outputs, response.usage);
    return outputs;
  }

  if (type === "response.output_text.delta") {
    ensureClaudeMessageStarted(state, outputs);
    openClaudeTextBlock(state, outputs);
    outputs.push(
      encodeSseData(
        {
          type: "content_block_delta",
          index: state.blockIndex,
          delta: {
            type: "text_delta",
            text: typeof payload.delta === "string" ? payload.delta : "",
          },
        },
        "content_block_delta"
      )
    );
    return outputs;
  }

  if (type === "response.output_item.added" && isRecord(payload.item)) {
    const item = payload.item;
    if (item.type === "function_call") {
      ensureClaudeMessageStarted(state, outputs);
      closeClaudeCurrentBlock(state, outputs);
      state.hasToolCall = true;

      outputs.push(
        encodeSseData(
          {
            type: "content_block_start",
            index: state.blockIndex,
            content_block: buildClaudeToolUseContentBlock(item),
          },
          "content_block_start"
        )
      );
      state.currentBlockType = "tool_use";

      outputs.push(
        encodeSseData(
          {
            type: "content_block_delta",
            index: state.blockIndex,
            delta: {
              type: "input_json_delta",
              partial_json: "",
            },
          },
          "content_block_delta"
        )
      );
      return outputs;
    }
  }

  if (type === "response.function_call_arguments.delta") {
    if (state.currentBlockType !== "tool_use") {
      return outputs;
    }

    state.hasReceivedArgumentsDelta = true;
    outputs.push(
      encodeSseData(
        {
          type: "content_block_delta",
          index: state.blockIndex,
          delta: {
            type: "input_json_delta",
            partial_json: typeof payload.delta === "string" ? payload.delta : "",
          },
        },
        "content_block_delta"
      )
    );
    return outputs;
  }

  if (type === "response.function_call_arguments.done") {
    if (state.currentBlockType !== "tool_use" || state.hasReceivedArgumentsDelta) {
      return outputs;
    }

    const argumentsText = typeof payload.arguments === "string" ? payload.arguments : "";
    if (!argumentsText) {
      return outputs;
    }

    outputs.push(
      encodeSseData(
        {
          type: "content_block_delta",
          index: state.blockIndex,
          delta: {
            type: "input_json_delta",
            partial_json: argumentsText,
          },
        },
        "content_block_delta"
      )
    );
    return outputs;
  }

  if (type === "response.output_item.done" && isRecord(payload.item)) {
    const item = payload.item;

    if (item.type === "function_call") {
      closeClaudeCurrentBlock(state, outputs);
      return outputs;
    }

    if (item.type === "message" && Array.isArray(item.content) && state.currentBlockType === null) {
      const textSegments = item.content
        .filter((part) => isRecord(part) && part.type === "output_text" && typeof part.text === "string")
        .map((part) => (part as Record<string, unknown>).text as string);

      if (textSegments.length > 0) {
        ensureClaudeMessageStarted(state, outputs);
        openClaudeTextBlock(state, outputs);
        outputs.push(
          encodeSseData(
            {
              type: "content_block_delta",
              index: state.blockIndex,
              delta: {
                type: "text_delta",
                text: textSegments.join(""),
              },
            },
            "content_block_delta"
          )
        );
        closeClaudeCurrentBlock(state, outputs);
      }
    }

    return outputs;
  }

  if (type === "response.completed" && isRecord(payload.response)) {
    const response = payload.response;
    const usage = isRecord(response.usage) ? response.usage : {};
    state.id = typeof response.id === "string" ? response.id : state.id;
    state.model = typeof response.model === "string" ? response.model : state.model;
    ensureClaudeMessageStarted(state, outputs, response.usage);
    closeClaudeCurrentBlock(state, outputs);
    outputs.push(
      encodeSseData(
        {
          type: "message_delta",
          delta: {
            stop_reason: mapResponsesStopReason(response, state.hasToolCall),
            stop_sequence: null,
          },
          usage: {
            input_tokens: usage.input_tokens ?? 0,
            output_tokens: usage.output_tokens ?? 0,
          },
        },
        "message_delta"
      )
    );
    outputs.push(
      encodeSseData(
        {
          type: "message_stop",
        },
        "message_stop"
      )
    );
  }

  return outputs;
}

function getClaudeUsageDeltaFromOpenAI(usageValue: unknown): {
  input_tokens: number;
  output_tokens: number;
} {
  const usage = toClaudeUsageFromOpenAI(usageValue);
  return {
    input_tokens: usage.input_tokens,
    output_tokens: usage.output_tokens,
  };
}

function finalizeOpenAIClaudeStream(
  state: OpenAIStreamToClaudeState,
  outputs: string[]
): void {
  if (state.completed) {
    return;
  }

  ensureClaudeMessageStarted(state, outputs);
  closeClaudeCurrentBlock(state, outputs);
  outputs.push(
    encodeSseData(
      {
        type: "message_delta",
        delta: {
          stop_reason: state.pendingStopReason ?? mapOpenAIFinishReasonToClaude(null, state.hasToolCall),
          stop_sequence: null,
        },
        usage: state.finalUsage ?? { input_tokens: 0, output_tokens: 0 },
      },
      "message_delta"
    )
  );
  outputs.push(
    encodeSseData(
      {
        type: "message_stop",
      },
      "message_stop"
    )
  );
  state.completed = true;
}

function emitOpenAIToolCallDeltaToClaude(
  rawToolCall: Record<string, unknown>,
  state: OpenAIStreamToClaudeState,
  outputs: string[]
): void {
  const toolIndex = typeof rawToolCall.index === "number" ? rawToolCall.index : 0;
  const existing = state.toolCalls.get(toolIndex) ?? {
    id: null,
    name: null,
    started: false,
  };

  if (isNonEmptyString(rawToolCall.id)) {
    existing.id = rawToolCall.id;
  }

  const functionInfo = isRecord(rawToolCall.function) ? rawToolCall.function : {};
  if (isNonEmptyString(functionInfo.name)) {
    existing.name = functionInfo.name;
  }

  state.toolCalls.set(toolIndex, existing);
  ensureClaudeMessageStarted(state, outputs);

  if (state.currentBlockType !== "tool_use" || state.currentToolCallIndex !== toolIndex) {
    closeClaudeCurrentBlock(state, outputs);
    outputs.push(
      encodeSseData(
        {
          type: "content_block_start",
          index: state.blockIndex,
          content_block: {
            type: "tool_use",
            id: existing.id ?? `tool_${Date.now()}`,
            name: normalizeClaudeToolName(existing.name),
            input: {},
          },
        },
        "content_block_start"
      )
    );
    state.currentBlockType = "tool_use";
    state.currentToolCallIndex = toolIndex;
    existing.started = true;
    state.hasToolCall = true;
  }

  if (typeof functionInfo.arguments === "string" && functionInfo.arguments.length > 0) {
    state.hasReceivedArgumentsDelta = true;
    outputs.push(
      encodeSseData(
        {
          type: "content_block_delta",
          index: state.blockIndex,
          delta: {
            type: "input_json_delta",
            partial_json: functionInfo.arguments,
          },
        },
        "content_block_delta"
      )
    );
  }
}

function translateOpenAIEventToClaude(
  payload: Record<string, unknown>,
  state: OpenAIStreamToClaudeState
): string[] {
  const outputs: string[] = [];
  state.id = typeof payload.id === "string" ? payload.id : state.id;
  state.model = typeof payload.model === "string" ? payload.model : state.model;
  if (!state.created) {
    state.created = new Date().toISOString();
  }

  const choices = Array.isArray(payload.choices) ? payload.choices : [];
  let sawFinishReason = false;

  for (const rawChoice of choices) {
    if (!isRecord(rawChoice)) {
      continue;
    }

    const delta = isRecord(rawChoice.delta) ? rawChoice.delta : {};
    if (delta.role === "assistant") {
      ensureClaudeMessageStarted(state, outputs);
    }

    if (typeof delta.content === "string" && delta.content.length > 0) {
      ensureClaudeMessageStarted(state, outputs);
      if (state.currentBlockType !== "text") {
        closeClaudeCurrentBlock(state, outputs);
        openClaudeTextBlock(state, outputs);
      }
      outputs.push(
        encodeSseData(
          {
            type: "content_block_delta",
            index: state.blockIndex,
            delta: {
              type: "text_delta",
              text: delta.content,
            },
          },
          "content_block_delta"
        )
      );
    }

    if (Array.isArray(delta.tool_calls)) {
      for (const rawToolCall of delta.tool_calls) {
        if (isRecord(rawToolCall)) {
          emitOpenAIToolCallDeltaToClaude(rawToolCall, state, outputs);
        }
      }
    }

    if (rawChoice.finish_reason !== null && rawChoice.finish_reason !== undefined) {
      state.pendingStopReason = mapOpenAIFinishReasonToClaude(
        rawChoice.finish_reason,
        state.hasToolCall
      );
      sawFinishReason = true;
    }
  }

  if (isRecord(payload.usage)) {
    state.finalUsage = getClaudeUsageDeltaFromOpenAI(payload.usage);
    if (state.pendingStopReason) {
      finalizeOpenAIClaudeStream(state, outputs);
    }
    return outputs;
  }

  if (sawFinishReason) {
    return outputs;
  }

  return outputs;
}

function translateOpenAIDoneToClaude(state: OpenAIStreamToClaudeState): string[] {
  const outputs: string[] = [];
  if (!state.pendingStopReason && !state.started) {
    return outputs;
  }

  finalizeOpenAIClaudeStream(state, outputs);
  return outputs;
}

function finalizeClaudeOpenAIStream(
  state: ClaudeStreamToOpenAIState,
  outputs: string[]
): void {
  if (state.completed) {
    return;
  }

  outputs.push(
    encodeSseData({
      id: state.id ?? `chatcmpl-${Date.now()}`,
      object: "chat.completion.chunk",
      created: state.created ?? Math.floor(Date.now() / 1000),
      model: state.model ?? "",
      choices: [{ index: 0, delta: {}, finish_reason: state.finishReason ?? "stop" }],
      ...(state.usage ? { usage: state.usage } : {}),
    })
  );
  outputs.push("data: [DONE]\n\n");
  state.completed = true;
}

function translateClaudeEventToOpenAI(
  payload: Record<string, unknown>,
  state: ClaudeStreamToOpenAIState
): string[] {
  const outputs: string[] = [];
  const type = typeof payload.type === "string" ? payload.type : "";

  if (type === "message_start" && isRecord(payload.message)) {
    const message = payload.message;
    state.id = typeof message.id === "string" ? message.id : state.id;
    state.model = typeof message.model === "string" ? message.model : state.model;
    state.created = Math.floor(Date.now() / 1000);
    state.usage = toOpenAIUsageFromClaude(message.usage);
    return outputs;
  }

  if (type === "content_block_start" && isRecord(payload.content_block)) {
    const block = payload.content_block;
    if (block.type === "tool_use") {
      state.currentToolCall = {
        id: (typeof block.id === "string" && block.id) || `call_${Date.now()}`,
        name: normalizeClaudeToolName(block.name),
        arguments: "",
        index: state.nextToolCallIndex++,
        started: false,
      };
    }
    return outputs;
  }

  if (type === "content_block_delta" && isRecord(payload.delta)) {
    const delta = payload.delta;
    const baseChunk = {
      id: state.id ?? `chatcmpl-${Date.now()}`,
      object: "chat.completion.chunk",
      created: state.created ?? Math.floor(Date.now() / 1000),
      model: state.model ?? "",
    };

    if (delta.type === "text_delta" && typeof delta.text === "string") {
      if (!state.roleSent) {
        outputs.push(
          encodeSseData({
            ...baseChunk,
            choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
          })
        );
        state.roleSent = true;
      }

      outputs.push(
        encodeSseData({
          ...baseChunk,
          choices: [{ index: 0, delta: { content: delta.text }, finish_reason: null }],
        })
      );
      return outputs;
    }

    if (
      delta.type === "input_json_delta" &&
      typeof delta.partial_json === "string" &&
      state.currentToolCall
    ) {
      state.currentToolCall.arguments += delta.partial_json;
      const toolCallDelta: Record<string, unknown> = {
        index: state.currentToolCall.index,
        type: "function",
        function: {
          arguments: delta.partial_json,
        },
      };

      if (!state.currentToolCall.started) {
        toolCallDelta.id = state.currentToolCall.id;
        toolCallDelta.function = {
          name: state.currentToolCall.name,
          arguments: delta.partial_json,
        };
        state.currentToolCall.started = true;
      }

      outputs.push(
        encodeSseData({
          ...baseChunk,
          choices: [{ index: 0, delta: { tool_calls: [toolCallDelta] }, finish_reason: null }],
        })
      );
      return outputs;
    }
  }

  if (type === "message_delta") {
    state.finishReason =
      mapClaudeFinishReasonToOpenAI(
        isRecord(payload.delta) ? payload.delta.stop_reason : null,
        state.currentToolCall !== null
      ) ?? state.finishReason;
    state.usage = toOpenAIUsageFromClaude(payload.usage);
    return outputs;
  }

  if (type === "content_block_stop" && state.currentToolCall) {
    state.currentToolCall = null;
    return outputs;
  }

  if (type === "message_stop") {
    finalizeClaudeOpenAIStream(state, outputs);
  }

  return outputs;
}

function ensureResponsesCreated(
  state: ClaudeStreamToResponseState,
  outputs: string[]
): void {
  if (state.responseCreatedSent) {
    return;
  }

  const createdAt = state.createdAt ?? Math.floor(Date.now() / 1000);
  outputs.push(
    encodeSseData(
      {
        type: "response.created",
        response: {
          id: state.id ?? `resp_${Date.now()}`,
          created_at: createdAt,
          model: state.model ?? "",
          status: "in_progress",
        },
      },
      "response.created"
    )
  );
  state.createdAt = createdAt;
  state.responseCreatedSent = true;
}

function finalizeClaudeResponseMessageItem(state: ClaudeStreamToResponseState): void {
  if (!state.accumulatedText) {
    return;
  }

  state.outputItems.push({
    id: state.messageItemId ?? `msg_${Date.now()}`,
    type: "message",
    role: "assistant",
    status: "completed",
    content: [
      {
        type: "output_text",
        text: state.accumulatedText,
        annotations: [],
        logprobs: [],
      },
    ],
  });
  state.accumulatedText = "";
}

function buildResponsesEventEnvelope(
  state: ClaudeStreamToResponseState,
  payload: Record<string, unknown>
): Record<string, unknown> {
  return {
    ...payload,
    response_id: state.id ?? `resp_${Date.now()}`,
  };
}

function translateClaudeEventToResponses(
  payload: Record<string, unknown>,
  state: ClaudeStreamToResponseState
): string[] {
  const outputs: string[] = [];
  const type = typeof payload.type === "string" ? payload.type : "";

  if (type === "message_start" && isRecord(payload.message)) {
    const message = payload.message;
    state.id = typeof message.id === "string" ? message.id : state.id;
    state.model = typeof message.model === "string" ? message.model : state.model;
    state.createdAt = Math.floor(Date.now() / 1000);
    state.usage = toResponsesUsageFromClaude(message.usage);
    ensureResponsesCreated(state, outputs);
    return outputs;
  }

  if (type === "content_block_start" && isRecord(payload.content_block)) {
    ensureResponsesCreated(state, outputs);
    const block = payload.content_block;
    if (block.type === "text") {
      state.messageItemId = isNonEmptyString(state.id) ? `msg_${state.id}` : `msg_${Date.now()}`;
      state.messageOutputIndex = state.outputItems.length;
      state.textContentIndex = 0;
      state.currentBlockType = "text";
      if (!state.messageItemAdded) {
        outputs.push(
          encodeSseData(
            buildResponsesEventEnvelope(state, {
              type: "response.output_item.added",
              output_index: state.messageOutputIndex,
              item: {
                id: state.messageItemId,
                type: "message",
                role: "assistant",
                status: "in_progress",
                content: [],
              },
            }),
            "response.output_item.added"
          )
        );
        state.messageItemAdded = true;
      }

      if (!state.textPartAdded) {
        outputs.push(
          encodeSseData(
            buildResponsesEventEnvelope(state, {
              type: "response.content_part.added",
              item_id: state.messageItemId,
              output_index: state.messageOutputIndex,
              content_index: state.textContentIndex,
              part: {
                type: "text",
                text: "",
              },
            }),
            "response.content_part.added"
          )
        );
        state.textPartAdded = true;
      }
      return outputs;
    }

    if (block.type === "tool_use") {
      state.currentToolCall = {
        itemId:
          (typeof block.id === "string" && block.id ? `fc_${block.id}` : `fc_${Date.now()}`),
        callId:
          (typeof block.id === "string" && block.id) || `call_${Date.now()}`,
        name: normalizeClaudeToolName(block.name),
        arguments: "",
        outputIndex: state.outputItems.length,
      };
      state.currentBlockType = "tool_use";
      outputs.push(
        encodeSseData(
          buildResponsesEventEnvelope(state, {
            type: "response.output_item.added",
            output_index: state.currentToolCall.outputIndex,
            item: {
              id: state.currentToolCall.itemId,
              type: "function_call",
              call_id: state.currentToolCall.callId,
              name: state.currentToolCall.name,
              arguments: "",
              status: "in_progress",
            },
          }),
          "response.output_item.added"
        )
      );
      return outputs;
    }
  }

  if (type === "content_block_delta" && isRecord(payload.delta)) {
    ensureResponsesCreated(state, outputs);
    const delta = payload.delta;

    if (delta.type === "text_delta" && typeof delta.text === "string") {
      state.accumulatedText += delta.text;
      outputs.push(
        encodeSseData(
          buildResponsesEventEnvelope(state, {
            type: "response.output_text.delta",
            item_id: state.messageItemId ?? `msg_${Date.now()}`,
            output_index: state.messageOutputIndex ?? 0,
            content_index: state.textContentIndex ?? 0,
            delta: delta.text,
          }),
          "response.output_text.delta"
        )
      );
      return outputs;
    }

    if (
      delta.type === "input_json_delta" &&
      typeof delta.partial_json === "string" &&
      state.currentToolCall
    ) {
      state.currentToolCall.arguments += delta.partial_json;
      outputs.push(
        encodeSseData(
          buildResponsesEventEnvelope(state, {
            type: "response.function_call_arguments.delta",
            item_id: state.currentToolCall.itemId,
            call_id: state.currentToolCall.callId,
            output_index: state.currentToolCall.outputIndex,
            delta: delta.partial_json,
          }),
          "response.function_call_arguments.delta"
        )
      );
      return outputs;
    }
  }

  if (type === "content_block_stop") {
    if (state.currentBlockType === "text" && state.messageItemId && state.messageOutputIndex !== null) {
      outputs.push(
        encodeSseData(
          buildResponsesEventEnvelope(state, {
            type: "response.output_text.done",
            item_id: state.messageItemId,
            output_index: state.messageOutputIndex,
            content_index: state.textContentIndex ?? 0,
            text: state.accumulatedText,
          }),
          "response.output_text.done"
        )
      );
      outputs.push(
        encodeSseData(
          buildResponsesEventEnvelope(state, {
            type: "response.content_part.done",
            item_id: state.messageItemId,
            output_index: state.messageOutputIndex,
            content_index: state.textContentIndex ?? 0,
            part: {
              type: "text",
              text: state.accumulatedText,
            },
          }),
          "response.content_part.done"
        )
      );
      outputs.push(
        encodeSseData(
          buildResponsesEventEnvelope(state, {
            type: "response.output_item.done",
            output_index: state.messageOutputIndex,
            item: {
              id: state.messageItemId,
              type: "message",
              role: "assistant",
              status: "completed",
              content: [
                {
                  type: "output_text",
                  text: state.accumulatedText,
                  annotations: [],
                  logprobs: [],
                },
              ],
            },
          }),
          "response.output_item.done"
        )
      );
      finalizeClaudeResponseMessageItem(state);
      state.messageItemId = null;
      state.messageOutputIndex = null;
      state.messageItemAdded = false;
      state.textPartAdded = false;
      state.textContentIndex = null;
      state.currentBlockType = null;
      return outputs;
    }

    if (state.currentToolCall) {
      outputs.push(
        encodeSseData(
          buildResponsesEventEnvelope(state, {
            type: "response.function_call_arguments.done",
            item_id: state.currentToolCall.itemId,
            call_id: state.currentToolCall.callId,
            output_index: state.currentToolCall.outputIndex,
            name: state.currentToolCall.name,
            arguments: state.currentToolCall.arguments,
          }),
          "response.function_call_arguments.done"
        )
      );
      outputs.push(
        encodeSseData(
          buildResponsesEventEnvelope(state, {
            type: "response.output_item.done",
            output_index: state.currentToolCall.outputIndex,
            item: {
              id: state.currentToolCall.itemId,
              type: "function_call",
              call_id: state.currentToolCall.callId,
              name: state.currentToolCall.name,
              arguments: state.currentToolCall.arguments,
            },
          }),
          "response.output_item.done"
        )
      );
      state.outputItems.push({
        id: state.currentToolCall.itemId,
        type: "function_call",
        call_id: state.currentToolCall.callId,
        name: state.currentToolCall.name,
        arguments: state.currentToolCall.arguments,
      });
      state.currentToolCall = null;
      state.currentBlockType = null;
    }
    return outputs;
  }

  if (type === "message_delta") {
    state.stopReason =
      isRecord(payload.delta) && typeof payload.delta.stop_reason === "string"
        ? payload.delta.stop_reason
        : state.stopReason;
    state.usage = toResponsesUsageFromClaude(payload.usage);
    return outputs;
  }

  if (type === "message_stop") {
    ensureResponsesCreated(state, outputs);
    finalizeClaudeResponseMessageItem(state);

    const response: Record<string, unknown> = {
      id: state.id ?? `resp_${Date.now()}`,
      created_at: state.createdAt ?? Math.floor(Date.now() / 1000),
      model: state.model ?? "",
      status: "completed",
      output: state.outputItems,
      usage: state.usage,
    };

    outputs.push(
      encodeSseData(
        {
          type: "response.completed",
          response,
        },
        "response.completed"
      )
    );
    state.completed = true;
  }

  return outputs;
}

function ensureOpenAIResponsesCreated(
  state: OpenAIStreamToResponseState,
  outputs: string[]
): void {
  if (state.responseCreatedSent) {
    return;
  }

  const createdAt = state.createdAt ?? Math.floor(Date.now() / 1000);
  outputs.push(
    encodeSseData(
      {
        type: "response.created",
        response: {
          id: state.id ?? `resp_${Date.now()}`,
          created_at: createdAt,
          model: state.model ?? "",
          status: "in_progress",
        },
      },
      "response.created"
    )
  );
  state.createdAt = createdAt;
  state.responseCreatedSent = true;
}

function translateOpenAIEventToResponses(
  payload: Record<string, unknown>,
  state: OpenAIStreamToResponseState
): string[] {
  const outputs: string[] = [];
  state.id = typeof payload.id === "string" ? payload.id : state.id;
  state.model = typeof payload.model === "string" ? payload.model : state.model;
  if (!state.createdAt) {
    state.createdAt =
      typeof payload.created === "number" ? payload.created : Math.floor(Date.now() / 1000);
  }

  const choices = Array.isArray(payload.choices) ? payload.choices : [];
  for (const rawChoice of choices) {
    if (!isRecord(rawChoice)) {
      continue;
    }

    const delta = isRecord(rawChoice.delta) ? rawChoice.delta : {};
    if (delta.role === "assistant") {
      ensureOpenAIResponsesCreated(state, outputs);
    }

    if (typeof delta.content === "string" && delta.content.length > 0) {
      ensureOpenAIResponsesCreated(state, outputs);

      if (!state.currentTextItem) {
        const outputIndex = state.nextOutputIndex++;
        const itemId = `msg_${state.id ?? Date.now()}`;
        state.currentTextItem = {
          itemId,
          outputIndex,
          contentIndex: 0,
          text: "",
          itemAdded: false,
          partAdded: false,
        };
      }

      const textItem = state.currentTextItem;
      if (!textItem.itemAdded) {
        outputs.push(
          encodeSseData(
            {
              type: "response.output_item.added",
              response_id: state.id ?? `resp_${Date.now()}`,
              output_index: textItem.outputIndex,
              item: {
                id: textItem.itemId,
                type: "message",
                role: "assistant",
                status: "in_progress",
                content: [],
              },
            },
            "response.output_item.added"
          )
        );
        textItem.itemAdded = true;
      }

      if (!textItem.partAdded) {
        outputs.push(
          encodeSseData(
            {
              type: "response.content_part.added",
              response_id: state.id ?? `resp_${Date.now()}`,
              item_id: textItem.itemId,
              output_index: textItem.outputIndex,
              content_index: textItem.contentIndex,
              part: {
                type: "text",
                text: "",
              },
            },
            "response.content_part.added"
          )
        );
        textItem.partAdded = true;
      }

      textItem.text += delta.content;
      outputs.push(
        encodeSseData(
          {
            type: "response.output_text.delta",
            response_id: state.id ?? `resp_${Date.now()}`,
            item_id: textItem.itemId,
            output_index: textItem.outputIndex,
            content_index: textItem.contentIndex,
            delta: delta.content,
          },
          "response.output_text.delta"
        )
      );
    }

    if (Array.isArray(delta.tool_calls)) {
      ensureOpenAIResponsesCreated(state, outputs);

      for (const rawToolCall of delta.tool_calls) {
        if (!isRecord(rawToolCall)) {
          continue;
        }

        const functionInfo = isRecord(rawToolCall.function) ? rawToolCall.function : {};
        const toolIndex =
          typeof rawToolCall.index === "number" ? rawToolCall.index : state.nextOutputIndex++;

        if (!state.currentToolCall || state.currentToolCall.outputIndex !== toolIndex) {
          state.currentToolCall = {
            itemId:
              isNonEmptyString(rawToolCall.id) ? `fc_${rawToolCall.id}` : `fc_${Date.now()}`,
            callId:
              (typeof rawToolCall.id === "string" && rawToolCall.id) || `call_${Date.now()}`,
            name: isNonEmptyString(functionInfo.name) ? functionInfo.name : "tool",
            arguments: "",
            outputIndex: toolIndex,
            itemAdded: false,
          };
        }

        const toolCall = state.currentToolCall;
        if (!toolCall.itemAdded) {
          outputs.push(
            encodeSseData(
              {
                type: "response.output_item.added",
                response_id: state.id ?? `resp_${Date.now()}`,
                output_index: toolCall.outputIndex,
                item: {
                  id: toolCall.itemId,
                  type: "function_call",
                  call_id: toolCall.callId,
                  name: toolCall.name,
                  arguments: "",
                  status: "in_progress",
                },
              },
              "response.output_item.added"
            )
          );
          toolCall.itemAdded = true;
        }

        if (typeof functionInfo.arguments === "string" && functionInfo.arguments.length > 0) {
          toolCall.arguments += functionInfo.arguments;
          outputs.push(
            encodeSseData(
              {
                type: "response.function_call_arguments.delta",
                response_id: state.id ?? `resp_${Date.now()}`,
                item_id: toolCall.itemId,
                call_id: toolCall.callId,
                output_index: toolCall.outputIndex,
                delta: functionInfo.arguments,
              },
              "response.function_call_arguments.delta"
            )
          );
        }
      }
    }

    if (rawChoice.finish_reason !== null && rawChoice.finish_reason !== undefined) {
      state.finishReason =
        rawChoice.finish_reason === "tool_calls"
          ? "tool_calls"
          : rawChoice.finish_reason === "length"
            ? "length"
            : "stop";
    }
  }

  if (isRecord(payload.usage)) {
    state.usage = toResponsesUsageFromOpenAI(payload.usage);
  }

  if (state.finishReason && !state.completed) {
    if (state.currentTextItem) {
      const textItem = state.currentTextItem;
      outputs.push(
        encodeSseData(
          {
            type: "response.output_text.done",
            response_id: state.id ?? `resp_${Date.now()}`,
            item_id: textItem.itemId,
            output_index: textItem.outputIndex,
            content_index: textItem.contentIndex,
            text: textItem.text,
          },
          "response.output_text.done"
        )
      );
      outputs.push(
        encodeSseData(
          {
            type: "response.content_part.done",
            response_id: state.id ?? `resp_${Date.now()}`,
            item_id: textItem.itemId,
            output_index: textItem.outputIndex,
            content_index: textItem.contentIndex,
            part: {
              type: "text",
              text: textItem.text,
            },
          },
          "response.content_part.done"
        )
      );
      const messageItem = {
        id: textItem.itemId,
        type: "message",
        role: "assistant",
        status: "completed",
        content: [
          {
            type: "output_text",
            text: textItem.text,
            annotations: [],
            logprobs: [],
          },
        ],
      };
      outputs.push(
        encodeSseData(
          {
            type: "response.output_item.done",
            response_id: state.id ?? `resp_${Date.now()}`,
            output_index: textItem.outputIndex,
            item: messageItem,
          },
          "response.output_item.done"
        )
      );
      state.outputItems.push(messageItem);
      state.currentTextItem = null;
    }

    if (state.currentToolCall) {
      const toolCall = state.currentToolCall;
      outputs.push(
        encodeSseData(
          {
            type: "response.function_call_arguments.done",
            response_id: state.id ?? `resp_${Date.now()}`,
            item_id: toolCall.itemId,
            call_id: toolCall.callId,
            output_index: toolCall.outputIndex,
            name: toolCall.name,
            arguments: toolCall.arguments,
          },
          "response.function_call_arguments.done"
        )
      );
      const toolItem = {
        id: toolCall.itemId,
        type: "function_call",
        call_id: toolCall.callId,
        name: toolCall.name,
        arguments: toolCall.arguments,
      };
      outputs.push(
        encodeSseData(
          {
            type: "response.output_item.done",
            response_id: state.id ?? `resp_${Date.now()}`,
            output_index: toolCall.outputIndex,
            item: toolItem,
          },
          "response.output_item.done"
        )
      );
      state.outputItems.push(toolItem);
      state.currentToolCall = null;
    }

    outputs.push(
      encodeSseData(
        {
          type: "response.completed",
          response: {
            id: state.id ?? `resp_${Date.now()}`,
            created_at: state.createdAt ?? Math.floor(Date.now() / 1000),
            model: state.model ?? "",
            status: "completed",
            output: state.outputItems,
            usage: state.usage,
          },
        },
        "response.completed"
      )
    );
    state.completed = true;
  }

  return outputs;
}

function translateSseFrame(
  frame: string,
  sourceFormat: ClientFormat,
  targetFormat: ClientFormat,
  state:
    | ResponseStreamToOpenAIState
    | ResponseStreamToClaudeState
    | OpenAIStreamToClaudeState
    | ClaudeStreamToOpenAIState
    | ClaudeStreamToResponseState
    | OpenAIStreamToResponseState
): string[] {
  const events = parseSSEData(`${frame}\n\n`);
  const outputFrames: string[] = [];

  for (const event of events) {
    if (sourceFormat === "openai" && targetFormat === "claude" && event.data === "[DONE]") {
      outputFrames.push(...translateOpenAIDoneToClaude(state as OpenAIStreamToClaudeState));
      continue;
    }

    if (!isRecord(event.data)) {
      continue;
    }

    if (sourceFormat === "response" && targetFormat === "openai") {
      outputFrames.push(
        ...translateResponseEventToOpenAI(event.data, state as ResponseStreamToOpenAIState)
      );
    } else if (sourceFormat === "openai" && targetFormat === "response") {
      outputFrames.push(
        ...translateOpenAIEventToResponses(event.data, state as unknown as OpenAIStreamToResponseState)
      );
    } else if (sourceFormat === "response" && targetFormat === "claude") {
      outputFrames.push(
        ...translateResponseEventToClaude(event.data, state as ResponseStreamToClaudeState)
      );
    } else if (sourceFormat === "openai" && targetFormat === "claude") {
      outputFrames.push(
        ...translateOpenAIEventToClaude(event.data, state as OpenAIStreamToClaudeState)
      );
    } else if (sourceFormat === "claude" && targetFormat === "openai") {
      outputFrames.push(
        ...translateClaudeEventToOpenAI(event.data, state as unknown as ClaudeStreamToOpenAIState)
      );
    } else if (sourceFormat === "claude" && targetFormat === "response") {
      outputFrames.push(
        ...translateClaudeEventToResponses(event.data, state as ClaudeStreamToResponseState)
      );
    }
  }

  return outputFrames;
}

export function applyRequestTranslation(
  session: ProxySession,
  provider: Provider
): boolean {
  if (!isProviderTranslationEnabled(provider)) {
    return false;
  }

  const sourceFormat = session.originalFormat;
  const targetFormat = getProviderCanonicalFormat(provider);

  if (sourceFormat === targetFormat) {
    return false;
  }

  const input = cloneMessage(session.request.message as Record<string, unknown>);
  let translated: Record<string, unknown>;

  switch (targetFormat) {
    case "response":
      if (sourceFormat === "openai") {
        translated = buildResponsesRequestFromOpenAI(input);
      } else if (sourceFormat === "claude") {
        translated = buildResponsesRequestFromClaude(input, provider);
      } else {
        return false;
      }
      if (provider.providerType === "codex") {
        applyCodexResponsesCompatibility(translated);
      }
      applyCodexSessionHints(session, translated);
      break;
    case "openai":
      if (sourceFormat === "claude") {
        translated = buildOpenAIChatRequestFromClaude(input);
      } else if (sourceFormat === "response") {
        translated = buildOpenAIChatRequestFromResponses(input);
      } else {
        return false;
      }
      break;
    case "claude":
      if (sourceFormat === "response") {
        translated = buildClaudeRequestFromResponses(input);
      } else if (sourceFormat === "openai") {
        translated = buildClaudeRequestFromOpenAI(input);
      } else {
        return false;
      }
      break;
    default:
      return false;
  }

  session.request.message = translated;
  session.request.model =
    typeof translated.model === "string" ? translated.model : session.request.model;
  session.request.buffer = undefined;
  session.requestUrl.pathname = getCanonicalEndpointPath(targetFormat);
  session.request.note = `[Protocol Translation: ${sourceFormat} -> ${targetFormat}] ${session.request.note || ""}`.trim();
  return true;
}

export function translateNonStreamResponseBody(
  sourceFormat: ClientFormat,
  targetFormat: ClientFormat,
  responseText: string
): string {
  if (sourceFormat === targetFormat) {
    return responseText;
  }

  const parsed = JSON.parse(responseText) as ResponseObject;

  if (sourceFormat === "response" && targetFormat === "openai") {
    return JSON.stringify(mapResponsesToOpenAI(parsed));
  }

  if (sourceFormat === "response" && targetFormat === "claude") {
    return JSON.stringify(mapResponsesToClaude(parsed));
  }

  if (sourceFormat === "openai" && targetFormat === "response") {
    return JSON.stringify(mapOpenAIToResponses(parsed));
  }

  if (sourceFormat === "openai" && targetFormat === "claude") {
    return JSON.stringify(mapOpenAIToClaude(parsed));
  }

  if (sourceFormat === "claude" && targetFormat === "openai") {
    return JSON.stringify(mapClaudeToOpenAI(parsed));
  }

  if (sourceFormat === "claude" && targetFormat === "response") {
    return JSON.stringify(mapClaudeToResponses(parsed));
  }

  return responseText;
}

export function createTranslatedResponseStream(
  sourceFormat: ClientFormat,
  targetFormat: ClientFormat,
  response: Response
): ReadableStream<Uint8Array> {
  if (!response.body || sourceFormat === targetFormat) {
    return response.body ?? new ReadableStream();
  }

  const initialState =
    sourceFormat === "response" && targetFormat === "openai"
      ? ({ id: null, model: null, created: null, roleSent: false } satisfies ResponseStreamToOpenAIState)
        : sourceFormat === "response" && targetFormat === "claude"
          ? ({
              id: null,
              model: null,
              created: null,
            started: false,
            blockIndex: 0,
            currentBlockType: null,
            hasToolCall: false,
            hasReceivedArgumentsDelta: false,
          } satisfies ResponseStreamToClaudeState)
        : sourceFormat === "openai" && targetFormat === "claude"
          ? ({
              id: null,
              model: null,
              created: null,
              started: false,
              blockIndex: 0,
              currentBlockType: null,
              hasToolCall: false,
              hasReceivedArgumentsDelta: false,
              currentToolCallIndex: null,
              toolCalls: new Map(),
              pendingStopReason: null,
              finalUsage: null,
              completed: false,
            } satisfies OpenAIStreamToClaudeState)
          : sourceFormat === "openai" && targetFormat === "response"
            ? ({
                id: null,
                model: null,
                createdAt: null,
                responseCreatedSent: false,
                currentTextItem: null,
                currentToolCall: null,
                nextOutputIndex: 0,
                outputItems: [],
                usage: {
                  input_tokens: 0,
                  output_tokens: 0,
                  total_tokens: 0,
                },
                finishReason: null,
                completed: false,
              } satisfies OpenAIStreamToResponseState)
          : sourceFormat === "claude" && targetFormat === "openai"
            ? ({
                id: null,
                model: null,
                created: null,
                roleSent: false,
                currentToolCall: null,
                nextToolCallIndex: 0,
                usage: null,
                finishReason: null,
                completed: false,
              } satisfies ClaudeStreamToOpenAIState)
          : sourceFormat === "claude" && targetFormat === "response"
            ? ({
                id: null,
                model: null,
                createdAt: null,
                responseCreatedSent: false,
                messageItemId: null,
                messageOutputIndex: null,
                messageItemAdded: false,
                textPartAdded: false,
                textContentIndex: null,
                accumulatedText: "",
                currentBlockType: null,
                currentToolCall: null,
                outputItems: [],
                usage: {
                  input_tokens: 0,
                  output_tokens: 0,
                  total_tokens: 0,
                },
                stopReason: null,
                completed: false,
              } satisfies ClaudeStreamToResponseState)
          : null;

  if (!initialState) {
    return response.body;
  }

  let buffer = "";
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();

  const transform = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      buffer += decoder.decode(chunk, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";

      for (const frame of frames) {
        const trimmed = frame.trim();
        if (!trimmed) {
          continue;
        }
        const translated = translateSseFrame(trimmed, sourceFormat, targetFormat, initialState);
        for (const output of translated) {
          controller.enqueue(encoder.encode(output));
        }
      }
    },
    flush(controller) {
      const trimmed = buffer.trim();
      if (!trimmed) {
        return;
      }
      const translated = translateSseFrame(trimmed, sourceFormat, targetFormat, initialState);
      for (const output of translated) {
        controller.enqueue(encoder.encode(output));
      }
    },
  });

  return response.body.pipeThrough(transform);
}
