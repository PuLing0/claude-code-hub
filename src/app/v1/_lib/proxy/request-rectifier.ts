import type { Provider } from "@/types/provider";
import { getProviderCanonicalFormat } from "./provider-format-capabilities";
import type { ProxySession } from "./session";

type RectifyResult = {
  applied: boolean;
  removedFields: string[];
};

const OPENAI_CHAT_ALLOWED_KEYS = new Set([
  "model",
  "messages",
  "stream",
  "max_tokens",
  "temperature",
  "top_p",
  "stop",
  "tools",
  "tool_choice",
  "parallel_tool_calls",
  "stream_options",
]);

const CODEX_RESPONSES_ALLOWED_KEYS = new Set([
  "model",
  "input",
  "tools",
  "tool_choice",
  "parallel_tool_calls",
  "reasoning",
  "text",
  "stream",
  "prompt_cache_key",
  "previous_response_id",
  "include",
  "store",
]);

function pruneTopLevelKeys(
  message: Record<string, unknown>,
  allowedKeys: Set<string>
): RectifyResult & { message: Record<string, unknown> } {
  const next: Record<string, unknown> = {};
  const removedFields: string[] = [];

  for (const [key, value] of Object.entries(message)) {
    if (!allowedKeys.has(key)) {
      removedFields.push(key);
      continue;
    }

    next[key] = value;
  }

  return {
    message: next,
    applied: removedFields.length > 0,
    removedFields,
  };
}

export function rectifyTranslatedRequest(
  session: ProxySession,
  provider: Provider
): RectifyResult {
  const canonicalFormat = getProviderCanonicalFormat(provider);
  const originalFormat = session.originalFormat;

  if (canonicalFormat === originalFormat) {
    return { applied: false, removedFields: [] };
  }

  const message = session.request.message as Record<string, unknown>;

  if (
    provider.providerType === "openai-compatible" &&
    (originalFormat === "claude" || originalFormat === "response")
  ) {
    const rectified = pruneTopLevelKeys(message, OPENAI_CHAT_ALLOWED_KEYS);
    if (rectified.applied) {
      session.request.message = rectified.message;
    }
    return {
      applied: rectified.applied,
      removedFields: rectified.removedFields,
    };
  }

  if (provider.providerType === "codex") {
    const rectified = pruneTopLevelKeys(message, CODEX_RESPONSES_ALLOWED_KEYS);
    if (rectified.applied) {
      session.request.message = rectified.message;
    }
    return {
      applied: rectified.applied,
      removedFields: rectified.removedFields,
    };
  }

  return { applied: false, removedFields: [] };
}
