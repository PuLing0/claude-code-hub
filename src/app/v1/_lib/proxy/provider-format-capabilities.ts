import type { Provider } from "@/types/provider";
import type { ClientFormat } from "./format-mapper";

export type ProviderProtocolRoutingMode = "native_passthrough" | "translated";

export function getProviderCanonicalFormat(provider: Provider): ClientFormat {
  switch (provider.providerType) {
    case "codex":
      return "response";
    case "openai-compatible":
      return "openai";
    case "claude":
    case "claude-auth":
      return "claude";
    case "gemini":
      return "gemini";
    case "gemini-cli":
      return "gemini-cli";
    default:
      return "claude";
  }
}

export function getProviderAcceptedClientFormats(provider: Provider): ClientFormat[] {
  switch (provider.providerType) {
    case "codex":
      return ["response", "openai", "claude"];
    case "openai-compatible":
      return ["openai", "claude", "response"];
    case "claude":
    case "claude-auth":
      return ["claude", "response", "openai"];
    default:
      return [getProviderCanonicalFormat(provider)];
  }
}

export function providerAcceptsClientFormat(provider: Provider, format: ClientFormat): boolean {
  return getProviderAcceptedClientFormats(provider).includes(format);
}

export function isNativeProviderFormatMatch(format: ClientFormat, provider: Provider): boolean {
  return getProviderCanonicalFormat(provider) === format;
}

export function isProviderTranslationEnabled(provider: Provider): boolean {
  return (
    provider.providerType === "codex" ||
    provider.providerType === "openai-compatible" ||
    provider.providerType === "claude" ||
    provider.providerType === "claude-auth"
  );
}

export function providerRequiresTranslation(provider: Provider, format: ClientFormat): boolean {
  return isProviderTranslationEnabled(provider) && !isNativeProviderFormatMatch(format, provider);
}

export function resolveProviderProtocolRoutingMode(
  format: ClientFormat,
  provider: Provider
): ProviderProtocolRoutingMode {
  return isNativeProviderFormatMatch(format, provider) ? "native_passthrough" : "translated";
}

export function getCanonicalEndpointPath(format: ClientFormat): string {
  switch (format) {
    case "response":
      return "/v1/responses";
    case "openai":
      return "/v1/chat/completions";
    case "claude":
      return "/v1/messages";
    case "gemini":
      return "/v1beta/models";
    case "gemini-cli":
      return "/v1internal/models";
    default:
      return "/v1/messages";
  }
}
