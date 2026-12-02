import { loadSdk, parseArgs, parseDataUrl } from '../load';
import {
  CACHE_BOUNDARY,
  ChatMessage,
  ChatParams,
  ChatResponse,
  ContentPart,
  LLMProvider,
  ProviderOptions,
  ToolCall,
  ToolDefinition,
} from '../types';

export function toGeminiTools(tools: ToolDefinition[]) {
  return {
    functionDeclarations: tools.map((t) => ({
      name: t.function.name,
      description: t.function.description,
      parameters: t.function.parameters,
    })),
  };
}

function toGeminiParts(content: string | ContentPart[] | null): any[] {
  if (!Array.isArray(content)) return [{ text: content || '' }];
  return content.map((p) => {
    if (p.type === 'image_url') {
      const img = parseDataUrl(p.image_url?.url);
      return img ? { inlineData: { mimeType: img.mimeType, data: img.data } } : { text: '' };
    }
    return { text: p.text || '' };
  });
}

/**
 * OpenAI-style messages -> Gemini chat: system instruction, history, and the
 * final user turn (which Gemini sends separately via sendMessage).
 */
export function toGeminiChat(messages: ChatMessage[]) {
  let systemInstruction = '';
  const history: any[] = [];
  let lastUserParts: any[] = [{ text: '' }];

  messages.forEach((msg, i) => {
    switch (msg.role) {
      case 'system':
        systemInstruction += (systemInstruction ? '\n\n' : '') +
          (typeof msg.content === 'string' ? msg.content.replace(CACHE_BOUNDARY, '\n\n') : '');
        break;
      case 'user': {
        const parts = toGeminiParts(msg.content);
        if (i === messages.length - 1) lastUserParts = parts;
        else history.push({ role: 'user', parts });
        break;
      }
      case 'assistant':
        if (msg.tool_calls?.length) {
          const parts: any[] = [];
          if (typeof msg.content === 'string' && msg.content) parts.push({ text: msg.content });
          for (const tc of msg.tool_calls) {
            parts.push({ functionCall: { name: tc.function.name, args: parseArgs(tc.function.arguments) } });
          }
          history.push({ role: 'model', parts });
        } else {
          history.push({ role: 'model', parts: [{ text: typeof msg.content === 'string' ? msg.content : '' }] });
        }
        break;
      case 'tool':
        history.push({
          role: 'function',
          parts: [{ functionResponse: { name: msg.name || 'unknown', response: { result: msg.content || '' } } }],
        });
        break;
    }
  });

  return { systemInstruction, history, lastUserParts };
}

export class GeminiProvider implements LLMProvider {
  readonly name = 'gemini' as const;
  private client: any = null;

  constructor(private readonly opts: ProviderOptions) {
    if (!opts.apiKey) throw new Error('GeminiProvider: apiKey is required');
  }

  private async getClient() {
    if (!this.client) {
      const { GoogleGenerativeAI } = await loadSdk('@google/generative-ai');
      this.client = new GoogleGenerativeAI(this.opts.apiKey);
    }
    return this.client;
  }

  async chat(params: ChatParams): Promise<ChatResponse> {
    const genAI = await this.getClient();
    const modelName = params.model || this.opts.defaultModel || 'gemini-2.5-flash';
    const { systemInstruction, history, lastUserParts } = toGeminiChat(params.messages);

    const config: any = {
      model: modelName,
      generationConfig: {
        maxOutputTokens: params.maxTokens || this.opts.defaultMaxTokens || 1024,
        temperature: params.temperature ?? 0.7,
      },
    };
    if (systemInstruction) config.systemInstruction = systemInstruction;
    if (params.tools?.length) config.tools = [toGeminiTools(params.tools)];

    const chat = genAI.getGenerativeModel(config).startChat({ history });
    const result = await chat.sendMessage(lastUserParts);
    const response = result.response;

    let content: string | null = null;
    let toolCalls: ToolCall[] | null = null;
    for (const part of response.candidates?.[0]?.content?.parts || []) {
      if (part.text) content = (content || '') + part.text;
      if (part.functionCall) {
        (toolCalls ||= []).push({
          // Gemini does not give calls an id; make one so results can be matched.
          id: `call_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`,
          type: 'function',
          function: { name: part.functionCall.name, arguments: JSON.stringify(part.functionCall.args || {}) },
        });
      }
    }

    return {
      content,
      toolCalls,
      usage: {
        promptTokens: response.usageMetadata?.promptTokenCount || 0,
        completionTokens: response.usageMetadata?.candidatesTokenCount || 0,
        totalTokens: response.usageMetadata?.totalTokenCount || 0,
      },
      model: modelName,
      finishReason: toolCalls ? 'tool_calls' : 'stop',
    };
  }
}
