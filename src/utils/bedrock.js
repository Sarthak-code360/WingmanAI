const BEDROCK_BASE_URL = 'https://bedrock-mantle.ap-south-1.api.aws/v1';
const MAX_TOKENS = 8192;

async function* readSseTextDeltas(response) {
    const decoder = new TextDecoder();
    let pendingText = '';

    for await (const chunk of response.body) {
        pendingText += decoder.decode(chunk, { stream: true });
        const lines = pendingText.split('\n');
        pendingText = lines.pop() || '';

        for (const line of lines) {
            if (!line.startsWith('data: ')) continue;

            const data = line.slice(6).trim();
            if (!data || data === '[DONE]') continue;

            const event = JSON.parse(data);
            const token = event.choices?.[0]?.delta?.content || '';
            if (token) yield token;
        }
    }
}

// Streams text deltas from the OpenAI-compatible Bedrock chat completions endpoint.
// Works across providers hosted behind it (DeepSeek, Meta, Z.AI/GLM, OpenAI gpt-oss, etc.)
async function* streamBedrockChat({ apiKey, modelId, systemPrompt, messages }) {
    const response = await fetch(`${BEDROCK_BASE_URL}/chat/completions`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify({
            model: modelId,
            messages: systemPrompt ? [{ role: 'system', content: systemPrompt }, ...messages] : messages,
            stream: true,
            max_tokens: MAX_TOKENS,
            temperature: 0.7,
        }),
    });

    if (!response.ok || !response.body) {
        const errorText = await response.text();
        throw new Error(`Bedrock returned HTTP ${response.status}: ${errorText}`);
    }

    yield* readSseTextDeltas(response);
}

module.exports = { streamBedrockChat };
