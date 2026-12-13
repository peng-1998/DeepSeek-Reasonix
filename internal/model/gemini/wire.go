package gemini

import (
	"encoding/json"

	"reasonix/internal/base/flexstr"
)

// The request and the streaming answer, as Google's generateContent API defines
// them (https://ai.google.dev/api/generate-content, read 2026-10-17). The
// streaming method sends the same response object once per SSE data line, and a
// part is the only place a turn carries text, a thought, an attachment or a
// function call.

type request struct {
	Contents          []content         `json:"contents"`
	SystemInstruction *instruction      `json:"systemInstruction,omitempty"`
	Tools             []toolGroup       `json:"tools,omitempty"`
	GenerationConfig  *generationConfig `json:"generationConfig,omitempty"`
}

// instruction is a system prompt: parts, with no role of its own.
type instruction struct {
	Parts []part `json:"parts"`
}

// content is one turn. role is "user" or "model"; Gemini's own tool results
// travel as a user turn carrying functionResponse parts.
type content struct {
	Role  string `json:"role,omitempty"`
	Parts []part `json:"parts"`
}

type part struct {
	Text string `json:"text,omitempty"`
	// Thought marks reasoning text. It is sent back with ThoughtSignature, which
	// the model issued and which must be returned unmodified.
	Thought          bool              `json:"thought,omitempty"`
	ThoughtSignature string            `json:"thoughtSignature,omitempty"`
	InlineData       *blob             `json:"inlineData,omitempty"`
	FileData         *fileData         `json:"fileData,omitempty"`
	FunctionCall     *functionCall     `json:"functionCall,omitempty"`
	FunctionResponse *functionResponse `json:"functionResponse,omitempty"`
}

type blob struct {
	MIMEType string `json:"mimeType,omitempty"`
	Data     string `json:"data,omitempty"`
}

type fileData struct {
	MIMEType string `json:"mimeType,omitempty"`
	FileURI  string `json:"fileUri,omitempty"`
}

type functionCall struct {
	Name string          `json:"name"`
	Args json.RawMessage `json:"args,omitempty"`
}

type functionResponse struct {
	Name     string         `json:"name"`
	Response map[string]any `json:"response"`
}

type toolGroup struct {
	FunctionDeclarations []functionDeclaration `json:"functionDeclarations"`
}

type functionDeclaration struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type generationConfig struct {
	MaxOutputTokens int             `json:"maxOutputTokens,omitempty"`
	Temperature     *float64        `json:"temperature,omitempty"`
	ThinkingConfig  *thinkingConfig `json:"thinkingConfig,omitempty"`
}

// thinkingConfig asks for the reasoning summaries a frontend shows and, when the
// entry declares an effort, how hard to think. Which of the two knobs carries
// that depends on the model family: 2.5 and earlier take a token budget, 3 and
// later a named level, and sending the other one is refused outright.
type thinkingConfig struct {
	IncludeThoughts bool   `json:"includeThoughts,omitempty"`
	ThinkingLevel   string `json:"thinkingLevel,omitempty"`
	ThinkingBudget  *int   `json:"thinkingBudget,omitempty"`
}

// streamChunk is one GenerateContentResponse: a slice of candidates, the usage
// once the answer is complete, or an error.
type streamChunk struct {
	Candidates     []candidate     `json:"candidates"`
	UsageMetadata  *wireUsage      `json:"usageMetadata"`
	PromptFeedback *promptFeedback `json:"promptFeedback"`
	Error          *wireErr        `json:"error"`
}

type candidate struct {
	Content      *responseContent `json:"content"`
	FinishReason string           `json:"finishReason"`
	Index        int              `json:"index"`
}

type responseContent struct {
	Role  string `json:"role"`
	Parts []part `json:"parts"`
}

type promptFeedback struct {
	BlockReason        string `json:"blockReason"`
	BlockReasonMessage string `json:"blockReasonMessage"`
}

type wireErr struct {
	Code    flexstr.String `json:"code"`
	Message string         `json:"message"`
	Status  string         `json:"status"`
}

type wireUsage struct {
	PromptTokenCount        int `json:"promptTokenCount"`
	CandidatesTokenCount    int `json:"candidatesTokenCount"`
	ThoughtsTokenCount      int `json:"thoughtsTokenCount"`
	CachedContentTokenCount int `json:"cachedContentTokenCount"`
	TotalTokenCount         int `json:"totalTokenCount"`
}
