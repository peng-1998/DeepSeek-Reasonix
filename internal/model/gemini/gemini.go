package gemini

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"sync/atomic"
	"time"

	"reasonix/internal/contract/provider"
)

const (
	defaultBaseURL = "https://generativelanguage.googleapis.com/v1beta"
)

func init() {
	provider.Register("gemini", New)
}

// New builds a Gemini provider from a resolved config.
func New(cfg provider.Config) (provider.Provider, error) {
	if cfg.Model == "" {
		return nil, fmt.Errorf("gemini: model is required for provider %q", cfg.Name)
	}
	name := cfg.Name
	if name == "" {
		name = "gemini"
	}
	root := strings.TrimRight(cfg.BaseURL, "/")
	if root == "" {
		root = defaultBaseURL
	}
	requestURL, _ := cfg.Extra["request_url"].(string)
	keyEnv, _ := cfg.Extra["api_key_env"].(string)
	keySource, _ := cfg.Extra["api_key_source"].(string)
	effort, _ := cfg.Extra["effort"].(string)
	vision, _ := cfg.Extra["vision"].(bool)
	headers, _ := cfg.Extra["headers"].(map[string]string)
	maxOutput, _ := cfg.Extra["max_output_tokens"].(int)
	videoProtocol, _ := cfg.Extra["video_protocol"].(string)
	httpClient, err := newHTTPClient(cfg)
	if err != nil {
		return nil, fmt.Errorf("gemini: network: %w", err)
	}
	return &client{
		name: name, apiKey: cfg.APIKeyResolver(), keyEnv: keyEnv, keySource: keySource,
		requestURL: streamURL(root, cfg.Model, requestURL), model: cfg.Model,
		effort: normalizeLevel(effort), vision: vision,
		headers: cleanHeaders(headers), maxOutput: maxOutput, http: httpClient,
		video:       newVideoWire(videoProtocol, root),
		idleTimeout: provider.IdleTimeoutFromExtra(cfg.Extra),
	}, nil
}

// streamURL is the generateContent streaming method for one model. Gemini names
// the method after the model, so the model is part of the path rather than the
// body, and alt=sse is what makes the answer a stream of JSON objects.
func streamURL(root, model, override string) string {
	if override = strings.TrimSpace(override); override != "" {
		return override
	}
	return strings.TrimRight(root, "/") + "/models/" + url.PathEscape(model) + ":streamGenerateContent?alt=sse"
}

type client struct {
	name        string
	apiKey      func() string
	keyEnv      string
	keySource   string
	requestURL  string
	model       string
	effort      string // thinkingLevel the entry declares; "" = the model's own default
	vision      bool
	video       *videoWire
	headers     map[string]string
	maxOutput   int
	http        *http.Client
	idleTimeout time.Duration
	authed      atomic.Bool
	// calls numbers the tool calls this process issues: the API names a call, so
	// the host needs a unique id of its own to pair the result with.
	calls atomic.Int64
}

func (c *client) Name() string { return c.name }

// SharedWindowInputPolicy says a signed thought replays into the window: it is
// part of the turn the model issued and must come back with its signature.
func (c *client) SharedWindowInputPolicy() provider.SharedWindowInputPolicy {
	return provider.SharedWindowInputPolicy{ReplaysOrdinaryReasoning: true}
}

// normalizeLevel keeps a thinking level the API lists and drops anything else, so
// an unknown spelling reaches no wire.
func normalizeLevel(level string) string {
	switch l := strings.ToLower(strings.TrimSpace(level)); l {
	case "minimal", "low", "medium", "high":
		return l
	}
	return ""
}

func cleanHeaders(in map[string]string) map[string]string {
	out := map[string]string{}
	for name, value := range in {
		switch strings.ToLower(strings.TrimSpace(name)) {
		case "", "content-type", "accept", "x-goog-api-key", "authorization":
			continue
		}
		out[strings.TrimSpace(name)] = strings.TrimSpace(value)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func (c *client) sendOpts() provider.SendOptions {
	return provider.SendOptions{
		Provider: c.name, KeyEnv: c.keyEnv, KeySource: c.keySource,
		KeyPresent: c.apiKey() != "", RetryAuth: c.authed.Load(), HeaderTimeout: c.idleTimeout,
	}
}

func (c *client) Stream(ctx context.Context, req provider.Request) (<-chan provider.Chunk, error) {
	requestCtx := provider.WithRequestAttemptCounter(ctx)
	var uploaded []string
	req.Messages, uploaded = c.resolveVideos(requestCtx, req.Messages)
	body, err := json.Marshal(c.buildRequest(req))
	if err != nil {
		c.deleteFiles(uploaded)
		return nil, fmt.Errorf("%s: marshal request: %w", c.name, err)
	}
	newReq := func(ctx context.Context) (*http.Request, error) {
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.requestURL, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		httpReq.Header.Set("Content-Type", "application/json")
		httpReq.Header.Set("Accept", "text/event-stream")
		httpReq.Header.Set("x-goog-api-key", c.apiKey())
		for name, value := range c.headers {
			httpReq.Header.Set(name, value)
		}
		provider.ApplyClientIdentity(httpReq)
		return httpReq, nil
	}
	resp, err := provider.SendWithRetry(requestCtx, c.http, c.sendOpts(), newReq)
	if err != nil {
		c.deleteFiles(uploaded)
		return nil, provider.AnnotateToolSchemaError(err, req.Tools)
	}
	c.authed.Store(true)
	out := make(chan provider.Chunk)
	go func() {
		defer c.deleteFiles(uploaded)
		c.readStream(requestCtx, resp, out)
	}()
	return out, nil
}

// buildRequest turns the transport-agnostic request into generateContent: system
// messages lift to systemInstruction, and every other turn becomes one content —
// user turns with their attachments, model turns with their thoughts and calls,
// and tool results grouped into the user turn that answers them.
func (c *client) buildRequest(req provider.Request) request {
	msgs := provider.SanitizeToolPairing(provider.WithoutVideosAll(req.Messages, provider.VideoNotSentNote))
	var system []string
	for _, m := range msgs {
		if m.Role == provider.RoleSystem && m.Content != "" {
			system = append(system, m.Content)
		}
	}
	r := request{Contents: c.contents(msgs)}
	if len(system) > 0 {
		r.SystemInstruction = &instruction{Parts: []part{{Text: strings.Join(system, "\n\n")}}}
	}
	for _, t := range req.Tools {
		if len(r.Tools) == 0 {
			r.Tools = []toolGroup{{}}
		}
		r.Tools[0].FunctionDeclarations = append(r.Tools[0].FunctionDeclarations,
			c.functionDeclaration(t.Name, t.Description, t.Parameters))
	}
	level := c.effort
	if o := normalizeLevel(req.EffortOverride); o != "" {
		level = o
	}
	maxOut := req.MaxTokens
	if maxOut <= 0 {
		maxOut = c.maxOutput
	}
	if maxOut <= 0 {
		maxOut = provider.AutoOutputBudget(level != "" && level != "minimal", level)
	}
	config := &generationConfig{MaxOutputTokens: maxOut, Temperature: req.Temperature}
	if level != "" {
		config.ThinkingConfig = c.thinking(level)
	}
	r.GenerationConfig = config
	return r
}

// thinking names the effort the way this model's family accepts it. A 2.5-era
// model reads a token budget and rejects a level; a 3-era model reads a level and
// rejects a budget, so the two cannot be sent together or guessed at.
func (c *client) thinking(level string) *thinkingConfig {
	config := &thinkingConfig{IncludeThoughts: true}
	if thinkingBudgetModel(c.model) {
		budget := thinkingBudgets[level]
		config.ThinkingBudget = &budget
		return config
	}
	config.ThinkingLevel = level
	return config
}

// thinkingBudgetModel reports the families that budget their thinking. Everything
// newer takes a level, which is also the safer default for a name this build has
// never seen: a level it does not support is an error the user can read, while a
// budget on a level-only model fails the same way.
func thinkingBudgetModel(model string) bool {
	model = strings.ToLower(model)
	return !strings.Contains(model, "gemini-3") && !strings.Contains(model, "gemini-4")
}

// thinkingBudgets maps an effort to the token budget a 2.5-era model documents:
// minimal turns thinking off where the model allows it, and the rest step up.
var thinkingBudgets = map[string]int{
	"minimal": 0,
	"low":     1024,
	"medium":  8192,
	"high":    24576,
}

// contents turns messages into turns. Consecutive tool results share one user
// turn: a functionResponse answers a call of the model turn before it, and
// Gemini reads the pair together.
func (c *client) contents(msgs []provider.Message) []content {
	var out []content
	var results []part
	flush := func() {
		if len(results) > 0 {
			out = append(out, content{Role: "user", Parts: results})
			results = nil
		}
	}
	for _, m := range msgs {
		switch m.Role {
		case provider.RoleUser:
			flush()
			if parts := c.userParts(m); len(parts) > 0 {
				out = append(out, content{Role: "user", Parts: parts})
			}
		case provider.RoleAssistant:
			flush()
			if parts := c.assistantParts(m); len(parts) > 0 {
				out = append(out, content{Role: "model", Parts: parts})
			}
		case provider.RoleTool:
			results = append(results, c.toolPart(m))
		}
	}
	flush()
	return out
}

func (c *client) userParts(m provider.Message) []part {
	var parts []part
	if m.Content != "" {
		parts = append(parts, part{Text: m.Content})
	}
	for _, v := range m.VideoParts {
		if c.video != nil && c.video.protocol == provider.VideoProtocolGeminiInline && v.MIME != "" {
			parts = append(parts, part{InlineData: &blob{MIMEType: v.MIME, Data: v.URL}})
			continue
		}
		parts = append(parts, part{FileData: &fileData{MIMEType: v.MIME, FileURI: v.URL}})
	}
	if c.vision {
		for _, url := range m.Images {
			if mt, data, ok := provider.ParseImageDataURL(url); ok {
				parts = append(parts, part{InlineData: &blob{MIMEType: mt, Data: data}})
			}
		}
	}
	return parts
}

// assistantParts replays a model turn as the parts it was made of. A signed
// thought is returned on the part that issued it; when the reasoning text was not
// kept, the signature rides the first call, which is the part the API attached it
// to in a function-calling turn.
func (c *client) assistantParts(m provider.Message) []part {
	var parts []part
	sig := strings.TrimSpace(m.ReasoningSignature)
	if thought := strings.TrimSpace(m.ReasoningContent); thought != "" && sig != "" {
		parts = append(parts, part{Text: thought, Thought: true, ThoughtSignature: sig})
		sig = ""
	}
	if m.Content != "" {
		answer := part{Text: m.Content}
		if len(m.ToolCalls) == 0 && sig != "" {
			answer.ThoughtSignature, sig = sig, ""
		}
		parts = append(parts, answer)
	}
	for i, tc := range m.ToolCalls {
		call := part{FunctionCall: &functionCall{Name: tc.Name, Args: argumentsObject(tc.Arguments)}}
		if i == 0 && sig != "" {
			call.ThoughtSignature, sig = sig, ""
		}
		parts = append(parts, call)
	}
	return parts
}

// toolPart is one function response. Gemini matches it to the call by name, so
// the name is the whole identity; an error is a key of the response object, not a
// separate shape.
func (c *client) toolPart(m provider.Message) part {
	text := m.Content
	if text == "" {
		text = "(no output)"
	}
	response := map[string]any{"result": text}
	if m.ToolFailure != nil {
		response = map[string]any{"error": text}
	}
	return part{FunctionResponse: &functionResponse{Name: m.Name, Response: response}}
}

// argumentsObject is the arguments a functionCall part needs: a JSON object.
func argumentsObject(args string) json.RawMessage {
	args = strings.TrimSpace(args)
	var obj map[string]json.RawMessage
	if args == "" || json.Unmarshal([]byte(args), &obj) != nil || obj == nil {
		return json.RawMessage("{}")
	}
	return json.RawMessage(args)
}
