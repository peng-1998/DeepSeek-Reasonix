package gemini

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"reasonix/internal/contract/provider"
)

// sseBody writes the stream the streaming method sends: one JSON object per data
// line, no event names, ended the way any SSE stream is.
func sseBody(events ...string) string {
	var b strings.Builder
	for _, e := range events {
		b.WriteString("data: " + e + "\n\n")
	}
	b.WriteString("data: [DONE]\n\n")
	return b.String()
}

func newTestClient(t *testing.T, srv *httptest.Server, extra map[string]any) provider.Provider {
	t.Helper()
	if extra == nil {
		extra = map[string]any{}
	}
	p, err := New(provider.Config{Name: "g", BaseURL: srv.URL + "/v1beta", Model: "gemini-3.8-flash", APIKey: "k-test", Extra: extra})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func collect(t *testing.T, p provider.Provider, req provider.Request) []provider.Chunk {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ch, err := p.Stream(ctx, req)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	var out []provider.Chunk
	for c := range ch {
		out = append(out, c)
	}
	return out
}

type seenRequest struct {
	body   []byte
	header http.Header
	uri    string
}

func serve(t *testing.T, body string, seen *seenRequest) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if seen != nil {
			seen.body, _ = io.ReadAll(r.Body)
			seen.header = r.Header.Clone()
			seen.uri = r.URL.RequestURI()
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

// decodeBody is the request the adapter actually sent, as the wire sees it.
func decodeBody(t *testing.T, seen *seenRequest) request {
	t.Helper()
	var got request
	if err := json.Unmarshal(seen.body, &got); err != nil {
		t.Fatalf("request is not a generateContent request: %v\n%s", err, seen.body)
	}
	return got
}

// https://ai.google.dev/api/generate-content#method:-models.streamgeneratecontent (read 2026-10-17)
func TestTextStreamsLiveAndUsageComesFromTheLastResponse(t *testing.T) {
	body := sseBody(
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]},"index":0}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"lo"}]},"index":0}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"!"}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":62,"candidatesTokenCount":171,"thoughtsTokenCount":297,"cachedContentTokenCount":20,"totalTokenCount":530}}`,
	)
	var seen seenRequest
	got := collect(t, newTestClient(t, serve(t, body, &seen), nil), provider.Request{
		Messages: []provider.Message{{Role: provider.RoleSystem, Content: "sys"}, {Role: provider.RoleUser, Content: "hi"}},
	})

	var text strings.Builder
	var usage *provider.Usage
	done := false
	for _, c := range got {
		switch c.Type {
		case provider.ChunkText:
			text.WriteString(c.Text)
		case provider.ChunkUsage:
			usage = c.Usage
		case provider.ChunkDone:
			done = true
		case provider.ChunkError:
			t.Fatalf("error: %v", c.Err)
		}
	}
	if text.String() != "Hello!" || !done {
		t.Fatalf("text=%q done=%v", text.String(), done)
	}
	if usage == nil || usage.PromptTokens != 62 || usage.CompletionTokens != 171+297 || usage.ReasoningTokens != 297 ||
		usage.CacheHitTokens != 20 || usage.CacheMissTokens != 42 || usage.TotalTokens != 530 || usage.FinishReason != "stop" {
		t.Fatalf("usage = %+v", usage)
	}
	// The method is named after the model and alt=sse is what makes it a stream.
	if seen.uri != "/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse" {
		t.Fatalf("uri = %q", seen.uri)
	}
	if got := seen.header.Get("x-goog-api-key"); got != "k-test" {
		t.Fatalf("x-goog-api-key = %q", got)
	}
	req := decodeBody(t, &seen)
	if req.SystemInstruction == nil || len(req.SystemInstruction.Parts) != 1 || req.SystemInstruction.Parts[0].Text != "sys" {
		t.Fatalf("systemInstruction = %+v", req.SystemInstruction)
	}
	if len(req.Contents) != 1 || req.Contents[0].Role != "user" || req.Contents[0].Parts[0].Text != "hi" {
		t.Fatalf("contents = %+v", req.Contents)
	}
}

func TestAPartMarkedThoughtIsReasoningAndACallCompletesWholly(t *testing.T) {
	body := sseBody(
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"weighing it","thought":true,"thoughtSignature":"sig-1"}]},"index":0}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"read_file","args":{"path":"a.go"}}}]},"index":0}]}`,
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"done"}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}}`,
	)
	got := collect(t, newTestClient(t, serve(t, body, nil), nil), provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})

	var reasoning strings.Builder
	var signature string
	var call *provider.ToolCall
	var usage *provider.Usage
	for _, c := range got {
		switch c.Type {
		case provider.ChunkReasoning:
			reasoning.WriteString(c.Text)
			if c.Signature != "" {
				signature = c.Signature
			}
		case provider.ChunkToolCall:
			call = c.ToolCall
		case provider.ChunkUsage:
			usage = c.Usage
		case provider.ChunkError:
			t.Fatalf("error: %v", c.Err)
		}
	}
	if reasoning.String() != "weighing it" || signature != "sig-1" {
		t.Fatalf("reasoning=%q signature=%q", reasoning.String(), signature)
	}
	if call == nil || call.Name != "read_file" || call.Arguments != `{"path":"a.go"}` || call.ID == "" {
		t.Fatalf("call = %+v", call)
	}
	if usage == nil || usage.FinishReason != "tool_calls" {
		t.Fatalf("usage = %+v", usage)
	}
}

func TestACallWithoutArgumentsBecomesAnEmptyObject(t *testing.T) {
	body := sseBody(`{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"list"}}]},"finishReason":"STOP","index":0}]}`)
	got := collect(t, newTestClient(t, serve(t, body, nil), nil), provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	for _, c := range got {
		if c.Type == provider.ChunkToolCall && c.ToolCall.Arguments != "{}" {
			t.Fatalf("arguments = %q", c.ToolCall.Arguments)
		}
	}
}

func TestAStoredTurnIsReplayedAsPartsWithItsSignature(t *testing.T) {
	var seen seenRequest
	p := newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &seen), nil)
	collect(t, p, provider.Request{Messages: []provider.Message{
		{Role: provider.RoleSystem, Content: "sys"},
		{Role: provider.RoleUser, Content: "hi"},
		{Role: provider.RoleAssistant, Content: "answer", ReasoningContent: "why", ReasoningSignature: "sig-1",
			ToolCalls: []provider.ToolCall{{ID: "call_9", Name: "read_file", Arguments: `{"path":"a.go"}`}}},
		{Role: provider.RoleTool, ToolCallID: "call_9", Name: "read_file", Content: "ok"},
	}})

	req := decodeBody(t, &seen)
	if len(req.Contents) != 3 {
		t.Fatalf("contents = %d, want user, model, tool result", len(req.Contents))
	}
	model := req.Contents[1]
	if model.Role != "model" || len(model.Parts) != 3 {
		t.Fatalf("model turn = %+v", model)
	}
	if thought := model.Parts[0]; !thought.Thought || thought.Text != "why" || thought.ThoughtSignature != "sig-1" {
		t.Fatalf("thought part = %+v", thought)
	}
	if model.Parts[1].Text != "answer" {
		t.Fatalf("answer part = %+v", model.Parts[1])
	}
	if call := model.Parts[2].FunctionCall; call == nil || call.Name != "read_file" {
		t.Fatalf("call part = %+v", model.Parts[2])
	}
	result := req.Contents[2]
	if result.Role != "user" || len(result.Parts) != 1 || result.Parts[0].FunctionResponse == nil {
		t.Fatalf("result turn = %+v", result)
	}
	if got := result.Parts[0].FunctionResponse; got.Name != "read_file" || got.Response["result"] != "ok" {
		t.Fatalf("functionResponse = %+v", got)
	}
}

func TestParallelToolResultsShareOneUserTurn(t *testing.T) {
	var seen seenRequest
	p := newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &seen), nil)
	collect(t, p, provider.Request{Messages: []provider.Message{
		{Role: provider.RoleUser, Content: "hi"},
		{Role: provider.RoleAssistant, ToolCalls: []provider.ToolCall{{ID: "c1", Name: "a"}, {ID: "c2", Name: "b"}}},
		{Role: provider.RoleTool, ToolCallID: "c1", Name: "a", Content: "one"},
		{Role: provider.RoleTool, ToolCallID: "c2", Name: "b", Content: "two"},
	}})
	req := decodeBody(t, &seen)
	last := req.Contents[len(req.Contents)-1]
	if last.Role != "user" || len(last.Parts) != 2 {
		t.Fatalf("tool results = %+v, want one user turn with both responses", last)
	}
}

func TestATurnFromAnotherProviderBecomesPlainParts(t *testing.T) {
	var seen seenRequest
	p := newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &seen), nil)
	collect(t, p, provider.Request{Messages: []provider.Message{
		{Role: provider.RoleUser, Content: "hi"},
		{Role: provider.RoleAssistant, Content: "plain answer"},
	}})
	req := decodeBody(t, &seen)
	if len(req.Contents) != 2 || req.Contents[1].Parts[0].Text != "plain answer" || req.Contents[1].Parts[0].FunctionCall != nil {
		t.Fatalf("contents = %+v", req.Contents)
	}
}

// Temperature is part of generationConfig on this wire, so a caller's choice
// reaches the model instead of being dropped.
func TestTemperatureAndTheThinkingLevelRideInGenerationConfig(t *testing.T) {
	var seen seenRequest
	p := newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &seen), map[string]any{"effort": "high"})
	temp := 0.3
	collect(t, p, provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}, Temperature: &temp, MaxTokens: 4096})
	cfg := decodeBody(t, &seen).GenerationConfig
	if cfg == nil || cfg.MaxOutputTokens != 4096 || cfg.Temperature == nil || *cfg.Temperature != 0.3 {
		t.Fatalf("generationConfig = %+v", cfg)
	}
	if cfg.ThinkingConfig == nil || !cfg.ThinkingConfig.IncludeThoughts || cfg.ThinkingConfig.ThinkingLevel != "high" {
		t.Fatalf("thinkingConfig = %+v", cfg.ThinkingConfig)
	}

	// A request that asks for a level overrides the entry's default.
	collect(t, p, provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}, EffortOverride: "minimal"})
	if got := decodeBody(t, &seen).GenerationConfig.ThinkingConfig; got == nil || got.ThinkingLevel != "minimal" {
		t.Fatalf("override thinkingConfig = %+v", got)
	}
}

func TestNoEffortLeavesTheModelsOwnThinkingDefault(t *testing.T) {
	var seen seenRequest
	p := newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &seen), nil)
	collect(t, p, provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	if cfg := decodeBody(t, &seen).GenerationConfig; cfg.ThinkingConfig != nil {
		t.Fatalf("thinkingConfig = %+v, want the model's own default", cfg.ThinkingConfig)
	}
}

func TestImagesRideAsInlineDataOnlyForAModelThatReadsThem(t *testing.T) {
	const dataURL = "data:image/png;base64,AAEC"
	msgs := []provider.Message{{Role: provider.RoleUser, Content: "what is this?", Images: []string{dataURL}}}

	var without seenRequest
	collect(t, newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &without), nil),
		provider.Request{Messages: msgs})
	for _, c := range decodeBody(t, &without).Contents {
		for _, p := range c.Parts {
			if p.InlineData != nil {
				t.Fatalf("an image was sent to a model declared without vision: %+v", p)
			}
		}
	}

	var with seenRequest
	collect(t, newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &with), map[string]any{"vision": true}),
		provider.Request{Messages: msgs})
	var found *blob
	for _, c := range decodeBody(t, &with).Contents {
		for _, p := range c.Parts {
			if p.InlineData != nil {
				found = p.InlineData
			}
		}
	}
	if found == nil || found.MIMEType != "image/png" || found.Data != "AAEC" {
		t.Fatalf("inlineData = %+v", found)
	}
}

func TestAFailedToolResultSaysSoInItsResponse(t *testing.T) {
	var seen seenRequest
	p := newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &seen), nil)
	collect(t, p, provider.Request{Messages: []provider.Message{
		{Role: provider.RoleUser, Content: "hi"},
		{Role: provider.RoleAssistant, ToolCalls: []provider.ToolCall{{ID: "c1", Name: "bash", Arguments: `{"command":"x"}`}}},
		{Role: provider.RoleTool, ToolCallID: "c1", Name: "bash", Content: "boom", ToolFailure: &provider.ToolFailure{Blocked: true}},
	}})
	req := decodeBody(t, &seen)
	resp := req.Contents[len(req.Contents)-1].Parts[0].FunctionResponse
	if resp == nil || resp.Response["error"] != "boom" {
		t.Fatalf("functionResponse = %+v", resp)
	}
	if _, ok := resp.Response["result"]; ok {
		t.Fatalf("a failed result also claims an answer: %+v", resp.Response)
	}
}

func TestAnErrorInTheStreamBeforeAnyOutputCanBeTriedAgain(t *testing.T) {
	body := sseBody(`{"error":{"code":504,"message":"upstream timed out","status":"DEADLINE_EXCEEDED"}}`)
	got := collect(t, newTestClient(t, serve(t, body, nil), nil), provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	last := got[len(got)-1]
	if last.Type != provider.ChunkError || !provider.IsStreamInterrupted(last.Err) {
		t.Fatalf("last = %+v", last)
	}
	var payload *provider.StreamPayloadError
	if !errors.As(last.Err, &payload) || payload.Type != "504" {
		t.Fatalf("the error does not carry the code: %v", last.Err)
	}
}

func TestAnErrorAfterOutputIsNotReplayed(t *testing.T) {
	body := sseBody(
		`{"candidates":[{"content":{"parts":[{"text":"partial"}]},"index":0}]}`,
		`{"error":{"code":500,"message":"boom"}}`,
	)
	got := collect(t, newTestClient(t, serve(t, body, nil), nil), provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	last := got[len(got)-1]
	if last.Type != provider.ChunkError || provider.IsStreamInterrupted(last.Err) {
		t.Fatalf("last = %+v, want a payload error after output", last)
	}
}

func TestAStreamThatEndsWithoutAFinishReasonIsInterrupted(t *testing.T) {
	body := sseBody(`{"candidates":[{"content":{"parts":[{"text":"part"}]},"index":0}]}`)
	got := collect(t, newTestClient(t, serve(t, body, nil), nil), provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	last := got[len(got)-1]
	if last.Type != provider.ChunkError || !provider.IsStreamInterrupted(last.Err) {
		t.Fatalf("last = %+v", last)
	}
	if reason := provider.StreamInterruptReason(last.Err); reason != provider.StreamInterruptPrematureEOF {
		t.Fatalf("reason = %q", reason)
	}
}

func TestMaxTokensIsALengthStop(t *testing.T) {
	body := sseBody(`{"candidates":[{"content":{"parts":[{"text":"cut"}]},"finishReason":"MAX_TOKENS"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`)
	got := collect(t, newTestClient(t, serve(t, body, nil), nil), provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	for _, c := range got {
		if c.Type == provider.ChunkUsage && c.Usage.FinishReason != "length" {
			t.Fatalf("finish = %q", c.Usage.FinishReason)
		}
	}
}

func TestABlockedPromptIsNamedAsSuch(t *testing.T) {
	body := sseBody(`{"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"the prompt was blocked"}}`)
	got := collect(t, newTestClient(t, serve(t, body, nil), nil), provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	last := got[len(got)-1]
	if last.Type != provider.ChunkError {
		t.Fatalf("last = %+v", last)
	}
	var payload *provider.StreamPayloadError
	if !errors.As(last.Err, &payload) || payload.Type != "SAFETY" || !strings.Contains(payload.Message, "blocked") {
		t.Fatalf("payload = %+v", payload)
	}
}

func TestARefusedKeyIsAnAuthError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusForbidden)
		_, _ = io.WriteString(w, `{"error":{"code":403,"message":"API key not valid","status":"PERMISSION_DENIED"}}`)
	}))
	defer srv.Close()
	p := newTestClient(t, srv, map[string]any{"api_key_env": "GEMINI_API_KEY"})
	_, err := p.Stream(context.Background(), provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	var auth *provider.AuthError
	if !errors.As(err, &auth) || auth.KeyEnv != "GEMINI_API_KEY" {
		t.Fatalf("err = %v", err)
	}
}

func TestAnEntryWithoutAModelIsRefused(t *testing.T) {
	if _, err := New(provider.Config{Name: "g"}); err == nil {
		t.Fatal("a provider with no model was built")
	}
}

func TestRequestURLOverridesTheMethodPath(t *testing.T) {
	var seen seenRequest
	srv := serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &seen)
	p := newTestClient(t, srv, map[string]any{"request_url": srv.URL + "/custom"})
	collect(t, p, provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	if seen.uri != "/custom" {
		t.Fatalf("uri = %q, want the override used verbatim", seen.uri)
	}
}

// Google's Schema object rejects a keyword it does not know, so a tool that
// carries one must be narrowed before it is sent — otherwise a single schema
// takes the whole provider down.
func TestAToolSchemaIsNarrowedToTheKeywordsGoogleReads(t *testing.T) {
	var seen seenRequest
	p := newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &seen), nil)
	collect(t, p, provider.Request{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}},
		Tools: []provider.ToolSchema{{
			Name:        "ask",
			Description: "ask the user",
			Parameters: json.RawMessage(`{"type":"object","additionalProperties":false,"$schema":"http://json-schema.org/draft-07/schema#",
				"properties":{"question":{"type":"string","minLength":3,"description":"what to ask"},
				"options":{"type":"array","items":{"type":"object","additionalProperties":false,"properties":{"label":{"type":"string","enum":["a","b"]}}},"maxItems":4}},
				"required":["question"]}`),
		}},
	})

	decl := decodeBody(t, &seen).Tools[0].FunctionDeclarations[0]
	if decl.Name != "ask" || decl.Description != "ask the user" {
		t.Fatalf("declaration = %+v", decl)
	}
	var got map[string]any
	if err := json.Unmarshal(decl.Parameters, &got); err != nil {
		t.Fatalf("parameters = %s", decl.Parameters)
	}
	body := string(decl.Parameters)
	for _, banned := range []string{"additionalProperties", "$schema", "minLength"} {
		if strings.Contains(body, banned) {
			t.Fatalf("an unsupported keyword reached the wire (%q): %s", banned, body)
		}
	}
	for _, kept := range []string{`"required":["question"]`, `"maxItems":4`, `"enum":["a","b"]`, `"description":"what to ask"`} {
		if !strings.Contains(body, kept) {
			t.Fatalf("a supported keyword was dropped (%q): %s", kept, body)
		}
	}
	// A union type is narrowed the same way: one type, with null as nullable.
	var union seenRequest
	p2 := newTestClient(t, serve(t, sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`), &union), nil)
	collect(t, p2, provider.Request{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}},
		Tools: []provider.ToolSchema{{
			Name: "opt", Parameters: json.RawMessage(`{"type":"object","properties":{"note":{"type":["string","null"]}}}`),
		}},
	})
	var note map[string]any
	_ = json.Unmarshal(decodeBody(t, &union).Tools[0].FunctionDeclarations[0].Parameters, &note)
	props, _ := note["properties"].(map[string]any)
	noteSchema, _ := props["note"].(map[string]any)
	if noteSchema["type"] != "string" || noteSchema["nullable"] != true {
		t.Fatalf("nullable union = %+v", noteSchema)
	}
}

// The two families take different knobs, and sending the wrong one is refused
// before the model runs: a 2.5-era model reads a token budget, a 3-era model a
// named level.
func TestTheThinkingKnobFollowsTheModelFamily(t *testing.T) {
	body := sseBody(`{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`)

	var newer seenRequest
	p := newTestClient(t, serve(t, body, &newer), map[string]any{"effort": "high"})
	collect(t, p, provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	newCfg := decodeBody(t, &newer).GenerationConfig.ThinkingConfig
	if newCfg == nil || newCfg.ThinkingLevel != "high" || newCfg.ThinkingBudget != nil {
		t.Fatalf("3-era thinkingConfig = %+v, want a level and no budget", newCfg)
	}

	var older seenRequest
	p2, err := New(provider.Config{Name: "g", BaseURL: serve(t, body, &older).URL + "/v1beta", Model: "gemini-2.5-pro", APIKey: "k",
		Extra: map[string]any{"effort": "medium"}})
	if err != nil {
		t.Fatal(err)
	}
	collect(t, p2, provider.Request{Messages: []provider.Message{{Role: provider.RoleUser, Content: "x"}}})
	oldCfg := decodeBody(t, &older).GenerationConfig.ThinkingConfig
	if oldCfg == nil || oldCfg.ThinkingBudget == nil || *oldCfg.ThinkingBudget != 8192 || oldCfg.ThinkingLevel != "" {
		t.Fatalf("2.5-era thinkingConfig = %+v, want a budget and no level", oldCfg)
	}
}

func TestTheKindIsRegistered(t *testing.T) {
	p, err := provider.New("gemini", provider.Config{Model: "gemini-3.8-flash", APIKey: "k"})
	if err != nil || p.Name() != "gemini" {
		t.Fatalf("p=%v err=%v", p, err)
	}
}
