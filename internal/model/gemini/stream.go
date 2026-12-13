package gemini

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"reasonix/internal/contract/provider"
)

// readStream parses the generateContent SSE stream into chunks. Every data line
// is one GenerateContentResponse: a candidate carrying a slice of the answer, the
// usage once the answer is complete, or an error. Text and thoughts emit as they
// arrive, a function call emits as a whole because Gemini sends it whole, and the
// finish reason on the last candidate ends the stream.
func (c *client) readStream(ctx context.Context, resp *http.Response, out chan<- provider.Chunk) {
	defer resp.Body.Close()
	defer close(out)

	idleTimeout := c.idleTimeout
	if idleTimeout <= 0 {
		idleTimeout = provider.StreamIdleTimeout
	}
	done := make(chan struct{})
	defer close(done)
	activity := make(chan struct{}, 1)
	var stalled atomic.Bool
	go func() {
		idle := time.NewTimer(idleTimeout)
		defer idle.Stop()
		for {
			select {
			case <-ctx.Done():
				resp.Body.Close()
				return
			case <-idle.C:
				stalled.Store(true)
				resp.Body.Close()
				return
			case <-activity:
				if !idle.Stop() {
					select {
					case <-idle.C:
					default:
					}
				}
				idle.Reset(idleTimeout)
			case <-done:
				return
			}
		}
	}()

	sink := &chunkSink{ctx: ctx, out: out}
	send := func(chunk provider.Chunk) { sink.send(chunk) }
	state := &streamState{}

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		select {
		case activity <- struct{}{}:
		default:
		}
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" || data == "[DONE]" {
			continue
		}
		var chunk streamChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			send(provider.Chunk{Type: provider.ChunkError, Err: provider.StreamDecodeError(c.name, data, err)})
			return
		}
		if c.handle(chunk, state, send) {
			return
		}
	}

	if ctx.Err() != nil {
		return
	}
	if stalled.Load() {
		err := fmt.Errorf("%s: stream stalled — no data for %s, connection likely dropped; raise idle_timeout_seconds to allow a longer silence", c.name, idleTimeout)
		send(provider.Chunk{Type: provider.ChunkError, Err: provider.StreamInterrupt(err, provider.StreamInterruptIdleTimeout)})
		return
	}
	if err := scanner.Err(); err != nil {
		send(provider.Chunk{Type: provider.ChunkError, Err: provider.ReadCut(c.name, err)})
		return
	}
	// The API ends an answer with a finishReason on the last candidate. A stream
	// that stops before one was cut, whether or not it had emitted text.
	if state.finish == "" {
		send(provider.Chunk{Type: provider.ChunkError, Err: provider.StreamInterrupt(
			fmt.Errorf("%s: stream ended before the model finished: %w", c.name, io.ErrUnexpectedEOF),
			provider.StreamInterruptPrematureEOF,
		)})
		return
	}
	if state.usage != nil {
		usage := *state.usage
		usage.FinishReason = finishReason(state.finish, state.calls)
		send(provider.Chunk{Type: provider.ChunkUsage, Usage: &usage})
	}
	send(provider.Chunk{Type: provider.ChunkDone})
}

// streamState is what one answer has accumulated so far.
type streamState struct {
	finish  string
	usage   *provider.Usage
	calls   int
	emitted int
}

// handle applies one response and reports whether the stream is over.
func (c *client) handle(chunk streamChunk, state *streamState, send func(provider.Chunk)) bool {
	if chunk.Error != nil {
		send(provider.Chunk{Type: provider.ChunkError, Err: streamError(c.name, chunk.Error, state.emitted > 0)})
		return true
	}
	if fb := chunk.PromptFeedback; fb != nil && fb.BlockReason != "" {
		message := fb.BlockReasonMessage
		if message == "" {
			message = "the prompt was blocked: " + fb.BlockReason
		}
		send(provider.Chunk{Type: provider.ChunkError, Err: &provider.StreamPayloadError{
			Provider: c.name, Message: message, Type: fb.BlockReason,
		}})
		return true
	}
	for _, cand := range chunk.Candidates {
		if cand.Content != nil {
			for _, p := range cand.Content.Parts {
				c.emitPart(p, state, send)
			}
		}
		if cand.FinishReason != "" {
			state.finish = cand.FinishReason
		}
	}
	// Usage arrives on the last response, often beside the finish reason.
	if chunk.UsageMetadata != nil {
		state.usage = usageFromWire(chunk.UsageMetadata)
	}
	return false
}

// emitPart sends one part as the chunk kind it is.
func (c *client) emitPart(p part, state *streamState, send func(provider.Chunk)) {
	switch {
	case p.FunctionCall != nil:
		state.calls++
		state.emitted++
		send(provider.Chunk{Type: provider.ChunkToolCall, ToolCall: &provider.ToolCall{
			ID:        c.nextCallID(),
			Name:      p.FunctionCall.Name,
			Arguments: string(argumentsObject(string(p.FunctionCall.Args))),
		}})
	case p.Text != "" && p.Thought:
		state.emitted++
		send(provider.Chunk{Type: provider.ChunkReasoning, Text: p.Text, Signature: p.ThoughtSignature})
	case p.Text != "":
		state.emitted++
		send(provider.Chunk{Type: provider.ChunkText, Text: p.Text})
	case p.ThoughtSignature != "":
		// The signature may arrive on its own part after the thought text; it
		// still has to reach the turn so the next request can return it.
		send(provider.Chunk{Type: provider.ChunkReasoning, Signature: p.ThoughtSignature})
	}
}

// nextCallID names a call this process issued. Gemini identifies a call by name
// and order, but the host pairs a result with its call by id, so the id is
// synthesized and kept unique across turns: a repeated "call_1" would let this
// turn's result answer an earlier turn's call.
func (c *client) nextCallID() string {
	n := c.calls.Add(1)
	return fmt.Sprintf("call_%d", n)
}

// finishReason words the API's reason the way the host reports every provider's.
func finishReason(finish string, calls int) string {
	switch {
	case calls > 0:
		return "tool_calls"
	case finish == "MAX_TOKENS":
		return "length"
	case finish == "SAFETY", finish == "RECITATION", finish == "BLOCKLIST", finish == "PROHIBITED_CONTENT", finish == "SPII":
		return "content_filter"
	}
	return "stop"
}

// usageFromWire maps the API's counts. Reasoning is reported apart from the
// answer but billed as completion, so both count toward it.
func usageFromWire(u *wireUsage) *provider.Usage {
	completion := u.CandidatesTokenCount + u.ThoughtsTokenCount
	hit := u.CachedContentTokenCount
	miss := u.PromptTokenCount - hit
	if miss < 0 {
		miss = 0
	}
	total := u.TotalTokenCount
	if total == 0 {
		total = u.PromptTokenCount + completion
	}
	return &provider.Usage{
		PromptTokens: u.PromptTokenCount, CompletionTokens: completion,
		ReasoningTokens: u.ThoughtsTokenCount,
		CacheHitTokens:  hit, CacheMissTokens: miss, TotalTokens: total,
	}
}

// streamError types an in-stream error. Before any output the attempt can be made
// again, so it leaves as an upstream interruption; after output a replay would
// show it twice, so it stays a plain payload error.
func streamError(name string, wire *wireErr, emitted bool) error {
	payload := &provider.StreamPayloadError{Provider: name, Message: "stream error"}
	if wire != nil {
		payload.Message = wire.Message
		if payload.Message == "" {
			payload.Message = wire.Status
		}
		payload.Type = wire.Code.String()
	}
	if !emitted {
		return provider.StreamInterrupt(payload, provider.StreamInterruptUpstreamError)
	}
	return payload
}
