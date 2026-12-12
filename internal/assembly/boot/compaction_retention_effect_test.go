package boot

import (
	"context"
	"strings"
	"sync"
	"testing"

	"reasonix/internal/base/testenv"
	"reasonix/internal/contract/event"
	"reasonix/internal/contract/provider"
)

// compactionEffectProvider answers ordinary turns with enough text to drive the
// window past the compaction trigger, and summarizer turns with the briefing it
// was configured to write. A test that wants the briefing to carry a fact sets
// summary; one that wants it to carry nothing leaves it empty.
type compactionEffectProvider struct {
	mu      sync.Mutex
	reqs    []provider.Request
	bulk    string
	summary string
}

func (p *compactionEffectProvider) Name() string { return "boot-compaction-effect" }

func (p *compactionEffectProvider) Stream(_ context.Context, req provider.Request) (<-chan provider.Chunk, error) {
	p.mu.Lock()
	p.reqs = append(p.reqs, req)
	text := p.bulk
	if req.Summary {
		text = p.summary
		if strings.TrimSpace(text) == "" {
			text = "## Summary\nfolded work recorded no facts"
		}
	}
	p.mu.Unlock()
	ch := make(chan provider.Chunk, 2)
	ch <- provider.Chunk{Type: provider.ChunkText, Text: text}
	ch <- provider.Chunk{Type: provider.ChunkDone}
	close(ch)
	return ch, nil
}

func (p *compactionEffectProvider) requests() []provider.Request {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]provider.Request(nil), p.reqs...)
}

// TestEffectConstraintSurvivesCompactionThroughRealBuild is the final-boundary
// proof: a constraint stated on an early turn must still reach the model after
// compaction folded that turn's neighbourhood. The fold no longer writes an
// archive, so it survives as a model-written briefing: the summarizer's request
// must carry the constraint, and the briefing installed from its reply must
// carry it into a later provider request.
func TestEffectConstraintSurvivesCompactionThroughRealBuild(t *testing.T) {
	t.Parallel()
	home := statedBootHome(t)
	dir := testenv.TempDir(t)

	const constraint = "standing constraint: never change the public API"
	rec := &compactionEffectProvider{
		bulk:    strings.Repeat("work output line with detail. ", 400),
		summary: "## Standing facts & constraints\n- " + constraint,
	}
	provider.Register("boot-compaction-effect", func(provider.Config) (provider.Provider, error) {
		return rec, nil
	})
	// 32000 stays under the 64K threshold where the recent tail takes its 32K
	// floor, which would otherwise swallow the whole transcript and never fold.
	writeFile(t, dir, "reasonix.toml", `
default_model = "test-model"

[agent]
system_prompt = "BASE"
compact_ratio = 0.5

[[providers]]
name = "test-model"
kind = "boot-compaction-effect"
model = "x"
context_window = 32000
`)
	approveWorkspaceAt(t, home, dir)

	ctrl, err := Build(context.Background(), Options{Home: home, WorkspaceRoot: dir, Sink: event.Discard})
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	defer ctrl.Close()

	for _, prompt := range []string{"start the task", constraint,
		"keep going", "keep going", "keep going", "keep going", "keep going"} {
		if err := ctrl.Run(context.Background(), prompt); err != nil {
			t.Fatalf("Run(%q): %v", prompt, err)
		}
	}

	reqs := rec.requests()
	compacted := -1
	for i, req := range reqs {
		for _, m := range req.Messages {
			if strings.Contains(m.Content, "<compaction-summary>") {
				compacted = i
			}
		}
	}
	if compacted < 0 {
		t.Fatalf("no request carried a briefing; the fixture never compacted (%d requests)", len(reqs))
	}

	// The briefing call sees the folded transcript, so the early turn that
	// stated the constraint must be in what the summarizer was asked to fold.
	sawInBriefingInput := false
	for _, req := range reqs {
		if req.Summary && requestCarries(req, constraint) {
			sawInBriefingInput = true
			break
		}
	}
	if !sawInBriefingInput {
		t.Fatalf("the briefing request never saw the early constraint (%d requests)", len(reqs))
	}

	carried := false
	for _, m := range reqs[compacted].Messages {
		if strings.Contains(m.Content, "<compaction-summary>") && strings.Contains(m.Content, constraint) {
			carried = true
		}
		if strings.Contains(m.Content, "archived, not summarized") || strings.Contains(m.Content, "Archive: ") {
			t.Fatalf("the post-compaction request still carries an archive pointer: %s",
				messageDigest(reqs[compacted].Messages))
		}
	}
	if !carried {
		t.Fatalf("the post-compaction request does not carry the constraint in its briefing: %s",
			messageDigest(reqs[compacted].Messages))
	}
	if files := foldArchiveFiles(t, home, dir); len(files) != 0 {
		t.Fatalf("the fold wrote archive files: %v", files)
	}
}

func messageDigest(msgs []provider.Message) string {
	var b strings.Builder
	for _, m := range msgs {
		content := m.Content
		if len(content) > 120 {
			content = content[:120] + "..."
		}
		b.WriteString("\n  " + string(m.Role) + ": " + content)
	}
	return b.String()
}
